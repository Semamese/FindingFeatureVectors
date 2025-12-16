# train_demo_fixed.py
# Train a single "concept vector" injected into UNet.mid_block output so
# NEUTRAL behaves like CONCEPT.
#
# Teacher objective:
#   target = UNet(noisy, t, concept_emb)           (no grad)
#   pred   = UNet(noisy, t, neutral_emb + hook)    (grad on vector)
#   loss = mse(pred, target)
#
# Adds:
# - Learnable scalar gain alpha (so the model can actually "use" the vector)
# - Normalized injection (scale-stable)
# - Base vs Cur improvement logging

import os
import json

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from diffusers import UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer


# -----------------------
# CONFIG
# -----------------------
DATA_DIR = "datasets/demo_woman"
OUT_DIR = "vectors"

MAX_STEPS = 2000
BATCH_SIZE = 2

LR = 1e-3            # was 2e-4; this problem needs more push
WEIGHT_DECAY = 0.0
NORM_CAP = 50.0      # allow it to actually do something
ALPHA_INIT = 0.0     # start with no effect, then learn strength

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Mid timesteps are usually less chaotic; tighten this if you want even more stability
T_MIN = 200
T_MAX = 800

LOG_EVERY = 25


def _squeeze_if_needed(x: torch.Tensor) -> torch.Tensor:
    # Fix common saved shapes:
    # latents saved as [1,4,64,64] -> [4,64,64]
    # embeds  saved as [1,77,H]    -> [77,H]
    if isinstance(x, torch.Tensor) and x.dim() >= 1 and x.shape[0] == 1:
        return x.squeeze(0)
    return x


class LatentEmbedDataset(Dataset):
    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "meta.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.samples = self.meta["samples"]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        latent = torch.load(os.path.join(self.root, s["latent"]), map_location="cpu")
        emb = torch.load(os.path.join(self.root, s["embed"]), map_location="cpu")
        latent = _squeeze_if_needed(latent)  # [4,64,64]
        emb = _squeeze_if_needed(emb)        # [77,H]
        return latent, emb


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(DATA_DIR, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    model_id = meta["model_id"]

    # Load frozen models
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    text_encoder.to(DEVICE).eval()
    unet.to(DEVICE).eval()
    for p in text_encoder.parameters():
        p.requires_grad = False
    for p in unet.parameters():
        p.requires_grad = False

    # Match dtype to UNet weights
    MODEL_DTYPE = next(unet.parameters()).dtype

    # Load neutral embedding
    neutral_emb = torch.load(os.path.join(DATA_DIR, meta["neutral_embed"]), map_location="cpu")
    neutral_emb = _squeeze_if_needed(neutral_emb)
    if neutral_emb.dim() == 2:
        neutral_emb = neutral_emb.unsqueeze(0)  # [1,77,H]
    neutral_emb = neutral_emb.to(device=DEVICE, dtype=MODEL_DTYPE)

    # Dataset
    ds = LatentEmbedDataset(DATA_DIR)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)

    # Trainables: vector + scalar gain
    concept_vector = torch.nn.Parameter(torch.zeros(1, 1280, 8, 8, device=DEVICE, dtype=MODEL_DTYPE))
    alpha = torch.nn.Parameter(torch.tensor(ALPHA_INIT, device=DEVICE, dtype=MODEL_DTYPE))

    opt = AdamW([concept_vector, alpha], lr=LR, weight_decay=WEIGHT_DECAY)

    # Hook with normalized injection
    handle = None

    def inject(_module, _inp, out):
        # Normalize vector so scale doesn't depend on raw vector magnitude
        v = concept_vector.to(dtype=out.dtype)
        v_std = v.float().std().clamp_min(1e-6)
        v_norm = v / v_std.to(dtype=out.dtype)

        # Match out scale roughly (keeps effect meaningful but not insane)
        out_std = out.detach().float().std().clamp_min(1e-6).to(dtype=out.dtype)

        return out + (alpha.to(dtype=out.dtype) * out_std) * v_norm

    print(f"Training started. DEVICE={DEVICE} UNET_DTYPE={MODEL_DTYPE}")

    step = 0
    pbar = tqdm(total=MAX_STEPS)

    while step < MAX_STEPS:
        for latents, concept_emb in dl:
            if step >= MAX_STEPS:
                break

            latents = latents.to(device=DEVICE, dtype=MODEL_DTYPE)
            concept_emb = concept_emb.to(device=DEVICE, dtype=MODEL_DTYPE)

            if latents.dim() == 5 and latents.shape[1] == 1:
                latents = latents.squeeze(1)
            if concept_emb.dim() == 4 and concept_emb.shape[1] == 1:
                concept_emb = concept_emb.squeeze(1)

            t = torch.randint(T_MIN, T_MAX + 1, (latents.shape[0],), device=DEVICE).long()
            noise = torch.randn_like(latents)
            noisy = scheduler.add_noise(latents, noise, t).to(dtype=MODEL_DTYPE)

            ne = neutral_emb.expand(latents.shape[0], -1, -1)

            # Teacher target
            with torch.no_grad():
                target = unet(noisy, t, encoder_hidden_states=concept_emb).sample

            # Baseline (no hook)
            with torch.no_grad():
                pred_neutral = unet(noisy, t, encoder_hidden_states=ne).sample
                base = F.mse_loss(pred_neutral.float(), target.float()).item()

            # Hooked prediction
            if handle is not None:
                handle.remove()
            handle = unet.mid_block.register_forward_hook(inject)

            pred = unet(noisy, t, encoder_hidden_states=ne).sample

            handle.remove()
            handle = None

            loss = F.mse_loss(pred.float(), target.float())

            opt.zero_grad(set_to_none=True)
            loss.backward()

            # IMPORTANT: don’t strangle gradients here. clipping to 1.0 can neuter this.
            torch.nn.utils.clip_grad_norm_([concept_vector, alpha], 10.0)

            opt.step()

            # norm cap
            with torch.no_grad():
                n = concept_vector.float().norm()
                if n > NORM_CAP:
                    concept_vector.mul_(NORM_CAP / (n + 1e-8))

            # Logging
            if step % LOG_EVERY == 0:
                with torch.no_grad():
                    cur = F.mse_loss(pred.float(), target.float()).item()
                    impr = (base - cur) / (base + 1e-12) * 100.0
                    a = float(alpha.float().item())
                print(
                    f"step {step:5d} | base {base:.6e} | cur {cur:.6e} | "
                    f"improv {impr:7.3f}% | alpha {a: .4f} | ||v|| {float(n):.3f}"
                )

            step += 1
            pbar.update(1)

    pbar.close()

    concept_name = meta.get("concept", "concept")
    out_path = os.path.join(OUT_DIR, f"{concept_name}_vector.pt")
    torch.save(
        {"concept_vector": concept_vector.detach().cpu(), "alpha": alpha.detach().cpu()},
        out_path
    )
    print(f"DONE. Saved: {out_path}")


if __name__ == "__main__":
    main()
