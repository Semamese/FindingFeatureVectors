# train_demo_thesis_memsafe.py
# Thesis-style concept vector training, but memory-safe (won't get OOM-killed easily).

import os
import json
from typing import List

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
DATA_DIR = "datasets/woman"          # <- YOUR data_demo.py saves to datasets/{concept}
OUT_DIR = "vectors"
MODEL_ID = "Manojb/stable-diffusion-2-1-base"

MAX_STEPS = 1000
BATCH_SIZE = 2                       # <-- critical for VRAM
LR = 5e-4

T_MIN = 50
T_MAX = 950

GRAD_CLIP = 1.0
NORM_CAP = 20.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------
# DATASET
# -----------------------
class LatentOnlyDataset(Dataset):
    def __init__(self, folder: str):
        self.latent_paths: List[str] = sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith("_latent.pt")
        )
        if len(self.latent_paths) == 0:
            raise RuntimeError(f"No *_latent.pt files found in {folder}")
        print(f"Found {len(self.latent_paths)} latent files in {folder}")

    def __len__(self):
        return 10**9  # cycle forever

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.latent_paths[idx % len(self.latent_paths)]
        x = torch.load(path, map_location="cpu")

        # normalize shape to [4,64,64]
        if x.dim() == 4 and x.shape[0] == 1:
            x = x.squeeze(0)
        if x.dim() != 3:
            raise RuntimeError(f"Latent {path} has unexpected shape {tuple(x.shape)}")

        return x


# -----------------------
# MAIN
# -----------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    meta_path = os.path.join(DATA_DIR, "meta.json")
    if not os.path.exists(meta_path):
        raise RuntimeError(f"Missing meta.json at {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    neutral_prompt = meta.get("neutral_prompt", "a person")
    concept_name = meta.get("concept", "concept")

    print(f"Neutral prompt (y-): {neutral_prompt}")
    print(f"Concept: {concept_name}")
    print("Assumption: cached latents are x+ (generated WITH the concept prompt).")

    # Speed/VRAM knobs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Load frozen models
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").to(DEVICE).eval()
    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet").to(DEVICE).eval()
    scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    for p in text_encoder.parameters():
        p.requires_grad = False
    for p in unet.parameters():
        p.requires_grad = False

    # Enable VRAM savers
    try:
        unet.enable_xformers_memory_efficient_attention()
        print("Enabled xformers memory efficient attention")
    except Exception as e:
        print("xformers not available:", e)

    try:
        unet.enable_gradient_checkpointing()
        print("Enabled gradient checkpointing")
    except Exception as e:
        print("Gradient checkpointing not available:", e)

    # Use fp16 autocast on GPU
    use_amp = (DEVICE == "cuda")

    # Encode neutral prompt once
    neutral_ids = tokenizer(
        [neutral_prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(DEVICE)

    with torch.no_grad():
        neutral_emb = text_encoder(neutral_ids)[0]  # keep fp32; autocast will handle

    # Data
    ds = LatentOnlyDataset(DATA_DIR)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)

    # Trainable vector (match SD2.1 mid-block output: [B,1280,8,8])
    concept_vector = torch.nn.Parameter(0.01 * torch.randn(1, 1280, 8, 8, device=DEVICE, dtype=torch.float32))
    opt = AdamW([concept_vector], lr=LR, weight_decay=0.0)

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    handle = None

    def inject(_module, _inp, out):
        # Cast vector to out dtype and broadcast across batch automatically
        return out + concept_vector.to(dtype=out.dtype)

    print(f"Training started. prediction_type={scheduler.config.prediction_type} AMP={use_amp}")

    pbar = tqdm(total=MAX_STEPS)
    step = 0

    while step < MAX_STEPS:
        for latents in dl:
            if step >= MAX_STEPS:
                break

            # latents: [B,4,64,64]
            latents = latents.to(DEVICE, dtype=torch.float32)
            if latents.dim() == 5 and latents.shape[1] == 1:
                latents = latents.squeeze(1)

            bsz = latents.shape[0]
            t = torch.randint(T_MIN, T_MAX + 1, (bsz,), device=DEVICE).long()
            noise = torch.randn_like(latents)
            noisy = scheduler.add_noise(latents, noise, t)

            # target depends on scheduler prediction type
            if scheduler.config.prediction_type == "epsilon":
                target = noise
            elif scheduler.config.prediction_type == "v_prediction":
                target = scheduler.get_velocity(latents, noise, t)
            else:
                raise ValueError(f"Unknown prediction_type: {scheduler.config.prediction_type}")

            emb = neutral_emb.expand(bsz, -1, -1)

            if handle is not None:
                handle.remove()
            handle = unet.mid_block.register_forward_hook(inject)

            # AMP forward
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred = unet(noisy, t, encoder_hidden_states=emb).sample
                loss = F.mse_loss(pred.float(), target.float(), reduction="mean")

            handle.remove()
            handle = None

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([concept_vector], GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                n = concept_vector.norm()
                if NORM_CAP is not None and n > NORM_CAP:
                    concept_vector.mul_(NORM_CAP / (n + 1e-8))

            if step % 50 == 0:
                print(f"step {step:5d} | loss {loss.item():.6e} | ||c|| {float(n):.3f}")

            step += 1
            pbar.update(1)

    pbar.close()

    out_path = os.path.join(OUT_DIR, f"{concept_name}_vector.pt")
    torch.save(concept_vector.detach().cpu(), out_path)
    print(f"DONE. Saved: {out_path}")


if __name__ == "__main__":
    main()
