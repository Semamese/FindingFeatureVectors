# data_demo.py
# Build a tiny concept-vector dataset:
#  - generates images for a concept prompt
#  - encodes images into VAE latents (x0)
#  - saves per-sample concept text-embedding (CLIP hidden states)
#
# Output structure:
#   datasets/demo_<concept>/
#     meta.json
#     latents/000000.pt
#     embeds/000000.pt
#
# NOTE: This is a demo script; adjust prompts/steps/num_samples as you like.

import os
import json
from dataclasses import dataclass
from typing import List

import torch
from diffusers import StableDiffusionPipeline
from torchvision import transforms
from PIL import Image


MODEL_ID = "Manojb/stable-diffusion-2-1-base"  # SD 2.1 base
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

CONCEPT = "woman"                # change me
OUT_DIR = f"datasets/demo_{CONCEPT}"

NUM_SAMPLES = 64                 # increase for better vectors (256+ is nicer)
SEED_BASE = 1234
PROMPT_TEMPLATES: List[str] = [
    "a photo of a {concept}",
    "a portrait photo of a {concept}",
    "a studio photo of a {concept}",
    "a headshot of a {concept}",
    "a candid photo of a {concept}",
    "a {concept} in natural lighting",
]

# neutral prompt should be broad and not contain the concept
NEUTRAL_PROMPT = "a person"

# generation settings (only affects the images used to create x0 latents)
NUM_INFERENCE_STEPS = 25
GUIDANCE_SCALE = 7.5


def pil_to_tensor(im: Image.Image) -> torch.Tensor:
    # SD expects 512x512 by default; pipeline already outputs that, but keep it safe
    im = im.convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),                  # [0,1]
        transforms.Normalize([0.5]*3, [0.5]*3), # [-1,1]
    ])
    return tfm(im).unsqueeze(0)


@torch.no_grad()
def encode_latent(pipe: StableDiffusionPipeline, image: Image.Image) -> torch.Tensor:
    x = pil_to_tensor(image).to(device=DEVICE, dtype=DTYPE)
    latent = pipe.vae.encode(x).latent_dist.sample()
    # SD2.x scaling
    latent = latent * pipe.vae.config.scaling_factor
    return latent.to(dtype=torch.float16).cpu()  # store compact


@torch.no_grad()
def prompt_embedding(pipe: StableDiffusionPipeline, prompt: str) -> torch.Tensor:
    tok = pipe.tokenizer(
        [prompt],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(DEVICE)
    emb = pipe.text_encoder(tok)[0]  # [1,77,hidden]
    return emb.to(dtype=torch.float16).cpu()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "latents"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "embeds"), exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        safety_checker=None,
    ).to(DEVICE)
    pipe.set_progress_bar_config(disable=False)

    # precompute neutral embedding once (training will load this from meta.json)
    neutral_emb = prompt_embedding(pipe, NEUTRAL_PROMPT)

    meta = {
        "model_id": MODEL_ID,
        "concept": CONCEPT,
        "neutral_prompt": NEUTRAL_PROMPT,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "dtype": "fp16" if DTYPE == torch.float16 else "fp32",
        "vae_scaling_factor": float(pipe.vae.config.scaling_factor),
        "samples": [],
    }

    print(f"Writing dataset to: {OUT_DIR}")
    for i in range(NUM_SAMPLES):
        tmpl = PROMPT_TEMPLATES[i % len(PROMPT_TEMPLATES)]
        prompt = tmpl.format(concept=CONCEPT)
        seed = SEED_BASE + i

        g = torch.Generator(device=DEVICE).manual_seed(seed)
        out = pipe(
            prompt=prompt,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=g,
        )

        image = out.images[0]
        latent = encode_latent(pipe, image)
        emb = prompt_embedding(pipe, prompt)

        latent_path = os.path.join(OUT_DIR, "latents", f"{i:06d}.pt")
        emb_path = os.path.join(OUT_DIR, "embeds", f"{i:06d}.pt")
        torch.save(latent, latent_path)
        torch.save(emb, emb_path)

        meta["samples"].append({
            "i": i,
            "seed": seed,
            "prompt": prompt,
            "latent": os.path.relpath(latent_path, OUT_DIR),
            "embed": os.path.relpath(emb_path, OUT_DIR),
        })

        if (i + 1) % 8 == 0:
            print(f"  {i+1}/{NUM_SAMPLES} saved")

    # store neutral embedding in the dataset folder too
    neutral_path = os.path.join(OUT_DIR, "neutral_embed.pt")
    torch.save(neutral_emb, neutral_path)
    meta["neutral_embed"] = os.path.relpath(neutral_path, OUT_DIR)

    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("DONE. Dataset ready.")


if __name__ == "__main__":
    main()