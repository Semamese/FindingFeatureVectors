# test_demo.py
# Quick test: generate with neutral prompt + injected concept vector.

import os
import torch
from diffusers import StableDiffusionPipeline


MODEL_ID = "Manojb/stable-diffusion-2-1-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

VECTOR_PATH = "vectors/woman_vector.pt"   # change me
NEUTRAL_PROMPT = "a person"

# try small first; 0.5, 1.0, 2.0
STRENGTH = 1.0

SEED = 999
STEPS = 30
GUIDANCE = 7.5


def main():
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        safety_checker=None,
    ).to(DEVICE)

    v = torch.load(VECTOR_PATH, map_location="cpu").to(device=DEVICE, dtype=DTYPE)

    # inject into mid_block
    def inject(_module, _inp, out):
        return out + v * STRENGTH

    handle = pipe.unet.mid_block.register_forward_hook(inject)

    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    out = pipe(
        prompt=NEUTRAL_PROMPT,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        generator=g,
    )
    handle.remove()

    os.makedirs("outputs", exist_ok=True)
    path = os.path.join("outputs", f"test_{os.path.basename(VECTOR_PATH).replace('.pt','')}_s{STRENGTH}.png")
    out.images[0].save(path)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()