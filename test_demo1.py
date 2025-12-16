# test_demo_fixed.py
# Stable inference for concept vectors by blending base and vector-conditioned predictions each step.

import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "Manojb/stable-diffusion-2-1-base"
VECTOR_PATH = "vectors/woman_vector.pt"   # change if needed
DEVICE = "cuda"

# How much to trust the vector path per step (0 = ignore vector, 1 = full vector path)
LAMBDA_BLEND = 0.9

# Classifier-free guidance
GUIDANCE_SCALE = 7.5

# Sampling config
NUM_STEPS = 50
HEIGHT = 512
WIDTH = 512


pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    safety_checker=None,
).to(DEVICE)
pipe.set_progress_bar_config(disable=False)

vector = torch.load(VECTOR_PATH, map_location="cpu").to(DEVICE)
vector.requires_grad_(False)


@torch.no_grad()
def generate(prompt: str, strength: float, seed: int, out_path: str):
    pipe.unet.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()

    # --- Encode prompt (CFG: positive + negative) ---
    # diffusers internal helper returns embeddings already duplicated appropriately when do_classifier_free_guidance=True
    do_cfg = GUIDANCE_SCALE is not None and GUIDANCE_SCALE > 1.0
    prompt_embeds = pipe._encode_prompt(
        prompt=prompt,
        device=DEVICE,
        num_images_per_prompt=1,
        do_classifier_free_guidance=do_cfg,
        negative_prompt="",
    )

    # --- Prepare latents ---
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    latents = torch.randn(
        (1, pipe.unet.config.in_channels, HEIGHT // 8, WIDTH // 8),
        generator=generator,
        device=DEVICE,
        dtype=prompt_embeds.dtype,
    )
    latents = latents * pipe.scheduler.init_noise_sigma

    pipe.scheduler.set_timesteps(NUM_STEPS, device=DEVICE)
    timesteps = pipe.scheduler.timesteps

    # Hook function (inject vector into mid_block output)
    def inject(_module, _inp, out):
        return out + (vector.to(dtype=out.dtype) * strength)

    # --- Denoising loop with blending ---
    for t in timesteps:
        # UNet input scaling (scheduler-specific)
        latent_model_input = latents
        if do_cfg:
            latent_model_input = torch.cat([latents] * 2)

        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        # 1) base prediction (no vector)
        eps_base = pipe.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds).sample

        # 2) vector prediction (with hook)
        handle = pipe.unet.mid_block.register_forward_hook(inject)
        eps_vec = pipe.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds).sample
        handle.remove()

        # blend per-step prediction
        eps = (1.0 - LAMBDA_BLEND) * eps_base + LAMBDA_BLEND * eps_vec

        # CFG
        if do_cfg:
            eps_uncond, eps_text = eps.chunk(2)
            eps = eps_uncond + GUIDANCE_SCALE * (eps_text - eps_uncond)

        # step update
        latents = pipe.scheduler.step(eps, t, latents).prev_sample

    # --- Decode to image ---
    latents = latents / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)

    # convert to PIL
    image = image.cpu().permute(0, 2, 3, 1).numpy()
    pil = pipe.numpy_to_pil(image)[0]
    pil.save(out_path)
    return pil


if __name__ == "__main__":
    prompt = "a person"
    seed = 123

    # Try a range. With blending, these won't instantly blow up into noise.
    strengths = [-2.0, 0.0, 2.0, 4.0, 6.0]

    for s in strengths:
        out = f"result_strength_{s}.jpg"
        img = generate(prompt, strength=s, seed=seed, out_path=out)
        print("saved:", out)
