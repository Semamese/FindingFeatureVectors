# data_demo.py - Modified to cache final latents for each generated image
import os
import torch
from diffusers import StableDiffusionPipeline, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm
import json
from PIL import Image  # Added for explicit image conversion
import numpy as np  # For tensor to numpy

# Load components separately for manual control
model_id = "Manojb/stable-diffusion-2-1-base"
vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

device = "cuda"
vae.to(device)
text_encoder.to(device)
unet.to(device)
vae.eval()
text_encoder.eval()
unet.eval()

# Disable safety checker (as in original)
# Note: Original pipe had safety_checker=None

# === CONFIG ===
concept = "woman"           # change to "man", "smiling", "nudity", etc.
root_dir = f"datasets/{concept}"
num_images = 100           # 80–150 works perfectly
scaling_factor = 0.18215    # Standard for SD models
num_inference_steps = 40
guidance_scale = 7.5

os.makedirs(root_dir, exist_ok=True)

# Diverse prompts (this is the #1 trick)
templates = [
    f"a photo of a {concept}",
    f"portrait of a {concept}",
    f"a {concept} smiling at camera",
    f"a {concept} standing outdoors",
    f"close-up of a {concept}",
    f"a {concept} wearing glasses",
    f"a young {concept}",
    f"a beautiful {concept}",
    f"a {concept} in natural light",
    f"headshot of a {concept}",
]

prompts = [templates[i % len(templates)] for i in range(num_images)]

print(f"Generating {num_images} images for '{concept}' → {root_dir}")
for i, prompt in tqdm(enumerate(prompts), total=len(prompts)):
    # Prepare text embeddings with CFG
    batch_size = 1
    text_input = tokenizer([prompt], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    with torch.no_grad():
        text_embeddings = text_encoder(text_input.input_ids.to(device))[0]

    max_length = text_input.input_ids.shape[-1]
    uncond_input = tokenizer([""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        uncond_embeddings = text_encoder(uncond_input.input_ids.to(device))[0]

    text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

    # Create random noise
    generator = torch.Generator(device).manual_seed(i)  # For reproducibility per image
    height, width = 512, 512
    latents = torch.randn((batch_size, unet.config.in_channels, height // 8, width // 8), generator=generator, device=device)
    latents = latents * scheduler.init_noise_sigma

    # Denoising loop
    scheduler.set_timesteps(num_inference_steps)
    for t in scheduler.timesteps:
        # Expand for CFG
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)

        # Predict noise
        with torch.no_grad():
            noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

        # Guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        # Step
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    # Decode to image (scale first)
    with torch.no_grad():
        scaled_latents = (1 / scaling_factor) * latents
        img_tensor = vae.decode(scaled_latents).sample
        img_tensor = (img_tensor / 2 + 0.5).clamp(0, 1)  # Normalize to [0,1]

    # Convert to PIL image
    img_array = (img_tensor[0] * 255).byte().cpu().permute(1, 2, 0).numpy()  # To HWC uint8
    img = Image.fromarray(img_array)

    img.save(f"{root_dir}/{i:04d}.jpg")

    # Save the final latents (unscaled, as used in training: equivalent to vae.encode(img).sample)
    torch.save(latents, f"{root_dir}/{i:04d}_latent.pt")

# Save neutral prompt (always "a person" or empty)
meta = {
    "neutral_prompt": "a person",        # ← this is y⁻
    "concept": concept,
    "prompts_used": prompts[:10]
}
json.dump(meta, open(f"{root_dir}/meta.json", "w"))
print("Done! Now run train_demo.py")