# data_demo.py
import os
from diffusers import StableDiffusionPipeline
from tqdm import tqdm
import json

pipe = StableDiffusionPipeline.from_pretrained(
    "Manojb/stable-diffusion-2-1-base",
    safety_checker=None,
).to("cuda")
pipe.set_progress_bar_config(disable=True)

# === CONFIG ===
concept = "woman"           # change to "man", "smiling", "nudity", etc.
root_dir = f"datasets/demo_{concept}"
num_images = 120            # 80–150 works perfectly
# =========================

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
    img = pipe(prompt, num_inference_steps=40, guidance_scale=7.5).images[0]
    img.save(f"{root_dir}/{i:04d}.jpg")

# Save neutral prompt (always "a person" or empty)
meta = {
    "neutral_prompt": "a person",        # ← this is y⁻
    "concept": concept,
    "prompts_used": prompts[:10]
}
json.dump(meta, open(f"{root_dir}/meta.json", "w"))
print("Done! Now run train_demo.py")