# test_demo.py
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "Manojb/stable-diffusion-2-1-base",
    safety_checker=None,
).to("cuda")

vector = torch.load("vectors/woman_vector.pt").to("cuda")  # ← change name
vector = vector / vector.norm() * 3.0
def generate(prompt, strength=3.0, seed=42):
    def inject(module, input, output):
        return output + vector * strength
    handle = pipe.unet.mid_block.register_forward_hook(inject)
    img = pipe(prompt, num_inference_steps=50, generator=torch.manual_seed(seed)).images[0]
    handle.remove()
    return img

# Try it!
for strength in [50,65,80 ,-30,-40]:
    img = generate("a person", strength=strength, seed=123)
    img.save(f"result_strength_{strength}.jpg")
    img.show()