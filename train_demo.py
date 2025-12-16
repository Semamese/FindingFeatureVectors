# train_demo.py — FIXED FOR FAST CONVERGENCE (BETTER LOSS DROP)

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import os
from tqdm import tqdm

# CONFIG
data_dir = "datasets/demo_woman"
output_dir = "vectors"
neutral_prompt = "a person"
max_steps = 800  # as requested
batch_size = 2
lr = 0.01  # increased for faster drop
device = "cuda"

os.makedirs(output_dir, exist_ok=True)

# Load in fp32
vae = AutoencoderKL.from_pretrained("Manojb/stable-diffusion-2-1-base", subfolder="vae")
text_encoder = CLIPTextModel.from_pretrained("Manojb/stable-diffusion-2-1-base", subfolder="text_encoder")
unet = UNet2DConditionModel.from_pretrained("Manojb/stable-diffusion-2-1-base", subfolder="unet")
tokenizer = CLIPTokenizer.from_pretrained("Manojb/stable-diffusion-2-1-base", subfolder="tokenizer")

vae.to(device); text_encoder.to(device); unet.to(device)
vae.eval(); text_encoder.eval(); unet.eval()
for p in vae.parameters(): p.requires_grad = False
for p in text_encoder.parameters(): p.requires_grad = False
for p in unet.parameters(): p.requires_grad = False

# Vector
concept_vector = torch.nn.Parameter(torch.randn(1, 1280, 8, 8, device=device) * 0.02)  # higher std for stronger start
optimizer = AdamW([concept_vector], lr=lr, weight_decay=0.01)

print("Initial vector norm:", concept_vector.norm().item())

# Neutral prompt
neutral_ids = tokenizer([neutral_prompt], padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
with torch.no_grad():
    neutral_emb = text_encoder(neutral_ids)[0]

# Dataset
class InfiniteDataset(Dataset):
    def __init__(self, folder):
        self.paths = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(('.jpg', '.png'))]
        print(f"Found {len(self.paths)} images")
        self.transform = transforms.Compose([
            transforms.Resize(512), transforms.CenterCrop(512),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    def __len__(self): return 1000000
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx % len(self.paths)]).convert("RGB")
        return self.transform(img)

dataset = InfiniteDataset(data_dir)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, persistent_workers=True, pin_memory=True)

def inject(module, input, output):
    return output + concept_vector

handle = None
print("Training started — better convergence")

for step, pixel_values in enumerate(tqdm(dataloader, total=max_steps)):
    if step >= max_steps: break

    pixel_values = pixel_values.to(device, non_blocking=True)

    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215

    noise = torch.randn_like(latents)
    noisy_latents = latents + 0.4 * noise  # increased for better signal

    if handle: handle.remove()
    handle = unet.mid_block.register_forward_hook(inject)

    pred = unet(noisy_latents,
                timestep=torch.tensor([500] * batch_size, device=device),
                encoder_hidden_states=neutral_emb.expand(batch_size, -1, -1)).sample

    handle.remove()

    loss = F.mse_loss(pred, noise)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([concept_vector], 1.0)
    optimizer.step()
    optimizer.zero_grad()

    # Cap norm (fixes growth)
    with torch.no_grad():
        norm = concept_vector.norm()
        if norm > 6.0:
            concept_vector.data = concept_vector.data * (6.0 / norm)

    if step % 100 == 0:
        print(f"Step {step:4d} • Loss: {loss.item():.4f} • Norm: {norm:.2f}")

name = data_dir.split("_")[-1]
torch.save(concept_vector, f"{output_dir}/{name}_vector.pt")
print(f"\nDONE! Saved {name}_vector.pt — test it now")