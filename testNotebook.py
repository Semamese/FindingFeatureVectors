import torch
from diffusers import StableDiffusionPipeline
from model import MLP
from utils_model import load_weights
import json

device='cuda'
pipe = StableDiffusionPipeline.from_pretrained(
    'stabilityai/stable-diffusion-2-1-base',
).to(device)

mlp=MLP(input_dim=8, resolution=512//64).to(device)
pipe.unet.set_controlnet(mlp)
pipe.unet=load_weights(pipe.unet, 'checkpoints/unet.pth')

concept_dict = json.load(open("checkpoints/concept_dict.json","r"))


# specify which concept vector to use.
condition=torch.zeros(1,len(concept_dict), device=device)
condition[:,concept_dict['female']]=1


gen = torch.Generator(device=device)

prompt = 'a photo of a doctor'
seed= 3967113
scale=7.5

gen.manual_seed(seed)

out = pipe(prompt=prompt, generator=gen, guidance_scale=scale, controlnet_cond=condition)
display(out.images[0])