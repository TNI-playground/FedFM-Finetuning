
# LoRA Fine-Tuning on CIFAR-100 using Stable Diffusion UNet
# Requirements: diffusers, transformers, datasets, accelerate, peft, torch

import torch
from diffusers import UNet2DConditionModel, DDPMScheduler, StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
from transformers import CLIPTokenizer
from torchvision.datasets import CIFAR100
from torchvision import transforms
from torch.utils.data import DataLoader
from accelerate import Accelerator
from tqdm import tqdm
import os

# Config
model_name = "CompVis/stable-diffusion-v1-4"
output_dir = "./lora-cifar100"
batch_size = 1
resolution = 256
max_train_steps = 500
lr = 1e-4
rank = 4  # LoRA rank

accelerator = Accelerator(mixed_precision="fp16")
device = accelerator.device

# Prepare CIFAR-100
transform = transforms.Compose([
    transforms.Resize((resolution, resolution)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

cifar = CIFAR100(root="./data", train=True, download=True, transform=transform)
dataloader = DataLoader(cifar, batch_size=batch_size, shuffle=True)

# Load pre-trained model
pipe = StableDiffusionPipeline.from_pretrained(model_name, torch_dtype=torch.float16)
pipe.to(device)
unet = pipe.unet
unet.enable_gradient_checkpointing()
unet.enable_xformers_memory_efficient_attention()

# Apply LoRA
lora_config = LoraConfig(
    r=rank,
    lora_alpha=16,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.1,
    bias="none",
    task_type="UNET"
)
unet = get_peft_model(unet, lora_config)

optimizer = torch.optim.AdamW(unet.parameters(), lr=lr)

unet, optimizer, dataloader = accelerator.prepare(unet, optimizer, dataloader)

# Dummy text prompts
tokenizer = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
prompt = ["a photo of a {}.".format(cifar.classes[label]) for _, label in cifar]

def text_embeddings(prompt_list):
    inputs = tokenizer(prompt_list, padding="max_length", max_length=77, return_tensors="pt").input_ids
    return pipe.text_encoder(inputs.to(device))[0]

# Training loop
unet.train()
for step, (images, labels) in enumerate(tqdm(dataloader)):
    if step >= max_train_steps:
        break

    prompts = ["a photo of a {}.".format(cifar.classes[label]) for label in labels]
    text_embeds = text_embeddings(prompts)

    latents = pipe.vae.encode(images.to(device).half()).latent_dist.sample()
    noise = torch.randn_like(latents)
    timesteps = torch.randint(0, 1000, (latents.shape[0],), device=device).long()

    noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)
    noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=text_embeds).sample

    loss = torch.nn.functional.mse_loss(noise_pred, noise)
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()

    if step % 100 == 0:
        print(f"Step {step} | Loss: {loss.item()}")

# Save only LoRA weights
os.makedirs(output_dir, exist_ok=True)
unet.save_pretrained(output_dir)
