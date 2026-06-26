import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
# Add the specific directory
target_dir = "../"
#target_dir = "C:/Users/moham/Downloads/models/wan_21-vae2/"
sys.path.append(target_dir)
from utils.common import plt_sequence
from utils.common import parameter_count
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from data.loader import FrameVideoDataset
import random
from torchvision import transforms, utils
device = "cuda" if torch.cuda.is_available() else "cpu"
from torch.nn.utils import clip_grad_norm_
import torch
from models.vanilla_vae import AutoencoderKL

device = "cuda" if torch.cuda.is_available() else "cpu"

vae = AutoencoderKL(in_channels=3, latent_dim=3, num_blocks=2,base_channels=128)
vae.to(device)
optimizer_vae = torch.optim.AdamW(vae.parameters(), lr=1e-4)
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from torchvision.transforms import InterpolationMode
class FrameDataset(Dataset):
    def __init__(self, frames_dir, transform=None):
        self.files = sorted(os.listdir(frames_dir))
        self.frames_dir = frames_dir
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.frames_dir, self.files[idx])
        img = Image.open(img_path).convert("RGB")
        img = transforms.functional.to_tensor(img)
        #img=img[:,:175,:]
        #if self.transform:
            #img = self.transform(img)
        return img

transform = transforms.Compose([

    #transforms.Resize((160, 160)),
    #transforms.RandomRotation(degrees=60),
    #transforms.RandomAffine(degrees=0, translate=(0.2, 0.2)),
    transforms.Resize((160, 160))
])
import torch
import torchvision.transforms.v2 as transforms2


dataset = FrameDataset("/vol/hd2/users/alipour/data/framestack_maxpool/", transform)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import torch.nn as nn
class Xloss_mask(nn.Module):
    def __init__(self,threshold):
        super(Xloss_mask,self).__init__()
        self.threshold=threshold
    def forward(self,target):
        #target=atarget.shape[0]
        mask=torch.zeros_like(target[0])
        for sample1 in target:
            for sample2 in target:
                mask=torch.logical_or(mask,(sample1-sample2)>self.threshold)
        return mask*1.0
makeup=Xloss_mask(0.0)
def criterion(a,b):
    im=rearrange(b,"(b q) c h w ->b q c h w",q=2)
    list1=[]
    for i in im:
        mask=makeup(i).unsqueeze(0)
        list1.append(mask)
        list1.append(mask)
    mask=torch.cat(list1,dim=0)
    #return mask
    #mask=makeup(b)
    return torch.sum(torch.abs(a-b)*mask)
#top_k_patchwise_loss(torch.rand(4,3,1,160,160),torch.rand(4,3,1,160,160),10,3)
class Annealer:
    def __init__(self, start, end, steps, schedule='linear'):
        self.start = start
        self.end = end
        self.steps = steps
        self.schedule = schedule
        self.current_step = 0

    def step(self):
        self.current_step = min(self.current_step + 1, self.steps)

    @property
    def value(self):
        progress = self.current_step / self.steps
        if self.schedule == 'linear':
            return self.start + (self.end - self.start) * progress
        elif self.schedule == 'cosine':
            return self.end + 0.5 * (self.start - self.end) * (1 + math.cos(math.pi * progress))
        # add more schedules...

# Usage:
epochs=30
total_steps=epochs*len(dataloader)/4
kl_annealer = Annealer(start=0.0, end=0.000001, steps=7500, schedule='cosine')
sparse_annealer = Annealer(start=0.0, end=8, steps=total_steps, schedule='cosine')
xloss_annealer = Annealer(start=0.0, end=0.98, steps=total_steps, schedule='cosine')
LR_annealer = Annealer(start=0.0002, end=0.0000001, steps=total_steps, schedule='cosine')

import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
import numpy as np

# Assume you already have your dataset
# dataset = MyDataset()

# Number of samples you want to keep (e.g., 1000)
num_samples = 30000

# Generate random indices
indices = list(range(len(dataset)))
np.random.shuffle(indices)
selected_indices = indices[:num_samples]

# Create a sampler
sampler = SubsetRandomSampler(selected_indices)

# Create the DataLoader - IMPORTANT: set shuffle=False when using a sampler
dataloader = DataLoader(dataset, batch_size=8, sampler=sampler)
# ...
from einops import rearrange
import math
# =========================
# VAE-GAN TRAINING LOOP
# =========================
sample_dir = "/vol/hd2/users/alipour/samples3m_vanilla3full_nonsparse_maxpool"
os.makedirs(sample_dir, exist_ok=True)
len_data=len(dataset)
num_epochs = 30
start=0


prevloss=100000
for epoch in range(start,num_epochs):

    progress = tqdm(dataloader, desc=f"Epoch {epoch}")
    total = 0
    vae.train()
    for i, images in enumerate(progress):

        images = images.to(device)  # [B, T, C, H, W] or similar

        # =========================
        # VAE FORWARD
        # =========================
        #recon,kl_loss = vae(images)
        
        mean, logvar = vae.encoder(images)
        std = torch.exp(0.5 * logvar)
        z = mean + torch.randn_like(std) * std
        recon = vae.decoder(z)

        kl_loss = vae.kl_weight * torch.mean(
            -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=[1, 2, 3])
        )
        
        recon_loss = F.mse_loss(recon, images,reduction="sum")
        
        #patch_loss=top_k_patchwise_loss(images,reconstructions,10,3)




        # =========================
        # DISCRIMINATOR STEP
        # =========================
        loss=((1-xloss_annealer.value)*recon_loss+
              kl_annealer.value*kl_loss+
              xloss_annealer.value*criterion(recon,images))
              #0.1*F.mse_loss(mean,torch.zeros_like(mean),reduction="sum"))#+patch_weight*patch_loss
        loss=loss/4
        loss.backward()
        clip_grad_norm_(vae.parameters(),max_norm=0.5)
        if i%16==0:
            optimizer_vae.step()
            optimizer_vae.zero_grad()
            LR_annealer.step()
            xloss_annealer.step()
            sparse_annealer.step()
            kl_annealer.step()
            for param_group in optimizer_vae.param_groups:
                param_group['lr'] = 5e-6#LR_annealer.value 
        # =========================
        # LOGGING / VIS
        # =========================


        progress.set_postfix({
            "loss": f"{total / ((i+1)*16):.1f}",
            "lr" :str(LR_annealer.value),
            "kl" :str(kl_annealer.value),
            "xloss" :str(xloss_annealer.value),
            "sparse":str(sparse_annealer.value)
        })
        total += loss.item()
    print(f"Epoch {epoch} | Loss: {total / len(dataset):.1f}")
    vae.eval()
    with torch.no_grad():
        imgs = next(iter(dataloader))[0][:6].to(device) if isinstance(next(iter(dataloader)), (list, tuple)) else next(iter(dataloader))[:6].to(device)
        imgs=augmentations(imgs)
        mean, logvar = vae.encoder(imgs)
        std = torch.exp(0.5 * logvar)
        z = mean + torch.randn_like(std) * std
        recon = vae.decoder(z)
        grid = utils.make_grid(torch.cat([imgs,recon],dim=0), nrow=6)
        utils.save_image(grid, f"{sample_dir}/epoch_custom_{epoch}.png")
        grid = utils.make_grid(z, nrow=6)
        utils.save_image(grid, f"{sample_dir}/epoch_custom_latent_{epoch}.png")
    if loss.item()<prevloss:
        prevloss=loss.item()
        vae.save_pretrained(sample_dir+"/checkpoints3_nonsparse_maxpool/"+str(epoch))
        torch.save(optimizer_vae.state_dict(), sample_dir+'/checkpoints3_nonsparse_maxpool/'+str(epoch)+'opt.pth')