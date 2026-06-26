import sys
import os
import torch
# Add the specific directory
target_dir = "../"
#target_dir = "C:/Users/moham/Downloads/models/wan_21-vae2/"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
sys.path.append(target_dir)
from utils.common import plt_sequence
from utils.common import parameter_count
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from data.loader import FrameVideoDataset
import random
from torchvision import transforms, utils
device = "cuda:0" if torch.cuda.is_available() else "cpu"
from torch.nn.utils import clip_grad_norm_
from einops import rearrange
import torch
from models.vanilla_vae import AutoencoderKL


import torch
from models.vanilla_vae import AutoencoderKL

device = "cuda" if torch.cuda.is_available() else "cpu"

vae = AutoencoderKL(in_channels=3, latent_dim=3, num_blocks=2)

vae.to(device)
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
        img=img[:,:175,:]
        if self.transform:
            img = self.transform(img)
        return img

transform = transforms.Compose([

    #transforms.Resize((160, 160)),
    #transforms.RandomRotation(degrees=60),
    #transforms.RandomAffine(degrees=0, translate=(0.2, 0.2)),
    transforms.Resize((160, 160))
])
import torch
import torchvision.transforms.v2 as transforms2

# Define your augmentation pipeline (works on both single images and batches)
augmentations = transforms2.Compose([
    
    transforms.Resize((160, 160))#,interpolation=InterpolationMode.NEAREST),
    #transforms.ColorJitter(brightness=0.2, contrast=0.2),
    #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

'''transforms.RandomApply(
        [transforms.RandomCrop(size=(90, 90))],
        p=0.3  # 50% chance to crop
    ),
    transforms.RandomApply(
        [transforms.RandomRotation(degrees=30)],
        p=0.3  # 50% chance to crop
    ),'''








dataset = FrameDataset("../../atari_v1/randomscreens/", transform)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
optimizer_vae = torch.optim.AdamW(vae.parameters(), lr=1e-5) 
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
# =========================
# VAE-GAN TRAINING LOOP
# =========================
sample_dir = "/vol/hd2/users/alipour/homunculus_exp_res/vae"
os.makedirs(sample_dir, exist_ok=True)
len_data=len(dataset)
num_epochs = 300
start=0
l1_weight     = 1
kl_weight     = 1e-4
     # epochs without GAN
patch_weight=0
prevloss=100000
for epoch in range(start,num_epochs):

    progress = tqdm(dataloader, desc=f"Epoch {epoch}")
    total = 0
    vae.train()
    for i, images in enumerate(progress):

        images = augmentations(images).to(device)  # [B, T, C, H, W] or similar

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
        loss=l1_weight*recon_loss+kl_weight*kl_loss+criterion(recon,images)+30*F.mse_loss(mean,torch.zeros_like(mean))#+patch_weight*patch_loss
        loss.backward()
        clip_grad_norm_(vae.parameters(),max_norm=0.5)
        if i%4==0:
          optimizer_vae.step()
          optimizer_vae.zero_grad()

        # =========================
        # LOGGING / VIS
        # =========================


        progress.set_postfix({
            "loss": f"{total / ((i+1)*16):.1f}",

        })
        total += loss.item()
    print(f"Epoch {epoch} | Loss: {total / len(dataset):.1f}")
    vae.eval()
    with torch.no_grad():
        imgs = next(iter(dataloader))[0][:6].to(device) if isinstance(next(iter(dataloader)), (list, tuple)) else next(iter(dataloader))[:6].to(device)
        imgs=augmentations(imgs)
        recon,kl_loss = vae(imgs)
        
        grid = utils.make_grid(torch.cat([imgs, recon]), nrow=6)
        utils.save_image(grid, f"{sample_dir}/epoch_{epoch}.png")
    if loss.item()<prevloss:
        prevloss=loss.item()
        vae.save_pretrained("/vol/hd2/users/alipour/homunculus_checkpoints/vaecheck"+str(epoch))
