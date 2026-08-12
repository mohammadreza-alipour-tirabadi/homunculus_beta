 
import sys
import os
import torch
# Add the specific directory
target_dir = "../"
#target_dir = "C:/Users/moham/Downloads/models/wan_21-vae2/"
sys.path.append(target_dir)
from utils.common import plt_sequence
from utils.common import parameter_count
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm.notebook import tqdm
from data.loader import FrameVideoDataset
import random
from torchvision import transforms, utils
device = "cuda" if torch.cuda.is_available() else "cpu"
from torch.nn.utils import clip_grad_norm_
import torch
from models.vanilla_vae import AutoencoderKL

device = "cuda" if torch.cuda.is_available() else "cpu"

vae = AutoencoderKL(in_channels=3, latent_dim=4, num_blocks=3)
vae.to(device)
import os
import shutil

def dump_frames(
    source_root,
    output_dir,
    max_frames=3000,
    extensions=(".jpg", ".png", ".jpeg"),
    full_folders=None          # list of folder names to collect fully
):
    """
    Copy frames from source_root to output_dir.

    For each subfolder, only the last half of its image files (sorted) are taken,
    unless the folder name is listed in full_folders – then all its files are taken.

    Args:
        source_root: root directory to walk through.
        output_dir: destination directory.
        max_frames: maximum number of frames to copy overall.
        extensions: tuple of image file extensions.
        full_folders: list of folder names (or paths relative to source_root)
                      that should be copied entirely from start.
    """
    os.makedirs(output_dir, exist_ok=True)
    copied = 0
    full_folders = full_folders or []

    # Walk through all subdirectories
    for root, _, files in os.walk(source_root):
        # Filter and sort image files
        image_files = sorted([f for f in files if f.lower().endswith(extensions)])
        if not image_files:
            continue

        # Determine whether this folder should be taken fully
        rel_path = os.path.relpath(root, source_root)
        take_all = any(
            rel_path == folder or os.path.basename(root) == folder
            for folder in full_folders
        )

        if take_all:
            selected_files = image_files
            print(f"Taking ALL frames from: {rel_path} ({len(selected_files)} files)")
        else:
            # Take only the second half
            start_idx = len(image_files) // 2
            selected_files = image_files[start_idx:]
            print(f"Taking last half from: {rel_path} ({len(selected_files)} of {len(image_files)} files)")

        # Copy selected files
        for fname in selected_files:
            if copied >= max_frames:
                print(f"Reached {max_frames} frames. Stopping.")
                return

            src_path = os.path.join(root, fname)
            # Avoid filename collisions by prefixing with an index
            new_name = f"{copied:06d}_{fname}"
            dst_path = os.path.join(output_dir, new_name)
            shutil.copy2(src_path, dst_path)
            copied += 1

    print(f"Copied {copied} frames total.")
    dump_frames(
    source_root="../data/atari_v1/screens/mspacman/",
    output_dir="../data/atari_v1/Random_screans",
    max_frames=32768,
    full_folders=["1","5"]          # or a relative path like "mspacman/level1"
)
optimizer_vae = torch.optim.AdamW(vae.parameters(), lr=1e-4) 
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
 # =========================
# VAE-GAN TRAINING LOOP
# =========================
sample_dir = "../checkpoints/samples3m_vanilla"
os.makedirs(sample_dir, exist_ok=True)
len_data=len(dataset)
num_epochs = 70
start=0
l1_weight     = 0.7
kl_weight     = 1e-3
     # epochs without GAN
patch_weight=0
prevloss=100000
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)

for epoch in range(start,num_epochs):

    progress = tqdm(dataloader, desc=f"Epoch {epoch}")
    total = 0
    vae.train()
    
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in opt.param_groups:
            param_group['lr'] = lr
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
        if i%8==0:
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
        vae.save_pretrained("./checkpoints/vanilla_vae")
