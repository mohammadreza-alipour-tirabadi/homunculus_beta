import sys
import os
import torch
from einops import rearrange
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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
from models.vanilla_vae import AutoencoderKL2 as AutoencoderKL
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
device = "cuda" if torch.cuda.is_available() else "cpu"

'''model = AutoencoderKL(in_channels=3, latent_dim=3, kl_weight=0.01,
        base_channels=128,
        free_bits=0.1,
        sparsity_weight=0.01,  
        num_blocks=2 )'''
model = AutoencoderKL.from_pretrained("/vol/hd2/users/alipour/experiments_better_vae/training_vae_outputs/Lcpt")
model.to(device)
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
        return img/0.88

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









dataset1 = FrameDataset("../../atari_v1/randomscreens/", transform)

import shutil

def save_checkpoint(save_path, model, optimizer, scheduler, scaler, epoch, global_step):
    """Save everything needed to resume training."""
    torch.save({
        'epoch': epoch,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
    }, "/vol/hd2/users/alipour/experiments_better_vae/"+str(global_step)+".pt")
    model.save_pretrained("/vol/hd2/users/alipour/experiments_better_vae/")
    print(f"  ✓ Checkpoint saved to {save_path}")

def load_checkpoint(load_path, model, optimizer=None, scheduler=None, scaler=None, device='cuda'):
    """Load checkpoint and return epoch, global_step. Model is loaded in-place."""
    checkpoint = torch.load(load_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    epoch = checkpoint['epoch']
    global_step = checkpoint['global_step']
    print(f"🔄 Resumed from {load_path} at epoch {epoch}, step {global_step}")
    return epoch, global_step
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True   # if using Ampere or newer
import os
import shutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image, make_grid
from tqdm.notebook import tqdm
from IPython.display import display, Image as imagee

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True

# ---------- Settings ----------

train_loader = DataLoader(dataset1, batch_size=32, shuffle=True)
val_loader = None
epochs = 100
lr = 1e-4
kl_warmup_steps = 500
clip_grad = 1.0
sample_every = 5
output_dir = "/vol/hd2/users/alipour/experiments_better_vae/training_vae_outputs2/"
device = "cuda"
resume = True   # set to False to start fresh
model.train()
# ---------- Gradient accumulation ----------
accumulation_steps = 4  # set to 1 for no accumulation

os.makedirs(output_dir, exist_ok=True)
model.to(device)

# ---------- Optimizer, Scheduler, Scaler ----------
optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))

# Number of optimizer steps per epoch (rounded up for final partial accumulation)
steps_per_epoch = len(train_loader)
total_optimizer_steps = (epochs * steps_per_epoch + accumulation_steps - 1) // accumulation_steps

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=total_optimizer_steps, eta_min=1e-6
)
scaler = torch.amp.GradScaler('cuda')

# ---------- Resume or start from scratch ----------
start_epoch = 25
global_step = 25*1250
latest_ckpt = os.path.join("/vol/hd2/users/alipour/experiments_better_vae/training_vae_outputs/Lcpt/", "pytorch_model.bin")

if resume and os.path.exists(latest_ckpt):
    start_epoch, global_step = load_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler, device)
    start_epoch += 1   # resume from next epoch
else:
    print("Starting training from scratch.")

# Fixed sample batch for visualisation
if val_loader is not None:
    sample_batch = next(iter(val_loader))
else:
    sample_batch= next(iter(train_loader))
sample_batch = sample_batch.to(device)[:32]

# ---------- Training ----------
for epoch in range(start_epoch, epochs + 1):
    model.train()
    epoch_recon, epoch_kl, epoch_sparse = 0.0, 0.0, 0.0

    optimizer.zero_grad()   # clear gradients at the start of each accumulation cycle
    pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}/{epochs}")

    for batch_idx, x in pbar:
        x = x.to(device)

        anneal_factor = min(1.0, global_step / kl_warmup_steps) if kl_warmup_steps > 0 else 1.0
        kl_weight = anneal_factor * model.kl_weight

        with torch.amp.autocast('cuda'):
            recon_logits, kl_loss, sparsity_loss = model(x, kl_weight_override=kl_weight)
            #recon_loss = F.binary_cross_entropy_with_logits(recon_logits, x, reduction='mean')
            recon_loss = F.l1_loss(recon_logits, x, reduction='sum')
            loss = recon_loss + 0.5*kl_loss + 1000*sparsity_loss+criterion(F.sigmoid(recon_logits),x)

        # Normalize loss for accumulation
        loss = loss / accumulation_steps
        scaler.scale(loss).backward()

        # Perform optimizer step only after accumulation_steps micro-batches (or at epoch end)
        if batch_idx % accumulation_steps == 0 or batch_idx == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()   # ready for next accumulation cycle

        global_step += 1
        # Loss reporting (scale back to “per-example” level for readability)
        epoch_recon += recon_loss.item()
        epoch_kl += kl_loss.item()
        epoch_sparse += sparsity_loss.item()
        if global_step%200==0:
            print({
                'recon': f"{recon_loss.item():.4f}",
                'kl': f"{kl_loss.item():.4f}",
                'sparse': f"{sparsity_loss.item():.4f}" if model.sparsity_weight > 0 else '-',
                'β': f"{kl_weight:.3f}"
            })

    avg_recon = epoch_recon / len(train_loader)
    avg_kl = epoch_kl / len(train_loader)
    avg_sparse = epoch_sparse / len(train_loader)
    print(f"Epoch {epoch:3d} | Recon: {avg_recon:.4f} | KL: {avg_kl:.4f} "
          f"| Sparsity: {avg_sparse:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

    # ---------- Save latest checkpoint (every epoch) ----------
    save_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler, epoch, global_step)

    # ---------- Sample & keep periodic snapshot ----------
    if epoch % sample_every == 0:
        model.eval()
        with torch.no_grad(), torch.amp.autocast('cuda'):
            z, _, _ = model.encode(sample_batch)
            recon_logits = model.decode(z)
            recon_sample = torch.sigmoid(recon_logits)
            comparison = torch.cat([sample_batch, recon_sample], dim=0)
            grid = make_grid(comparison, nrow=sample_batch.size(0), padding=2, normalize=False)
            save_path = os.path.join(output_dir, f"epoch_{epoch:03d}.png")
            save_image(grid, save_path)
            grid = make_grid(z, nrow=sample_batch.size(0), padding=2, normalize=False)
            save_path = os.path.join(output_dir, f"epoch_latent_{epoch:03d}.png")
            save_image(grid, save_path)
            print(f"  -> saved sample to {save_path}")
            

        # Also save a permanent checkpoint for this epoch (optional)
        permanent_ckpt = os.path.join(output_dir, f"checkpoint_epoch{epoch:03d}.pt")
        shutil.copy(latest_ckpt, permanent_ckpt)
        print(f"  -> saved permanent checkpoint {permanent_ckpt}")

        model.train()

# ---------- Final save ----------
model.save_pretrained(os.path.join(output_dir, "final_model"))
print("Training complete.")