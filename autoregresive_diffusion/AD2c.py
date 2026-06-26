import sys
import os
import os
import time
import torch
throttle_sec=0.02
# Add the specific directory
target_dir = "../"
sys.path.append(target_dir)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from utils.common import plt_sequence, parameter_count, sample_diffusion_autoreg2 as sample
from torch.utils.data import DataLoader
import torch.nn.functional as F
from data.loader import FrameVideoDataset4
import random
from torchvision import transforms, utils
device = "cuda:0"
from einops import *
from models.transformer import DIT
import yaml
from tqdm import tqdm
import argparse
import os
import numpy as np
from torch.optim import AdamW

from utils.linear_scheduler import LinearNoiseScheduler
from models.vanilla_vae import AutoencoderKL
import copy
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
import os
from torch.amp import GradScaler, autocast
import numpy as np
import pandas as pd
import random
import copy
from einops import rearrange

# ========== NULL‑PROOF: logging setup ==========
import logging
from datetime import datetime
data_path="/vol/hd1/users/kherad/alipour/atari_v1/screens/mspacman/"
null_logger = logging.getLogger('null_proof')
null_logger.setLevel(logging.WARNING)
fh = logging.FileHandler('null_errors.log')
fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
null_logger.addHandler(fh)
# also print to console
null_logger.addHandler(logging.StreamHandler())
# ===============================================

with open('../config/config_auto_diff.yaml', 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)
    print(config)

model = DIT(config=config["dit_params"]).to(device)

vae = AutoencoderKL.from_pretrained("/vol/hd2/users/alipour/modelshd2/vaemaxpool/")
vae.to(device)
vae.eval()
for param in vae.parameters():
    param.requires_grad = False

diffusion_config = config['diffusion_params']
scheduler_noise = LinearNoiseScheduler(
    num_timesteps=diffusion_config['num_timesteps'],
    beta_start=diffusion_config['beta_start'],
    beta_end=diffusion_config['beta_end']
)

im_dataset = FrameVideoDataset4(
    root_dir=data_path,
    frames_per_clip=5,
    frame_size=(160, 160),
    frame_crop=(160, 175),
)
val_dataset = FrameVideoDataset4(
    root_dir=data_path,
    frames_per_clip=5,
    frame_size=(160, 160),
    frame_crop=(160, 175),
)

train_config = config['train_params']
num_epochs = train_config['dit_epochs']
acc_steps = train_config['dit_acc_steps']

# ========== NULL‑PROOF: check basic dataset sanity ==========
if im_dataset.episode_count == 0:
    raise RuntimeError("Training dataset has 0 episodes. Exiting.")
if val_dataset.episode_count == 0:
    raise RuntimeError("Validation dataset has 0 episodes. Exiting.")
# ============================================================

def middle_heavy_probs(T, concentration=2.0):
    t = torch.arange(T, dtype=torch.float32)
    t_norm = (t + 0.5) / T
    p = (t_norm * (1 - t_norm)) ** (concentration - 1)
    return p / p.sum()

probs = middle_heavy_probs(diffusion_config['num_timesteps'], concentration=1.8).to(device)

class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())
        for p in self.shadow.values():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        model_state = model.state_dict()
        for name, param in model_state.items():
            if name in self.shadow:
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

ema_decay = 0.999
ema_model = EMA(model, decay=ema_decay)
criterion = torch.nn.MSELoss(reduction="sum")
peak_lr = 1e-4
min_lr  = 1e-6
optimizer = model.configure_optimizers(
    weight_decay=0.01, learning_rate=1e-4, betas=(0.9, 0.95), device_type=device
)
total_step_count = 0
max_target_steps = train_config["max_steps"]
start_episode = 0
total_optimizer_steps = max_target_steps // acc_steps

warmup_steps  = int(total_optimizer_steps * 0.01)
plateau_steps = int(total_optimizer_steps * 0.70)
cosine_steps  = total_optimizer_steps - warmup_steps - plateau_steps

warmup = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
plateau = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
cosine = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=min_lr)

scheduler = SequentialLR(
    optimizer,
    schedulers=[warmup, plateau, cosine],
    milestones=[warmup_steps, warmup_steps + plateau_steps]
)

# Windows threading
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
torch.backends.cuda.enable_flash_sdp(True)

scaler = GradScaler(device)
log_history = []
Mean= torch.tensor([-0.3267,  0.2832,  0.2116], device='cuda:0')
Std= torch.tensor([1.7527, 2.0345, 1.2003], device='cuda:0')
import torch
def normalize_latents(latents, mean, std):
    """Normalize latents of shape (B, C, H, W) with mean/std of shape (C,)."""
    # Reshape to (1, C, 1, 1) for correct broadcasting
    m = mean.view(1, -1, 1, 1)
    s = std.view(1, -1, 1, 1)
    return (latents - m) / (s+1e-6)

def denormalize_latents(latents, mean, std):
    """Denormalize latents of shape (B, C, H, W)."""
    m = mean.view(1, -1, 1, 1)
    s = std.view(1, -1, 1, 1)
    return latents * s + m
def create_temporal_ar_mask_with_last_global(T: int, P: int) -> torch.Tensor:
    """
    Temporal AR mask where each frame can attend to:
      - all frames <= current frame (causal)
      - ALL patches of the last frame (global access)

    Token order: [frame0_p0, ..., frame0_p{P-1}, ..., frame_{T-1}_p0, ...]
    Returns: additive mask of shape (1, 1, T*P, T*P), 0 = allowed, -inf = masked
    """
    total = T * P
    frames = torch.arange(5, dtype=torch.int32) 
    frame_id = torch.repeat_interleave(frames, 100, dim=None, output_size=None)
    
    allowed = torch.logical_or((frames.unsqueeze(1)>=frame_id.unsqueeze(0)) , (torch.full((T,1),T-1)==frame_id.unsqueeze(0)))
      

    mask = torch.zeros(T, total)
    mask[~allowed] = float('-inf')
    return mask.unsqueeze(1).unsqueeze(1)  
from utils.linear_scheduler import LinearNoiseScheduler
base_mask=create_temporal_ar_mask_with_last_global(5,100)[1:4,:,:,:].to(device)
def auto_noise_adder(clean_image,t_diff,t,hops):
    noise=torch.randn_like(clean_image).to(device)
    B = clean_image.size(0)
    noisy_parts = scheduler_noise.add_noise(clean_image, noise, t_diff)
    image_list = []
    mask=torch.repeat_interleave(base_mask,B,dim=0)
    t_diff=torch.repeat_interleave(t_diff,3,dim=0)
    for i in range(1,t-1):
        temp=clean_image.clone()
        temp[:,:,i:i+1,:,:] = noisy_parts[:,:,i:i+1,:,:]
        image_list.append(temp)
    return torch.cat(image_list,dim=0),noise,mask,t_diff,torch.repeat_interleave(hops,3,dim=0)
check_point_dir="/vol/hd2/users/alipour/checkpoints2/AD_nonsparse_16xcomp3/"
result_sample_dir="/vol/hd2/users/alipour/samples2/AD_nonsparse_16xcomp3/"
os.makedirs(check_point_dir, exist_ok=True)
os.makedirs(result_sample_dir, exist_ok=True)


   # next epoch
# step_in_epoch = ckpt['step_in_epoch'] if you need to resume exactly mid-epoch

# Restore RNG states for reproducibility
#torch.set_rng_state(ckpt['rng_state'])
#torch.cuda.set_rng_state(ckpt['cuda_rng_state'])


# Load checkpoint
total_step_count=160010
# Load checkpoint
ckpt = torch.load("/vol/hd2/users/alipour/checkpoints2/AD_nonsparse_16xcomp3/160010.pth", map_location=device)
print("loaded checkpoint")
# Restore model
model.load_state_dict(ckpt['model_state_dict'])

# Restore EMA shadow
ema_model.shadow = ckpt['ema_shadow']

# Restore optimizer (must re-create optimizer before loading state)
optimizer.load_state_dict(ckpt['optimizer_state_dict'])

# Restore scheduler (after optimizer)
scheduler.load_state_dict(ckpt['scheduler_state_dict'])

# Restore GradScaler
scaler.load_state_dict(ckpt['scaler_state_dict'])

# Restore loop position
start_episode = ckpt['episode']
   # next epoch
# step_in_epoch = ckpt['step_in_epoch'] if you need to resume exactly mid-epoch

# Restore RNG states for reproducibility
#torch.set_rng_state(ckpt['rng_state'])
#torch.cuda.set_rng_state(ckpt['cuda_rng_state'])

# Move model back to device (if needed)
model.to(device)
while True:
    # ========== NULL‑PROOF: episode loop bounds ==========
    max_ep = im_dataset.episode_count - 100
    if max_ep <= start_episode:
        null_logger.warning("No valid episodes left (start_episode >= max_ep). Breaking.")
        break
    # =====================================================
    
    for episode in range(start_episode, max_ep):
        compatible125=im_dataset.set_episode(episode)
        
        # NULL‑PROOF: ensure len_per_ep > 0
        if im_dataset.episode.shape[1] == 0:
            null_logger.warning(f"Episode {episode}: im_dataset.episode.shape[1] is 0, skipping.")
            continue
        im_dataset.len_per_ep = im_dataset.episode.shape[1] * 5
        if im_dataset.total_frames<= 5:
            null_logger.warning(f"Episode {episode}: im_dataset.len_per_ep <= 0, skipping.")
            continue

        # Validation episode selection
        val_ep = random.randint(270, 300)
        val_dataset.set_episode(val_ep)
        if val_dataset.total_frames == 0:
            null_logger.warning(f"Val episode {val_ep} has shape[1]==0, falling back to episode 282.")
            val_dataset.set_episode(270)
        # NULL‑PROOF: ensure val len > 0
        if val_dataset.total_frames<= 5:
            null_logger.warning(f"Episode {episode}: im_dataset.len_per_ep <= 0, skipping.")
            continue
        if val_dataset.episode.shape[1] // 10 <= 0:
            val_dataset.len_per_ep = 1  # fallback to minimal
        else:
            val_dataset.len_per_ep = val_dataset.episode.shape[1] // 10

        val_dataset.hop_length = random.randint(1, 128)
        epoch_idx = 1
        losses = []
        step_count = 0

        # ========== NULL‑PROOF: create loaders only if length >0 ==========
        if im_dataset.len_per_ep <= 0:
            null_logger.warning(f"Episode {episode}: im_dataset.len_per_ep <= 0, cannot create DataLoader.")
            continue
        data_loader = DataLoader(im_dataset, batch_size=train_config["dit_batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=train_config["dit_batch_size"], shuffle=True)
        # ====================================================================

        for im_batch in data_loader:
            if compatible125:
                probs1 = [0.22, 0.22, 0.22, 0.34]   # example: 10%, 20%, 30%, 40%

                # Sample once
                im_dataset.hop_length = int(5**int(random.choices(population=[0, 1, 2, 3], weights=probs1, k=1)[0]))
            else:
                im_dataset.hop_length = int(5**random.randint(0, 2))
            im, msk, hops = im_batch

            # ---------- NULL‑PROOF: check batch validity ----------
            if im is None or msk is None or hops is None:
                null_logger.warning(f"Episode {episode}, step {step_count}: got None in batch. Skipping.")
                continue
            if im.numel() == 0:
                null_logger.warning(f"Episode {episode}, step {step_count}: empty image tensor. Skipping.")
                continue
            # ------------------------------------------------------

            hops = hops.to(device)
            step_count += 1
            b, c, t, h, w = im.shape
            im = rearrange(im, "b c t h w -> (b t) c h w").to(device, memory_format=torch.channels_last)

            try:
                with autocast(device):
                    im, _ = vae.encoder(im)
            except Exception as e:
                null_logger.warning(f"Episode {episode}, step {step_count}: VAE encoder error: {e}. Skipping batch.")
                continue

            # ---------- NULL‑PROOF: check VAE output ----------
            if im is None or torch.isnan(im).any():
                null_logger.warning(f"Episode {episode}, step {step_count}: VAE output is None or NaN. Skipping.")
                continue
            # ---------------------------------------------------

            im = normalize_latents(im,Mean,Std)
            im = im.to(device, memory_format=torch.channels_last)
            im = rearrange(im, "(b t) c h w -> b c t h w", b=b, t=t)
            
            torch.cuda.synchronize()  
            time.sleep(throttle_sec)
            with autocast(device):
                noise = torch.randn_like(im)[:, :, 1:t-1, :, :]
               
                noisy_im = im.detach().clone()
                t_diff = torch.multinomial(probs, im.shape[0], replacement=True)
                noisy_im,noise,mask,t_diff,hops=auto_noise_adder(noisy_im,t_diff,5,hops)

                pred = model(noisy_im, t_diff, hops,mask=mask)
                loss=0
                for frame in range(1,4): 
                    for seq in range(noisy_im.size(0)//3):
                    
                        #plt_sequence(noisy_im[seq+4*(frame-1),:,frame:frame+1,:,:])
                        loss += criterion(pred[seq+(noisy_im.size(0)//3)*(frame-1),:,frame:frame+1,:,:], noise[seq,:,frame:frame+1,:,:])

            # ---------- NULL‑PROOF: check loss ----------
            if torch.isnan(loss) or torch.isinf(loss):
                null_logger.warning(f"Episode {episode}, step {step_count}: loss is NaN/Inf. Skipping optimizer step.")
                losses.append(float('nan'))
                continue
            # --------------------------------------------

            losses.append(loss.item())
            loss = loss / acc_steps
            scaler.scale(loss).backward()
            total_step_count += 1

            if total_step_count % acc_steps == 0:
                # ---------- NULL‑PROOF: gradient clipping ----------
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                ema_model.update(model)
                # ----------------------------------------------------

            log_entry = {
                "type": "mid_epoch",
                "episode": episode,
                "epoch": epoch_idx,
                "train_loss": np.mean(losses),
                "val_loss": 0,
                "lr": scheduler.get_last_lr()[0],
                "global_step": total_step_count,
            }
            log_history.append(log_entry)
            if total_step_count%300==0:
                print(f"Train loss: {np.mean(losses):.4f}")

            # Sampling / checkpointing (unchanged)
            if total_step_count % 8000 == 10:
                print("sampling nigga")
                training_state = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_model.shadow)
                model.eval()
                with torch.no_grad():
                    sample(
                            model,
                            scheduler_noise,
                            result_sample_dir + str(total_step_count),
                            vae,
                            noisy_im.to(torch.float32)[:train_config["dit_batch_size"]],
                            hops[:train_config["dit_batch_size"]],
                            device_samp=device,
                            base_mask=base_mask
                        )
                save_dict = {
                    'model_config':model.config,
                    'model_state_dict': model.state_dict(),
                    'ema_shadow': ema_model.shadow,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'episode': episode,
                    'epoch': epoch_idx,
                    'step_in_epoch': step_count,
                    'rng_state': torch.get_rng_state(),
                    'cuda_rng_state': torch.cuda.get_rng_state(),
                }
                df = pd.DataFrame(log_history)
                df.to_csv(check_point_dir + str(total_step_count) + ".csv", index=False)
                torch.save(save_dict, check_point_dir+str(total_step_count)+".pth")
                model.load_state_dict(training_state)
                model.train()
                del im, noisy_im, pred, noise, t_diff, hops, mask
                # Optionally call empty_cache() every N steps to avoid overhead
                if total_step_count % 100 == 0:
                    torch.cuda.empty_cache()
                if total_step_count > (max_target_steps) - 1:
                    break
        
        # =================== VALIDATION ===================
        model.eval()
        val_losses = []
        saved_hop = val_dataset.hop_length if hasattr(val_dataset, 'hop_length') else None
        val_dataset.hop_length = int(5**random.randint(0, 3))

        with torch.no_grad():
            for val_batch in val_loader:
                im_val, msk_val, hops_val = val_batch

                # ---------- NULL‑PROOF: val batch check ----------
                if im_val is None or msk_val is None or hops_val is None:
                    null_logger.warning(f"Validation: got None batch (episode {val_ep}). Skipping.")
                    continue
                if im_val.numel() == 0:
                    null_logger.warning(f"Validation: empty tensor (episode {val_ep}). Skipping.")
                    continue
                # -------------------------------------------------

                hops_val = hops_val.to(device)
                b_val, c_val, t_val, h_val, w_val = im_val.shape
                im_val = rearrange(im_val, "b c t h w -> (b t) c h w").to(device, memory_format=torch.channels_last)

                try:
                    with autocast(device):
                        im_val, _ = vae.encoder(im_val)
                except Exception as e:
                    null_logger.warning(f"Validation VAE error: {e}. Skipping batch.")
                    continue

                if im_val is None or torch.isnan(im_val).any():
                    null_logger.warning("Validation VAE output is None/NaN. Skipping.")
                    continue

                im_val=normalize_latents(im_val,Mean,Std)
                im_val = im_val.to(device, memory_format=torch.channels_last)
                im_val = rearrange(im_val, "(b t) c h w -> b c t h w", b=b_val, t=t_val)

                with autocast(device):
                   
                    t_diff_val = torch.randint(0, diffusion_config['num_timesteps'],
                                              (im_val.shape[0],)).to(device)
                    noisy_im_val = im_val.detach().clone()
                    noisy_im_val,noise_val,mask,t_diff_val,hops_val=auto_noise_adder(noisy_im_val,t_diff_val,5,hops_val)
                    pred_val = model(noisy_im_val, t_diff_val, hops_val,mask=mask)
                    
                    loss_val=0
                    for frame in range(1,4): 
                        for seq in range(noisy_im_val.size(0)//3):
                    
                            #plt_sequence(noisy_im[seq+4*(frame-1),:,frame:frame+1,:,:])
                            loss_val += criterion(pred_val[seq+(noisy_im_val.size(0)//3)*(frame-1),:,frame:frame+1,:,:], noise_val[seq,:,frame:frame+1,:,:])
                if not torch.isnan(loss_val):
                    val_losses.append(loss_val.item())
                else:
                    null_logger.warning(f"Validation loss NaN (episode {val_ep}).")
                #print("val batch finished")
        avg_val_loss = np.mean(val_losses) if val_losses else float('nan')
        if saved_hop is not None:
            val_dataset.hop_length = saved_hop

        log_history.append({
            "type": "epoch_end",
            "episode": episode,
            "epoch": epoch_idx,
            "train_loss": np.mean(losses),
            "val_loss": avg_val_loss,
            "lr": scheduler.get_last_lr()[0]
        })

        model.train()
        print(f'Finished episode {episode} | Train Loss: {np.mean(losses):.4f} | Val Loss: {avg_val_loss:.4f}')

        if total_step_count > (max_target_steps) - 1:
            break

    if total_step_count > (max_target_steps) - 1:
        break

print('Done Training ...')