import sys
import os
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
# Add the specific directory
target_dir = "../"
#target_dir = "C:/Users/moham/Downloads/models/wan_21-vae2/"
sys.path.append(target_dir)
from utils.common import plt_sequence
from utils.common import parameter_count
from torch.utils.data import DataLoader
import torch.nn.functional as F

from data.loader import FrameVideoDataset3
import random
from torchvision import transforms, utils
device = "cuda:0" 
from einops import *
from models.transformer import DIT
from utils.common import sample_diffusion_no_latent as sample
import yaml
from tqdm import tqdm

import argparse
import os
import numpy as np

from torch.optim import AdamW
from diffusers import AutoencoderKL



from utils.linear_scheduler import LinearNoiseScheduler

from models.vanilla_vae import AutoencoderKL
import copy

from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
import os

from torch.amp import GradScaler, autocast   # or use torch.cuda.amp
import numpy as np
import pandas as pd  
import random
import copy
from einops import rearrange
with open('../config/config_no_latent.yaml', 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
        print(config)



model=DIT(config=config["dit_params"]).to(device)

print("model parameters",parameter_count(model))
print("non embedding parameters",parameter_count(model.layers))


diffusion_config = config['diffusion_params']

scheduler_noise = LinearNoiseScheduler(num_timesteps=diffusion_config['num_timesteps'],
                                 beta_start=diffusion_config['beta_start'],
                                 beta_end=diffusion_config['beta_end'])

im_dataset = FrameVideoDataset3(
        root_dir="../../atari_v1/screens/mspacman/",  # Your folder path
        frames_per_clip=5,
        frame_size=(160, 160),
        frame_crop=(160,175),
    )
val_dataset = FrameVideoDataset3(
        root_dir="../../atari_v1/screens/mspacman/",  # Your folder path
        frames_per_clip=5,
        frame_size=(160, 160),
        frame_crop=(160,175),
    )

train_config = config['train_params']

num_epochs = train_config['dit_epochs']


acc_steps = train_config['dit_acc_steps']

################################################################################################################################################
def middle_heavy_probs(T, concentration=2.0):
    """Return probs (size T) symmetric about T/2, peaked in the middle."""
    t = torch.arange(T, dtype=torch.float32)
    # Normalise t to [0,1], shift slightly to avoid zero probability at endpoints
    t_norm = (t + 0.5) / T
    p = (t_norm * (1 - t_norm)) ** (concentration - 1)
    return p / p.sum()

probs = middle_heavy_probs(diffusion_config['num_timesteps'], concentration=1.8)
probs = probs.to(device)

class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        # Deep‑copy the state dict, keeping original devices
        self.shadow = copy.deepcopy(model.state_dict())
        for p in self.shadow.values():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        model_state = model.state_dict()
        for name, param in model_state.items():
            if name in self.shadow:
                # Ensure shadow is on the same device as the parameter
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                self.shadow[name].mul_(self.decay).add_(
                    param.data, alpha=1 - self.decay)

#####################################################################################################################################################

check_point_dir="../checkpoints/DiT_50m_no_latent/"
result_sample_dir="../experiments/DiT_50m_nolatent/"
os.makedirs(check_point_dir, exist_ok=True)
os.makedirs(result_sample_dir, exist_ok=True)
# After model definition, before the episode loop
ema_decay = 0.999          # see scaling‑law explanation below
ema_model = EMA(model, decay=ema_decay)
criterion = torch.nn.MSELoss(reduction="sum")
peak_lr = 1e-4
min_lr  = 1e-6
optimizer = model.configure_optimizers(weight_decay=0.01,learning_rate=1e-4,betas=(0.9,0.95),device_type=device)
total_step_count=0
max_target_steps=train_config["max_steps"]
start_episode=0
total_optimizer_steps = max_target_steps//acc_steps

warmup_steps  = int(total_optimizer_steps * 0.05)   # 5%
plateau_steps = int(total_optimizer_steps * 0.70)   # 70%
cosine_steps  = total_optimizer_steps - warmup_steps - plateau_steps

# --- 3. Build the Schedulers ---
warmup = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
plateau = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
cosine = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=min_lr)

# --- 4. Chain Them Together ---
scheduler = SequentialLR(
    optimizer,
    schedulers=[warmup, plateau, cosine],
    milestones=[warmup_steps, warmup_steps + plateau_steps]
)


# Windows threading
os.environ["OMP_NUM_THREADS"] = "8"          # physical cores
os.environ["MKL_NUM_THREADS"] = "8"

# CUDA speed‑ups (always work)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
torch.backends.cuda.enable_flash_sdp(True)

from torch.amp import GradScaler, autocast  
scaler = GradScaler(device)


log_history = []



# ████████████████████████████████████████████████████████████████
# ██   SETUP VALIDATION DATASET                               ██
# ████████████████████████████████████████████████████████████████
# Adapt to your actual data structure. Here we reuse the same dataset
# class and fix one episode as validation.
  # example: last episode

   # fixed hop for deterministic validation

# ████████████████████████████████████████████████████████████████

while True:
    
    for episode in range(start_episode, im_dataset.episode_count-100):
        im_dataset.set_episode(episode)
        im_dataset.len_per_ep = im_dataset.episode.shape[1] * 5
        val_dataset.set_episode(random.randint(282, 352))
        val_dataset.hop_length = random.randint(1, 128)
        val_dataset.len_per_ep = im_dataset.episode.shape[1] // 10
        epoch_idx = 1


        losses = []
        step_count = 0
        data_loader = DataLoader(im_dataset, batch_size=train_config["dit_batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=train_config["dit_batch_size"], shuffle=True)
        
        for im in data_loader:
            im_dataset.hop_length = random.randint(1, 128)
            im, msk, hops = im
            hops = hops.to(device)

            step_count += 1
            b, c, t, h, w = im.shape
           

            # 🔹 Diffusion forward & loss also in FP16
            with autocast(device):
                noise = torch.randn_like(im)[:, :, 1:t-1, :, :]
                t_diff = torch.multinomial(probs, im.shape[0], replacement=True)
                noisy_im = im.detach().clone()
                noisy_im[:, :, 1:t-1, :, :] = scheduler_noise.add_noise(
                    im[:, :, 1:t-1, :, :], noise, t_diff)

                noise_padded = torch.cat([
                    torch.zeros_like(noise)[:, :, :1, :, :],
                    noise,
                    torch.zeros_like(noise)[:, :, :1, :, :]
                ], dim=2)

                pred = model(noisy_im, t_diff, hops)
                loss = criterion(pred, noise_padded)

            losses.append(loss.item())

            loss = loss / acc_steps
            scaler.scale(loss).backward()
            total_step_count += 1

            if total_step_count % acc_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                #scheduler.step()
                ema_model.update(model)

            log_entry={
                "type": "mid_epoch",
                "episode": episode,
                "epoch": epoch_idx,
                "train_loss": np.mean(losses),
                "val_loss": 0,
                "lr": scheduler.get_last_lr()[0],
                "global_step":total_step_count
            }
            
            log_history.append(log_entry)
            if total_step_count%300==0:
                print(log_entry["train_loss"],"total steps",total_step_count,total_optimizer_steps)
            # After each 8000 steps, sample using EMA weights
            if total_step_count % 8000 == 7990:
                # 1. Save current training state
                training_state = copy.deepcopy(model.state_dict())

                # 2. Load EMA weights for sampling
                model.load_state_dict(ema_model.shadow)
                model.eval()

                # 3. Sample
                with torch.no_grad():
                     sample(model, scheduler_noise, result_sample_dir+str(total_step_count),  im.to(torch.float32), hops,device_samp=device)

                save_dict = {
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
                df.to_csv(check_point_dir+"/training_log0"+str(total_step_count)+".csv", index=False)
                torch.save(save_dict, check_point_dir+"checkpoint_ep{episode}_epoch{epoch_idx}.pth")

                # 4. Restore training weights
                model.load_state_dict(training_state)
                model.train()

                if total_step_count > (max_target_steps) - 1:
                    break

        # █████████████████████████████████████████████████████
        # ██   VALIDATION AFTER EACH EPOCH                  ██
        # █████████████████████████████████████████████████████
        model.eval()
        val_losses = []
        
        # (Optional) Save and fix hop_length for validation
        saved_hop = val_dataset.hop_length if hasattr(val_dataset, 'hop_length') else None
        val_dataset.hop_length = 1

        with torch.no_grad():
            for val_batch in val_loader:
                im_val, msk_val, hops_val = val_batch
                hops_val = hops_val.to(device)

                b_val, c_val, t_val, h_val, w_val = im_val.shape
                

                with autocast(device):
                    noise_val = torch.randn_like(im_val)[:, :, 1:t_val-1, :, :]
                    t_diff_val = torch.randint(0, diffusion_config['num_timesteps'],
                                              (im_val.shape[0],)).to(device)
                    noisy_im_val = im_val.detach().clone()
                    noisy_im_val[:, :, 1:t_val-1, :, :] = scheduler_noise.add_noise(
                        im_val[:, :, 1:t_val-1, :, :], noise_val, t_diff_val)

                    noise_padded_val = torch.cat([
                        torch.zeros_like(noise_val)[:, :, :1, :, :],
                        noise_val,
                        torch.zeros_like(noise_val)[:, :, :1, :, :]
                    ], dim=2)

                    pred_val = model(noisy_im_val, t_diff_val, hops_val)
                    loss_val = criterion(pred_val, noise_padded_val)
                val_losses.append(loss_val.item())

        avg_val_loss = np.mean(val_losses) if val_losses else float('nan')

        # Restore hop_length if it was changed
        if saved_hop is not None:
            val_dataset.hop_length = saved_hop

        # Log epoch‑end summary (train + val loss)
        log_history.append({
            "type": "epoch_end",
            "episode": episode,
            "epoch": epoch_idx,
            "train_loss": np.mean(losses),
            "val_loss": avg_val_loss,
            "lr": scheduler.get_last_lr()[0]
        })

        model.train()   # switch back to training mode
        # █████████████████████████████████████████████████████

        print(f'Finished epoch:{epoch_idx + 1} | Train Loss : {np.mean(losses):.4f} | Val Loss : {avg_val_loss:.4f}',"total steps",total_step_count,total_optimizer_steps)
            
        if total_step_count > (max_target_steps) - 1:
            break
    if total_step_count > (max_target_steps) - 1:
        break
training_state = copy.deepcopy(model.state_dict())

# 2. Load EMA weights for sampling
model.load_state_dict(ema_model.shadow)
model.eval()

# 3. Sample
with torch.no_grad():
     sample(model, scheduler_noise, result_sample_dir+str(total_step_count), vae, im.to(torch.float32), hops,device_samp=device)

save_dict = {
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
df.to_csv(check_point_dir+"/training_log0"+str(total_step_count)+".csv", index=False)
torch.save(save_dict, check_point_dir+"checkpoint_ep{episode}_epoch{epoch_idx}.pth")

print('Done Training ...')