import sys, os, time
import yaml, argparse, random, copy, numpy as np, pandas as pd
# --------------------- config ---------------------
with open('../config/config_no_latent.yaml', 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)
        raise
    print(config)
train_config = config['train_params']
os.environ["CUDA_VISIBLE_DEVICES"] = str(train_config["gpu"])
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, utils
from einops import *
import yaml, argparse, random, copy, numpy as np, pandas as pd
from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.amp import GradScaler, autocast

# --------------------- local imports (adjust paths as needed) ---------------------
target_dir = "../"
sys.path.append(target_dir)
from utils.common import plt_sequence, parameter_count, sample_diffusion_no_latent as sample
from data.loader import FrameVideoDataset3
from models.transformer import DIT
from utils.linear_scheduler import LinearNoiseScheduler
from models.vanilla_vae import AutoencoderKL

# --------------------- config ---------------------
with open('../config/config_no_latent.yaml', 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)
        raise
    print(config)

device = "cuda:0"
model = DIT(config=config["dit_params"]).to(device)
print("model parameters", parameter_count(model))
print("non embedding parameters", parameter_count(model.layers))

diffusion_config = config['diffusion_params']
scheduler_noise = LinearNoiseScheduler(
    num_timesteps=diffusion_config['num_timesteps'],
    beta_start=diffusion_config['beta_start'],
    beta_end=diffusion_config['beta_end']
)

# --------------------- datasets ---------------------
im_dataset = FrameVideoDataset3(
    root_dir="../../atari_v1/screens/mspacman/",
    frames_per_clip=5,
    frame_size=(160, 160),
    frame_crop=(160, 175),
)
val_dataset = FrameVideoDataset3(
    root_dir="../../atari_v1/screens/mspacman/",
    frames_per_clip=5,
    frame_size=(160, 160),
    frame_crop=(160, 175),
)



acc_steps = train_config['dit_acc_steps']

# --------------------- diffusion noise probabilities ---------------------
def middle_heavy_probs(T, concentration=2.0):
    t = torch.arange(T, dtype=torch.float32)
    t_norm = (t + 0.5) / T
    p = (t_norm * (1 - t_norm)) ** (concentration - 1)
    return p / p.sum()

probs = middle_heavy_probs(diffusion_config['num_timesteps'], concentration=1.8).to(device)

# --------------------- EMA ---------------------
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

# --------------------- optimizer & scheduler ---------------------
criterion = torch.nn.MSELoss(reduction="sum")
peak_lr = 1e-5
min_lr  = 1e-7
optimizer = model.configure_optimizers(
    weight_decay=0.01, learning_rate=1e-5, betas=(0.9, 0.95), device_type=device
)

max_target_steps = train_config["max_steps"]
total_optimizer_steps = max_target_steps // acc_steps
warmup_steps  = int(total_optimizer_steps * 0.05)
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

# --------------------- performance & logging ---------------------
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
torch.backends.cuda.enable_flash_sdp(True)
scaler = GradScaler(device)

log_history = []
null_log = []          # NULL‑PROOF: dedicated list for null events

# Enable anomaly detection for debugging (can be removed after fixing issues)
torch.autograd.set_detect_anomaly(True)

# --------------------- helper: null checking & logging ---------------------
def log_null(description, location, step=None):
    """Record a null/NaN/empty event with timestamp and location."""
    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "location": location,
        "description": description,
        "global_step": step if step is not None else total_step_count,
    }
    null_log.append(entry)
    print(f"[NULL-EVENT] {entry}")

def check_tensor_valid(tensor, name, location, step=None):
    """Return True if tensor is not None, not empty, and contains no NaN/Inf."""
    if tensor is None:
        log_null(f"{name} is None", location, step)
        return False
    if not isinstance(tensor, torch.Tensor):
        log_null(f"{name} is not a tensor: {type(tensor)}", location, step)
        return False
    if tensor.numel() == 0:
        log_null(f"{name} is empty", location, step)
        return False
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        log_null(f"{name} contains NaN/Inf", location, step)
        return False
    return True

# --------------------- directories ---------------------
check_point_dir = train_config['checkpoint_dir']#"../checkpoints/DiT_50m_no_latent2/"
result_sample_dir = train_config['result_dir']#"../experiments/DiT_50m_nolatent2/"
os.makedirs(check_point_dir, exist_ok=True)
os.makedirs(result_sample_dir, exist_ok=True)

# --------------------- training loop ---------------------
total_step_count = 0
start_episode = 0

while True:
    for episode in range(start_episode, im_dataset.episode_count - 100):
        # NULL‑PROOF: verify episode count
        if im_dataset.episode_count <= 0:
            log_null("im_dataset.episode_count is non‑positive", "episode loop setup")
            break

        im_dataset.set_episode(episode)
        im_dataset.len_per_ep = im_dataset.episode.shape[1] * 5
        
        # Validation episode selection
        val_ep = random.randint(282, 352)
        if val_ep >= val_dataset.episode_count:
            log_null(f"val_ep {val_ep} out of range (max {val_dataset.episode_count-1})", "val episode selection")
            val_ep = val_dataset.episode_count - 1
        val_dataset.set_episode(val_ep)
        val_dataset.hop_length = random.randint(1, 128)
        if val_dataset.total_frames<=:
            continue
        # NULL‑PROOF: avoid division by zero
        ep_len = im_dataset.episode.shape[1] if im_dataset.episode is not None else 1
        val_dataset.len_per_ep = max(1, ep_len // 10)

        epoch_idx = 1
        losses = []
        step_count = 0
        data_loader = DataLoader(im_dataset, batch_size=train_config["dit_batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=train_config["dit_batch_size"], shuffle=True)

        for im_batch in data_loader:
            # NULL‑PROOF: check batch
            if im_batch is None:
                log_null("data_loader returned None batch", "batch loading")
                continue

            try:
                im, msk, hops = im_batch
            except Exception as e:
                log_null(f"unpacking batch failed: {e}", "batch unpacking")
                continue

            # Set random hop for next iteration
            im_dataset.hop_length = random.randint(1, 128)

            # NULL‑PROOF: check each component
            if not check_tensor_valid(im, "im", "after batch unpack"):
                continue
            if not check_tensor_valid(hops, "hops", "after batch unpack"):
                continue  # msk is not used anyway

            hops = hops.to(device)

            # Validate dimensions
            if im.dim() != 5:
                log_null(f"im has {im.dim()} dims, expected 5 (B,C,T,H,W)", "batch shape check")
                continue
            b, c, t, h, w = im.shape
            if t < 3:
                log_null(f"time dimension t={t} < 3, cannot slice frames [1:t-1]", "batch shape check")
                continue

            step_count += 1

            # Forward
            with autocast(device):
                noise = torch.randn_like(im)[:, :, 1:t-1, :, :]
                t_diff = torch.multinomial(probs, im.shape[0], replacement=True)
                noisy_im = im.detach().clone()
                noisy_im[:, :, 1:t-1, :, :] = scheduler_noise.add_noise(
                    im[:, :, 1:t-1, :, :], noise, t_diff
                )

                

                pred = model(noisy_im, t_diff, hops)

                # NULL‑PROOF: validate pred
                if not check_tensor_valid(pred, "pred", "model forward", total_step_count):
                    continue

                loss = criterion(pred[:,:,1:4,:,:, noise_padded[:,:,1:4,:,:])

            # NULL‑PROOF: validate loss
            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                log_null(f"loss is None/NaN/Inf: {loss}", "loss computation", total_step_count)
                continue  # skip this batch entirely

            losses.append(loss.item())
            loss = loss / acc_steps
            scaler.scale(loss).backward()
            total_step_count += 1
            if total_step_count == 1:
                # Start timer at the very first valid step
                throughput_start_time = time.time()
                throughput_start_step = 1
                print("Throughput estimator started. Will measure over the first 100 steps.")
            
            if total_step_count == throughput_start_step + 99:   # 100 steps completed
                elapsed = time.time() - throughput_start_time
                steps_done = 100
                batch_size = im.shape[0]
                # Throughput in samples per second
                samples_per_sec = (steps_done * batch_size) / elapsed
                # Throughput in frames per second (each sample is a clip of length t)
                frames_per_sec = samples_per_sec * 5   # t is the number of frames per clip
                print(f"\n===== THROUGHPUT ESTIMATE (first {steps_done} steps) =====")
                print(f"Elapsed time: {elapsed:.2f}s")
                print(f"Batch size: {batch_size}, Steps: {steps_done}")
                print(f"Samples/sec : {samples_per_sec:.2f}")
                print(f"Frames/sec  : {frames_per_sec:.2f}")
                print(f"Estimated time for {max_target_steps} steps: "
                      f"{(elapsed / steps_done) * max_target_steps / 3600:.2f} hours")
                print("============================================================\n")
                # Stop the estimator from printing again
                #throughput_start_step = None

            if total_step_count % acc_steps == 0:
                # Unscale, clip, step
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()  # uncomment if intended
                ema_model.update(model)

            # Log mid‑epoch
            log_entry = {
                "type": "mid_epoch",
                "episode": episode,
                "epoch": epoch_idx,
                "train_loss": np.mean(losses) if losses else float('nan'),
                "val_loss": 0,
                "lr": scheduler.get_last_lr()[0] if scheduler.get_last_lr() else -1,
                "global_step": total_step_count
            }
            log_history.append(log_entry)
            if total_step_count % 300 == 0:
                print(log_entry["train_loss"], "total steps", total_step_count, total_optimizer_steps)

            # Periodic sampling with EMA
            if total_step_count % 8000 == 7990:
                try:
                    training_state = copy.deepcopy(model.state_dict())
                    model.load_state_dict(ema_model.shadow)
                    model.eval()
                    with torch.no_grad():
                        sample(model, scheduler_noise,
                               result_sample_dir + str(total_step_count),
                               im.to(torch.float32), hops, device_samp=device)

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
                    df.to_csv(check_point_dir + "/training_log0" + str(total_step_count) + ".csv", index=False)
                    torch.save(save_dict, check_point_dir + "checkpoint_ep"+str(episode)+".pth")

                    model.load_state_dict(training_state)
                    model.train()
                except Exception as e:
                    log_null(f"sampling/checkpointing failed: {e}", "periodic sampling", total_step_count)
                    model.train()  # ensure back to train mode

            if total_step_count > max_target_steps - 1:
                break

        # ---------- Validation ----------
        model.eval()
        val_losses = []
        saved_hop = val_dataset.hop_length if hasattr(val_dataset, 'hop_length') else None
        val_dataset.hop_length = 1

        with torch.no_grad():
            for val_batch in val_loader:
                if val_batch is None:
                    continue
                try:
                    im_val, msk_val, hops_val = val_batch
                except:
                    continue
                if not check_tensor_valid(im_val, "im_val", "validation batch"):
                    continue
                if not check_tensor_valid(hops_val, "hops_val", "validation batch"):
                    continue
                hops_val = hops_val.to(device)
                b_val, c_val, t_val, h_val, w_val = im_val.shape
                if t_val < 3:
                    continue

                with autocast(device):
                    noise_val = torch.randn_like(im_val)[:, :, 1:t_val-1, :, :]
                    t_diff_val = torch.randint(0, diffusion_config['num_timesteps'],
                                              (im_val.shape[0],)).to(device)
                    noisy_im_val = im_val.detach().clone()
                    noisy_im_val[:, :, 1:t_val-1, :, :] = scheduler_noise.add_noise(
                        im_val[:, :, 1:t_val-1, :, :], noise_val, t_diff_val)

                    

                    pred_val = model(noisy_im_val, t_diff_val, hops_val)
                    if check_tensor_valid(pred_val, "pred_val", "validation forward"):
                        loss_val = criterion(pred_val[:,:,1:4,:,:], noise_padded_val[:,:,1:4,:,:)
                        if not (torch.isnan(loss_val) or torch.isinf(loss_val)):
                            val_losses.append(loss_val.item())

        if saved_hop is not None:
            val_dataset.hop_length = saved_hop

        avg_val_loss = np.mean(val_losses) if val_losses else float('nan')
        log_history.append({
            "type": "epoch_end",
            "episode": episode,
            "epoch": epoch_idx,
            "train_loss": np.mean(losses) if losses else float('nan'),
            "val_loss": avg_val_loss,
            "lr": scheduler.get_last_lr()[0] if scheduler.get_last_lr() else -1
        })

        model.train()
        print(f'Finished epoch:{epoch_idx + 1} | Train Loss : {np.mean(losses):.4f} | Val Loss : {avg_val_loss:.4f}',
              "total steps", total_step_count, total_optimizer_steps)

        if total_step_count > max_target_steps - 1:
            break

    if total_step_count > max_target_steps - 1:
        break

# ---------- final sample & save ----------
try:
    training_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(ema_model.shadow)
    model.eval()
    with torch.no_grad():
        # Note: original code used `vae` variable which is not defined; assuming `None` was intended
        sample(model, scheduler_noise, result_sample_dir + str(total_step_count),
               None, im.to(torch.float32), hops, device_samp=device)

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
    df.to_csv(check_point_dir + "/training_log0" + str(total_step_count) + ".csv", index=False)
    torch.save(save_dict, check_point_dir + "checkpoint_ep{episode}_epoch{epoch_idx}.pth")
except Exception as e:
    log_null(f"final sampling/saving failed: {e}", "final block", total_step_count)

# NULL‑PROOF: save null log to file
null_df = pd.DataFrame(null_log)
null_df.to_csv(check_point_dir + "/null_events.csv", index=False)
print("Null events saved to null_events.csv")
print('Done Training ...')