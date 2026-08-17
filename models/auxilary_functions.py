import sys 
import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    # batch is a list of tuples: [(v1, v2, v3, ids), (v1, v2, v3, ids), ...]
    # Separate the four elements
    v1_list, v2_list, v3_list, input_ids_list = zip(*batch)

    # --- Handle the first three values ---
    # If they are tensors of the same shape, just stack them.
    # Here we assume v1, v2, v3 are either scalars or fixed-size tensors.
    v1 = torch.stack(v1_list) if isinstance(v1_list[0], torch.Tensor) else torch.tensor(v1_list)
    v2 = torch.stack(v2_list) if isinstance(v2_list[0], torch.Tensor) else torch.tensor(v2_list)
    v3 = torch.stack(v3_list) if isinstance(v3_list[0], torch.Tensor) else torch.tensor(v3_list)

    # --- Dynamic padding for input_ids ---
    # Convert to list of tensors if not already
    input_ids = list(input_ids_list)
    # Pad to the maximum length in this batch
    input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=7)
    # Create attention mask: 1 for real tokens, 0 for padding
    attention_mask = (input_ids_padded != 7).long()

    # --- Create labels for causal LM ---
    # Labels = input_ids (the loss will be computed with the standard shift)
   

    # Return a dict (or tuple) with everything needed for the model
    return v1,v2,v3,input_ids_padded,attention_mask

from utils.common import plt_sequence_L
# --------------------------------------------------------------------------
from tqdm.notebook import tqdm
from torch.amp import GradScaler, autocast
def sample_timesteps(batch_size: int, device, mode: str = "logit_normal",
                      mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """
    Sample t in (0, 1) for each element of the batch.

    mode="logit_normal": t = sigmoid(z), z ~ N(mean, std)  (SD3 default,
        mean=0, std=1). Concentrates samples around t=0.5 and away from
        the (less informative) extremes near pure noise / pure data.
    mode="uniform": t ~ U(0, 1). Simple baseline, works but is less
        sample-efficient than logit-normal in practice.
    """
    if mode == "uniform":
        t = torch.rand(batch_size, device=device)
    elif mode == "logit_normal":
        z = torch.randn(batch_size, device=device) * std + mean
        t = torch.sigmoid(z)
    else:
        raise ValueError(f"unknown timestep sampling mode: {mode}")
    # keep t away from exact 0 / 1 for numerical safety
    return t.clamp(1e-5, 1.0 - 1e-5)
import math
def piecewise_plateau(x, slope=-0.14, plateau_start=75, plateau_value=-10):
    """
    slope = rate of increase
    plateau_start = x value where plateau begins
    plateau_value = value at plateau
    """
    if x < plateau_start:
        return slope * x
    else:
        return plateau_value
from torch.utils.data import TensorDataset, DataLoader


# Example

import torch



def sample_frame_mask(b, num_frames, device, args):
    """
    Returns:
        active_mask: (B, T) bool — the single frame being denoised at level t
                     (all frames simultaneously, in the 'joint' scenario)
        attn_mask:   (B, T) bool — True = clean or active (real content, attend to it)
                                    False = future (zeroed content, exclude from attention)
    """
    scenario = torch.multinomial(
        torch.tensor([args.p_joint, args.p_prefix, args.p_interp], device=device),
        num_samples=b, replacement=True,
    )  # 0=joint, 1=prefix(AR), 2=causal interp

    attn_mask   = torch.zeros(b, num_frames, dtype=torch.bool, device=device)
    active_mask = torch.zeros(b, num_frames, dtype=torch.bool, device=device)
    frame_idx = torch.arange(num_frames, device=device).unsqueeze(0)  # (1, T)

    # --- joint: every frame is active, all attend to each other ---
    is_joint = scenario == 0
    attn_mask[is_joint]   = True
    active_mask[is_joint] = True

    # --- prefix / autoregressive: frames < k clean, frame k active,
    #     frames > k future (excluded from attention) ---
    is_prefix = scenario == 1
    if is_prefix.any():
        k = torch.randint(0, num_frames, (b,), device=device)  # k=0 -> no context yet
        clean  = frame_idx < k.unsqueeze(1)
        active = frame_idx == k.unsqueeze(1)
        attn_mask[is_prefix]   = (clean | active)[is_prefix]
        active_mask[is_prefix] = active[is_prefix]

    # --- causal interpolation: frame 0 and T-1 always clean anchors;
    #     middle frames fill left-to-right; k middle frames already clean,
    #     next middle frame is active, rest stay future ---
    is_interp = scenario == 2
    if is_interp.any():
        num_middle = num_frames - 2
        k = torch.randint(0, num_middle, (b,), device=device)
        anchor       = (frame_idx == 0) | (frame_idx == num_frames - 1)
        middle_clean = (frame_idx >= 1) & (frame_idx < 1 + k.unsqueeze(1))
        middle_active = (frame_idx >= 1) & (frame_idx == 1 + k.unsqueeze(1))
        attn_mask[is_interp]   = (anchor | middle_clean | middle_active)[is_interp]
        active_mask[is_interp] = middle_active[is_interp]

    return active_mask, attn_mask

from dataclasses import dataclass

@dataclass
class RFLossArgs:
    # --- timestep sampling (existing, used per-frame now) ---
    t_sampling: str = "logit_normal"   # or "uniform" — see note below
    t_mean: float = 0.0                # only used by logit_normal
    t_std: float = 1.0                 # only used by logit_normal

    # --- loss weighting ---
    loss_weighting: str = "none"       # "none" or "sd3" — see caveat below

    # --- frame-conditioning scenario mix (must sum to 1.0) ---
    p_joint: float = 0.3               # generate all 4 frames, no context
    p_prefix: float = 0.5              # autoregressive: first k given, rest generated
    p_interp: float = 0.2              # interpolation: first+last given, middle generated

    # --- conditioning-frame noise augmentation ---
    cond_noise_max: float = 0.05       # 0.0 = perfectly clean context frames
def rectified_flow_loss(model: nn.Module, x1: torch.Tensor, cond, r,args= RFLossArgs) -> torch.Tensor:
    """
    x1: (B, T, C, H, W) clean video clip, T == num_frames
    model: accepts (x_t, t, cond, attn_mask) where
        x_t       -> (B, T, C, H, W): clean frames as-is, active frame noised
                     at level t, future frames zeroed out
        t         -> (B,) single scalar noise level per video
        attn_mask -> (B, T) bool, True = valid token (clean or active) for
                     the DiT's attention to use, False = masked out (future)
    """
    b,c, t_frames,h,w = x1.shape
    device = x1.device

    x0 = torch.randn_like(x1)
    t = sample_timesteps(b, device, mode=args.t_sampling, mean=args.t_mean, std=args.t_std)  # (B,)
    t_ = t.view(b, *([1] * (x1.dim() - 1)))

    active_mask, attn_mask = sample_frame_mask(b, t_frames, device, args)
    clean_mask = attn_mask & (~active_mask)  # attended but not the noise target

    clean_b  = clean_mask.view(b, 1,t_frames, 1,1)
    active_b = active_mask.view(b, 1,t_frames ,1,1)

    x_noised = (1.0 - t_) * x0 + t_ * x1
    x_t = torch.where(clean_b, x1,
                       torch.where(active_b, x_noised, torch.zeros_like(x1)))

    target_v = x1 - x0
    
    #print(attn_mask)
    #print(active_mask)
    attn_mask=attn_mask.unsqueeze(1).unsqueeze(1).repeat_interleave(100,dim=-1)
    attn_mask=torch.cat([torch.ones_like(attn_mask)[:,:,:,:1],attn_mask],dim=-1).repeat_interleave(attn_mask.size(-1),dim=-2)
    attn_mask=torch.cat([torch.zeros_like(attn_mask)[:,:,:1,:],attn_mask],dim=-2)
    #print("msk shape",attn_mask.shape)
    v_pred = model(x_t, t, cond, r,attn_mask)[0]##########################important only if cls

    loss = (v_pred - target_v).pow(2)
    loss = loss.mean(dim=list(range(2, loss.dim())))  # -> (B, T)

    if args.loss_weighting == "none":
        weight = torch.ones_like(t)
    elif args.loss_weighting == "sd3":
        weight = (t * (1.0 - t)).clamp_min(1e-3).reciprocal().sqrt()
        weight = weight / weight.mean()
    else:
        raise ValueError(f"unknown loss weighting: {args.loss_weighting}")
    weight = weight.view(b, 1)

    target_mask = active_mask.float().reshape(b,1,t_frames,1,1)  # loss only on the frame being denoised
    per_frame_loss = loss * weight * target_mask

    denom = target_mask.sum().clamp_min(1.0)
    return per_frame_loss.sum() / denom