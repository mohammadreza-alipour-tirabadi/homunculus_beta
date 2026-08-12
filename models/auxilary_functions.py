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

def generate_masks(patterns):
    """
    Args:
        patterns: torch.Tensor of shape (B, N) with binary values (0/1)
                  (or shape (N,) for a single pattern)
    Returns:
        masks: torch.Tensor of shape (B, N, N) (or (N, N) for single)
    """
    if patterns.dim() == 1:
        patterns = patterns.unsqueeze(0)  # make it a batch of 1
    
    B, N = patterns.shape
    # Expand pattern to (B, N, N): copy pattern N times along rows
    pattern_expanded = patterns.unsqueeze(1).expand(B, N, N)
    
    # Identity matrix of size N
    eye = torch.eye(N, device=patterns.device, dtype=torch.bool)
    # Unsqueeze to broadcast batch dimension
    eye = eye.unsqueeze(0)  # shape (1, N, N)
    
    # Logical OR (1 | 0 = 1, 0 | 1 = 1, 1 | 1 = 1)
    masks = (pattern_expanded.bool() | eye).int()
    
    # If input was 1D, return 2D mask
    if masks.shape[0] == 1 and patterns.shape[0] == 1:
        masks = masks.squeeze(0)
    
    return masks

def rectified_flow_loss(model: nn.Module, x1: torch.Tensor, hops,r,loss_weighting="sd3",device="cuda") -> torch.Tensor:
    """
    x1: clean data batch, shape (B, ...)
    hops: hopsitioning passed straight through to the model (text embeds,
          class labels, or None)
    """
    
    b = x1.shape[0]
    mask_shape=torch.randint(0,2,(b,4)).to(device)
    
   
   
    
    mask=generate_masks(mask_shape).repeat_interleave(100,dim=-1).to(device).repeat_interleave(100,dim=-2)
    #plt_sequence_L(mask[0].view(1,1,1,400,400))
    mask=torch.cat([torch.ones_like(mask)[:,:,:1].to(device),mask],dim=-1).to(device)
    mask=torch.cat([torch.zeros_like(mask)[:,:1,:].to(device),mask],dim=-2).to(device)# random binary mask
    #print(mask[0])
    
    #chosen_to_noise=torch.cat([torch.zeros(b,1).to(device),chosen_to_noise],dim=-1).to(device)
    
    device = x1.device

    x0 = torch.randn_like(x1).to(device)  # noise endpoint
    t = sample_timesteps(b, device)# mode=args.t_sampling, mean=0, std=1)
    #t = resolution_shift(t, args.timestep_shift)

    # broadcast t over the non-batch dims
    t_ = t.view(b, *([1] * (x1.dim() - 1)))

    x_t = (1.0 - t_) * x0 + t_ * x1
    target_v = x1 - x0  # constant velocity along the straight-line path
    
   
    
    #print(mask_shape)
    mask_exp = (~(mask_shape.bool()))[:, None, :, None, None].bool()
    #print("m exp",mask_exp.shape,mask_exp[0])
    #plt_sequence_L(mask_exp[:1])
    x_t = torch.where(mask_exp, x_t, x1)
    #return x_t
    
    
    #print("xt",x_t.shape,"t",t.shape,"hops",hops.shape,"mask",mask.shape,"r",r.shape)
    r=r.to(torch.float)
    #print(mask.unsqueeze(1).shape)
    v_pred = model(x_t, t,hops, r, mask=mask.unsqueeze(1).bool())[0]

    #loss = (v_pred - target_v).pow(2)
    #loss = loss.mean(dim=list(range(1, loss.dim())))  # per-sample loss
    loss=0
    
    # broadcast mask to full tensor shape
    #mask_full = (~mask_exp).expand_as(x_t)  # (b, c, t, h, w)
    
    # squared error only where mask is True
    diff = (target_v - v_pred) ** 2
    masked_diff = diff * mask_exp  # zero out unmasked positions
    
    # average over only the valid (masked) elements
    loss = masked_diff.sum() / mask.sum().clamp(min=1)
    if loss_weighting == "none":
        weight = 1.0
    elif loss_weighting == "sd3":
        # SD3-style weighting that up-weights mid-range t slightly;
        # optional refinement, uniform weighting is a perfectly valid default.
        weight = (t * (1.0 - t)).clamp_min(1e-3).reciprocal().sqrt()
        weight = weight / weight.mean()
    else:
        raise ValueError(f"unknown loss weighting: {loss_weighting}")

    return (loss * weight).sum()#,x_t,mask