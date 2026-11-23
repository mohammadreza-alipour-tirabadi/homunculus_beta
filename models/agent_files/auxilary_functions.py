from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.func import jvp
from torch.nn.attention import sdpa_kernel, SDPBackend


@dataclass
class RFLossArgs:
    # timestep sampling: t = sigmoid(N(t_mean, t_std))
    t_mean: float = 0.0
    t_std: float = 1.0

    # frame-mask scenarios: joint (all frames noised), prefix (AR), interp (INTR)
    p_joint: float = 0.15
    p_prefix: float = 0.4
    p_interp: float = 0.4
    cond_noise_max: float = 0.05        # max noise added to clean context frames
    anchor_aug_frac: float = 0.3        # fraction of INTR samples whose T-1 anchor is augmented

    # MeanFlow-style interval / weighting
    mf_equal_frac: float = 0.5          # fraction of samples with t2 = t1 (target = v)
    mf_adaptive_p: float = 1.0          # adaptive weight 1 / (loss + c)^p, 0 = off
    mf_adaptive_c: float = 1e-3

    # alpha schedule: sigmoid 1 -> 0 over [k_start, k_end] (absolute optimizer steps)
    alpha_k_start: int = 550_000
    alpha_k_end: int = 650_000
    alpha_gamma: float = 25.0
    alpha_eta: float = 5e-3
    alpha_const: float | None = None    # freeze alpha (ablations)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def sample_t(n, device, args):
    """Logit-normal timesteps in (0, 1)."""
    z = torch.randn(n, device=device) * args.t_std + args.t_mean
    return torch.sigmoid(z).clamp(1e-5, 1 - 1e-5)


def alpha_schedule(step, args):
    """alpha-Flow ratio: ~1 (trajectory FM) -> ~0 (MeanFlow / JVP), clamped by eta."""
    if args.alpha_const is not None:
        return float(args.alpha_const)
    span = max(args.alpha_k_end - args.alpha_k_start, 1)
    p = min(max((step - args.alpha_k_start) / span, 0.0), 1.0)
    a = 1.0 / (1.0 + math.exp(args.alpha_gamma * (p - 0.5)))
    return 1.0 if a > 1 - args.alpha_eta else 0.0 if a < args.alpha_eta else a


def sample_frame_masks(B, T, device, args):
    """
    Pick, per sequence, which frames are noised (active) and which are visible (attn).

      joint : every frame active, all attended
      AR    : frame a active; frames < a clean context; frames > a hidden
      INTR  : frames 0 and T-1 clean anchors; middle frame a active;
              frames 1..a-1 clean (already filled); frames > a hidden

    Returns active (B, T) bool, attn (B, T) bool  (attn includes active frames).
    """
    probs = torch.tensor([args.p_joint, args.p_prefix, args.p_interp], device=device)
    mode = torch.multinomial(probs, B, replacement=True)             # 0 joint, 1 AR, 2 INTR
    joint, intr = mode == 0, mode == 2

    idx = torch.arange(T, device=device)[None]                       # (1, T)
    a = torch.where(intr,
                    torch.randint(1, T - 1, (B,), device=device),    # INTR: middle frame
                    torch.randint(0, T, (B,), device=device))[:, None]   # AR: any frame

    active = joint[:, None] | (idx == a)
    attn = joint[:, None] | (idx <= a) | (intr[:, None] & (idx == T - 1))
    return active, attn


def build_attn_mask(frame_mask, tpf=64, n_lead=0):
    """
    (B, T) bool frame visibility -> (B, 1, L, L) bool token mask, L = n_lead + T * tpf.
    Every frame token sees the leading tokens plus all visible frames;
    the leading tokens themselves attend to nothing.
    """
    B = frame_mask.size(0)
    keys = torch.cat([frame_mask.new_ones(B, n_lead), frame_mask.repeat_interleave(tpf, 1)], 1)   # (B, L)
    is_frame_query = torch.arange(keys.size(1), device=keys.device) >= n_lead                      # (L,)
    return keys[:, None, None, :] & is_frame_query[None, None, :, None]


# ----------------------------------------------------------------------------
# anchor augmentation (INTR): make the clean T-1 anchor look like a generated frame
# Works on std-1 latents, no clamping. Mimics few-step artifacts:
# blur (lost high frequencies) + residual noise + small tone drift.
# ----------------------------------------------------------------------------
AUG = dict(
    blur_p=0.5,  blur_sigma=(0.3, 1.0),                    # Gaussian blur, latent pixels (7-tap kernel)
    noise_p=0.5, noise_lvl=(0.02, 0.15),                   # flow-style noise: y = (1 - nu) y + nu eps
    tone_p=0.3,  tone_scale=(0.9, 1.1), tone_shift=0.1,    # contrast about 0 + per-channel offset
)


@torch.no_grad()
def augment_anchor(x, cfg=AUG):
    """x: (n, C, 1, H, W) one-frame latent clips -> same shape."""
    n, C, _, H, W = x.shape
    y, dev = x[:, :, 0].float(), x.device
    U = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, device=dev)
    on = lambda p: torch.rand(n, device=dev) < p

    # 1) blur: separable Gaussian, per-sample sigma (unselected -> sigma 1e-3 = identity)
    sigma = torch.where(on(cfg["blur_p"]), U(*cfg["blur_sigma"], n), torch.full((n,), 1e-3, device=dev))
    d = torch.arange(-3, 4, device=dev).float()
    k = torch.exp(-d[None] ** 2 / (2 * sigma[:, None] ** 2))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(C, 0)                    # (n*C, 7)
    z = y.reshape(1, n * C, H, W)
    z = F.conv2d(F.pad(z, (3, 3, 0, 0), mode="reflect"), k.view(n * C, 1, 1, 7), groups=n * C)
    z = F.conv2d(F.pad(z, (0, 0, 3, 3), mode="reflect"), k.view(n * C, 1, 7, 1), groups=n * C)
    y = z.view(n, C, H, W)

    # 2) residual noise, flow-style (keeps overall scale)
    nu = torch.where(on(cfg["noise_p"]), U(*cfg["noise_lvl"], n), torch.zeros(n, device=dev)).view(n, 1, 1, 1)
    y = (1 - nu) * y + nu * torch.randn_like(y)

    # 3) tone drift: per-sample contrast about 0 + per-channel offset
    t = on(cfg["tone_p"]).view(n, 1, 1, 1).float()
    scale = 1 + t * (U(*cfg["tone_scale"], n, 1, 1, 1) - 1)
    shift = t * U(-cfg["tone_shift"], cfg["tone_shift"], n, C, 1, 1)
    return (y * scale + shift).unsqueeze(2).to(x.dtype)


# ----------------------------------------------------------------------------
# objective
# ----------------------------------------------------------------------------
def alphaflow_loss(model, x1, cond, r, op_mode,args: RFLossArgs | None = None, amp_dtype=torch.bfloat16):
    """
    alpha-Flow loss for hop-conditioned, coarse-to-fine (AR + INTR) frame generation.

    x1   : (B, C, T, H, W) clean latent frame sequences
    cond : hop length of each sequence (model conditioning)
    r    : model's own extra conditioning
    model(x, t1, t2, cond, r, mask)[0] -> u, the average velocity over [t1, t2]

    Returns (loss, active): scalar loss to backward, and the (B, T) bool indicator of
    the frames that were noised / denoised (True = supervised frame).

    Time: 0 = noise, 1 = clean, t1 <= t2.
        x_t = (1 - t1) x0 + t1 x1,    v = x1 - x0
        target = alpha * v + (1 - alpha) * sg[u(x_s, s, t2)],   s = t1 + alpha (t2 - t1)
        alpha = 1 -> target v;   alpha = 0 -> v + (t2 - t1) du/dt1  (JVP, fp32)
    Only the active (noised) frames are supervised; context frames are lightly
    noised copies of the clean data (the INTR end anchor is sometimes augmented to mimic generation artifacts) and hidden frames are zeroed and masked out.
    """
    args = args or RFLossArgs()
    x1 = x1.float()
    B, _, T, _, _ = x1.shape
    dev = x1.device
    bc = lambda t: t.view(B, 1, 1, 1, 1)
    amp = dict(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None)

    # --- 1. time interval t1 <= t2 (some samples collapse to t2 = t1) ---
    ta, tb = sample_t(B, dev, args), sample_t(B, dev, args)
    t1, t2 = torch.minimum(ta, tb), torch.maximum(ta, tb)
    t2 = torch.where(torch.rand(B, device=dev) < args.mf_equal_frac, t1, t2)

    # --- 2. which frames are noised / context / hidden ---
    active, attn = sample_frame_masks(B, T, dev, args)
    act = active.view(B, 1, T, 1, 1)
    ctx = (attn & ~active).view(B, 1, T, 1, 1)
    mask = build_attn_mask(attn)

    # --- 3. model input ---
    x0 = torch.randn_like(x1)
    v = x1 - x0
    x_noised = (1 - bc(t1)) * x0 + bc(t1) * x1
    ctx_src = x1
    sel = ctx[:, 0, -1, 0, 0] & (torch.rand(B, device=dev) < args.anchor_aug_frac)   # T-1 is clean only in INTR
    if sel.any():                                                   # augment the anchor's context copy, not the target
        ctx_src = x1.clone()
        ctx_src[sel, :, -1:] = augment_anchor(x1[sel, :, -1:])
    x_ctx = ctx_src + torch.rand(B, 1, 1, 1, 1, device=dev) * args.cond_noise_max * torch.randn_like(x1)
    x_t = torch.where(act, x_noised, torch.where(ctx, x_ctx, torch.zeros_like(x1)))
    dxdt = v * act                                                  # only active frames move with t1

    # --- 4. stop-gradient target ---
    alpha = alpha_schedule(int(getattr(model, "module", model).opt_step_count), args)
    if alpha >= 1.0:                                                # trajectory flow matching
        target = v
    elif alpha > 0.0:                                               # one extra forward at x_s
        s = t1 + alpha * (t2 - t1)
        with torch.no_grad(), torch.autocast(**amp):
            u_s = model(x_t + bc(s - t1) * dxdt, s, t2, cond, r,op_mode, mask)
        target = alpha * v + (1 - alpha) * u_s.float()
    else:                                                           # MeanFlow limit: JVP in fp32
        u_fn = lambda x, t: model(x, t, t2, cond, r,op_mode, mask)
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            _, du = jvp(u_fn, (x_t, t1), (dxdt, torch.ones_like(t1)))
        target = v + bc(t2 - t1) * du.float()

    # --- 5. prediction and loss on active frames ---
    with torch.autocast(**amp):
        u_pred = model(x_t, t1, t2, cond, r,op_mode ,mask)
    scale = alpha if alpha > 0 else 1.0                             # MF branch is already on the MF scale
    err = (u_pred.float() - target.detach()).pow(2).mean(dim=(1, 3, 4)) / scale     # (B, T)

    m = active.float()
    w = torch.ones_like(t1)
    if args.mf_adaptive_p > 0:                                      # adaptive weight 1 / (loss + c)^p
        per_sample = (err * m).sum(1) / m.sum(1).clamp_min(1)
        w = (per_sample.detach() / scale + args.mf_adaptive_c).pow(-args.mf_adaptive_p)

    loss = (err * w[:, None] * m).sum() / m.sum().clamp_min(1)
    return loss