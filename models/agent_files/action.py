import torch.nn as nn
import torch.nn.functional as F
import math
import torch
import torch.nn as nn


def sinusoidal_1d(length, dim, device):
    """Standard Transformer sinusoidal encoding for one axis. dim must be even."""
    assert dim % 2 == 0, f"sinusoidal_1d dim must be even, got {dim}"
    position = torch.arange(length, device=device).float().unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # (length, dim)


def sinusoidal_3d(T, H, W, dim, device):
    """
    3D sinusoidal PE: splits the channel dim into three chunks (time,
    height, width), computes a standard 1D sinusoidal encoding per axis,
    then broadcasts + concatenates into one (T, H, W, dim) grid. Direct 3D
    extension of the original Transformer's 1D PE / 2D ViT PE.
    Pick stage_dims divisible by 6 so the split has no leftover channels.
    """
    dim_t = (dim // 3 // 2) * 2
    dim_h = (dim // 3 // 2) * 2
    dim_w = dim - dim_t - dim_h
    if dim_w % 2 != 0:
        dim_w -= 1

    pe_t = sinusoidal_1d(T, dim_t, device)
    pe_h = sinusoidal_1d(H, dim_h, device)
    pe_w = sinusoidal_1d(W, dim_w, device)

    pe = torch.zeros(T, H, W, dim, device=device)
    pe[..., :dim_t] = pe_t[:, None, None, :]
    pe[..., dim_t:dim_t + dim_h] = pe_h[None, :, None, :]
    pe[..., dim_t + dim_h:dim_t + dim_h + dim_w] = pe_w[None, None, :, :]
    return pe  # (T, H, W, dim)


class TransformerBlock(nn.Module):
    """Standard pre-norm Transformer encoder block: MHSA + MLP, both residual."""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x
class PatchEmbed3D(nn.Module):
    """Patchify raw input. Time kernel/stride = 1 -> no cross-frame mixing here.
    Zero-pads H, W up to the nearest multiple of patch_size so ANY input
    resolution works, not just exact multiples."""
    def __init__(self, in_channels, embed_dim, patch_size=2):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, embed_dim,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )

    def forward(self, x):
        B, C, T, H, W = x.shape
        pad_h = (-H) % self.patch_size
        pad_w = (-W) % self.patch_size
        if pad_h or pad_w:
            # F.pad pads the LAST dim first: (W_left, W_right, H_left, H_right)
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return self.proj(x)  # (B, embed_dim, T, ceil(H/p), ceil(W/p))


class PatchMerging3D(nn.Module):
    """Swin-style: groups 2x2 spatial neighbors, concats channels, projects down. T untouched.
    Zero-pads H, W to even if needed, so odd resolutions at any stage still work."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim * 4)
        self.reduction = nn.Linear(in_dim * 4, out_dim)

    def forward(self, x):
        B, C, T, H, W = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            H, W = H + pad_h, W + pad_w

        x = x.permute(0, 2, 3, 4, 1)  # (B, T, H, W, C)
        x0, x1 = x[:, :, 0::2, 0::2, :], x[:, :, 1::2, 0::2, :]
        x2, x3 = x[:, :, 0::2, 1::2, :], x[:, :, 1::2, 1::2, :]
        merged = torch.cat([x0, x1, x2, x3], dim=-1)  # (B, T, ceil(H/2), ceil(W/2), 4C)
        merged = self.reduction(self.norm(merged))
        return merged.permute(0, 4, 1, 2, 3)
class VideoTransformer(nn.Module):
    """
    patch embed -> [stage: (add 3D sin PE -> N transformer blocks) -> patch merge] x num_stages -> pool -> classify

    stage_dims / stage_depths / num_heads must all be the same length (= num stages).
    Pick stage_dims as multiples of 6 (for clean sinusoidal-PE splitting) and
    each dim divisible by its num_heads (standard MHSA requirement).
    """
    def __init__(
        self,
        in_channels=3,
        num_classes=10,
        input_shape=(2, 40, 40),   # (T, H, W) after concatenating the two frames
        patch_size=2,
        stage_dims=(96, 192, 384),
        stage_depths=(2, 2, 4),
        num_heads=(3, 6, 12),
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        assert len(stage_dims) == len(stage_depths) == len(num_heads)

        T, H, W = input_shape
        self.patch_embed = PatchEmbed3D(in_channels, stage_dims[0], patch_size=patch_size)
        H, W = H // patch_size, W // patch_size

        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()

        dim = stage_dims[0]
        for i, (depth, heads) in enumerate(zip(stage_depths, num_heads)):
            self.stages.append(nn.ModuleList([
                TransformerBlock(dim, heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]))
            is_last = (i == len(stage_dims) - 1)
            if not is_last:
                next_dim = stage_dims[i + 1]
                self.merges.append(PatchMerging3D(dim, next_dim))
                dim, H, W = next_dim, H // 2, W // 2
            else:
                self.merges.append(None)

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(dim, num_classes)
        self._pe_cache = {}

    def _get_pe(self, T, H, W, dim, device):
        key = (T, H, W, dim, device)
        if key not in self._pe_cache:
            pe = sinusoidal_3d(T, H, W, dim, device).reshape(1, T * H * W, dim)
            self._pe_cache[key] = pe
        return self._pe_cache[key]

    def forward(self, x, y):
       
        print("="*50)
        print(x.shape,y.shape)
        if x.dim() == 4:
            x = x.unsqueeze(2)
        if y.dim() == 4:
            y = y.unsqueeze(2)
        x = torch.cat([x, y], dim=2)  # (B, C, T, H, W)
        x = self.patch_embed(x)

        for i, blocks in enumerate(self.stages):
            B, C, T, H, W = x.shape
            tokens = x.flatten(2).transpose(1, 2) + self._get_pe(T, H, W, C, x.device)
            for block in blocks:
                tokens = block(tokens)
            x = tokens.transpose(1, 2).reshape(B, C, T, H, W)
            if self.merges[i] is not None:
                x = self.merges[i](x)

        B, C, T, H, W = x.shape
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        pooled = self.dropout(tokens.mean(dim=1))
        return self.classifier(pooled)
