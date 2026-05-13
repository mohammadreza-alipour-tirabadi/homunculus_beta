# ============================================================
# Full VQ-VAE implementation with sensible channel scaling
# ============================================================

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vector_quantize_pytorch import VectorQuantize


# ============================================================
# Residual Block
# ============================================================

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x):
        return x + self.block(x)

# ============================================================
# Encoder
# - Spatial resolution ↓
# - Channel capacity ↑
# ============================================================

class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_multipliers=(1, 2, 4),
        num_res_blocks: int = 2,
    ):
        """
        Example with base_channels=128 and channel_multipliers=(1,2,4):

        Input        : (B, 3,   H,   W)
        Down 1       : (B, 128, H/2, W/2)
        Down 2       : (B, 256, H/4, W/4)
        Down 3       : (B, 512, H/8, W/8)  <-- VQ happens here
        """
        super().__init__()

        layers = []

        # Initial projection
        channels = base_channels
        layers.append(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        )

        # Downsampling stages
        for mult in channel_multipliers:
            out_channels = base_channels * mult

            # Downsample (stride-2 convolution)
            layers.append(
                nn.Conv2d(
                    channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
            )
            channels = out_channels

            # Residual processing at this resolution
            for _ in range(num_res_blocks):
                layers.append(ResBlock(channels))

        # Final refinement
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, channels, kernel_size=1))

        self.net = nn.Sequential(*layers)
        self.out_channels = channels  # latent channel dimension

    def forward(self, x):
        return self.net(x)


# ============================================================
# Decoder
# - Spatial resolution ↑
# - Channel capacity ↓
# ============================================================

class Decoder(nn.Module):
    def __init__(
        self,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_multipliers=(4, 2, 1),
        num_res_blocks: int = 2,
    ):
        """
        Mirrors the encoder.

        Input latent : (B, 512, H/8, W/8)
        Up 1         : (B, 256, H/4, W/4)
        Up 2         : (B, 128, H/2, W/2)
        Up 3         : (B, 128, H,   W)
        Output       : (B, 3,   H,   W)
        """
        super().__init__()

        layers = []

        channels = base_channels * channel_multipliers[0]

        # Initial projection
        layers.append(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

        for mult in channel_multipliers:
            out_ch = base_channels * mult

            # Residual processing
            for _ in range(num_res_blocks):
                layers.append(ResBlock(channels))

            # Upsample
            layers.append(
                nn.ConvTranspose2d(
                    channels,
                    out_ch,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
            )

            channels = out_ch

        # Final reconstruction
        layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(channels, out_channels, kernel_size=3, padding=1)
        )

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ============================================================
# VQ-VAE
# ============================================================

class VQVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_multipliers=(1, 2, 2, 4),
        codebook_size: int = 1024,
        commitment_weight: float = 0.25,
    ):
        super().__init__()

        # ----------------------------------------------------
        # Save configuration for future compatibility
        # ----------------------------------------------------
        self.config = dict(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers,
            codebook_size=codebook_size,
            commitment_weight=commitment_weight,
        )

        # ----------------------------------------------------
        # Encoder
        # ----------------------------------------------------
        self.encoder = Encoder(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers,
        )

        latent_dim = self.encoder.out_channels

        # ----------------------------------------------------
        # Vector Quantizer
        # ----------------------------------------------------
        self.quantizer = VectorQuantize(
            dim=latent_dim,
            codebook_size=codebook_size,
            decay=0.8,
            commitment_weight=commitment_weight,
            kmeans_init=True,
            channel_last=False,  # (B, C, N) for CNNs
        )

        # ----------------------------------------------------
        # Decoder (mirror of encoder)
        # ----------------------------------------------------
        self.decoder = Decoder(
            out_channels=in_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers[::-1],
        )

    def forward(self, x):
        """
        x        : (B, 3, H, W)
        z_e      : (B, C, H', W')
        z_q      : (B, C, H', W')
        x_hat    : (B, 3, H, W)
        """
        z_e = self.encoder(x)
        B, C, H, W = z_e.shape
        zeo=z_e
        # Flatten spatial dims for VQ
        z_e = z_e.view(B, C, H * W)

        z_q, indices, vq_loss = self.quantizer(z_e)

        # Restore spatial shape
        z_q = z_q.view(B, C, H, W)

        x_hat = self.decoder(z_q)

        return x_hat, vq_loss, indices,zeo

    # ========================================================
    # Saving / Loading
    # ========================================================

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(self.state_dict(), path / "pytorch_model.bin")

        with open(path / "config.json", "w") as f:
            json.dump(self.config, f, indent=2)

        print(f"✅ VQVAE saved to {path}")
    @torch.no_grad()
    def codebook_utilization(self, indices):
        """Returns fraction of codebook entries that were used in a batch."""
        used = torch.unique(indices).numel()
        return used / self.quantizer.codebook_size


    @classmethod
    def from_pretrained(cls, path, map_location="cpu", strict=False):
        path = Path(path)

        with open(path / "config.json") as f:
            saved_config = json.load(f)

        model = cls(**saved_config)

        state_dict = torch.load(
            path / "pytorch_model.bin",
            map_location=map_location,
        )

        missing, unexpected = model.load_state_dict(
            state_dict, strict=strict
        )

        if missing:
            print("⚠️ Missing keys:", missing)
        if unexpected:
            print("⚠️ Unexpected keys:", unexpected)

        model.eval()
        return model
