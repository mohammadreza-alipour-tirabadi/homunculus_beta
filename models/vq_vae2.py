import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vector_quantize_pytorch import VectorQuantize


# ============================================================
# Residual Block (unchanged)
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
# Encoder (unchanged)
# ============================================================
class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_multipliers=(1, 2, 4),
        num_res_blocks: int = 2,
    ):
        super().__init__()
        layers = []
        channels = base_channels
        layers.append(nn.Conv2d(in_channels, channels, kernel_size=3, padding=1))

        for mult in channel_multipliers:
            out_channels = base_channels * mult
            layers.append(
                nn.Conv2d(channels, out_channels, kernel_size=4, stride=2, padding=1)
            )
            channels = out_channels
            for _ in range(num_res_blocks):
                layers.append(ResBlock(channels))

        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, channels, kernel_size=1))
        self.net = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        return self.net(x)


# ============================================================
# Decoder (unchanged)
# ============================================================
class Decoder(nn.Module):
    def __init__(
        self,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_multipliers=(4, 2, 1),
        num_res_blocks: int = 2,
    ):
        super().__init__()
        layers = []
        channels = base_channels * channel_multipliers[0]
        layers.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1))

        for mult in channel_multipliers:
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                layers.append(ResBlock(channels))
            layers.append(
                nn.ConvTranspose2d(
                    channels, out_ch, kernel_size=4, stride=2, padding=1
                )
            )
            channels = out_ch

        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, out_channels, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ============================================================
# VQ-VAE – with utilisation fixes
# ============================================================
class VQVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        channel_multipliers=(1, 2, 2, 2),
        codebook_size: int = 1024,
        commitment_weight: float = 0.2,
        codebook_decay: float = 0.8,          # 🔁 Faster EMA
        use_cosine_sim: bool = True,          # 🎯 Cosine similarity
        kmeans_init: bool = True,
    ):
        super().__init__()

        # Save configuration
        self.config = dict(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers,
            codebook_size=codebook_size,
            commitment_weight=commitment_weight,
            codebook_decay=codebook_decay,
            use_cosine_sim=use_cosine_sim,
            kmeans_init=kmeans_init,
        )

        # Encoder
        self.encoder = Encoder(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers,
        )

        latent_dim = self.encoder.out_channels

        # Vector Quantizer – key changes
        self.quantizer = VectorQuantize(
            dim=latent_dim,
            codebook_size=codebook_size,
            decay=codebook_decay,               # faster decay
            commitment_weight=commitment_weight,
            kmeans_init=kmeans_init,
            use_cosine_sim=use_cosine_sim,      # normalise everything
            channel_last=False,
        )

        # Decoder
        self.decoder = Decoder(
            out_channels=in_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers[::-1],
        )

    def forward(self, x):
        z_eo = self.encoder(x)
        B, C, H, W = z_eo.shape

        z_e = z_eo.view(B, C, H * W)            # (B, C, N)

        z_q, indices, vq_loss = self.quantizer(z_e)

        z_q = z_q.view(B, C, H, W)
        x_hat = self.decoder(z_q)

        return x_hat, vq_loss, indices,z_eo

    # --------------------------------------------------------
    # Helpers for tracking codebook usage
    # --------------------------------------------------------
    @torch.no_grad()
    def codebook_utilization(self, indices):
        """Returns fraction of codebook entries that were used in a batch."""
        used = torch.unique(indices).numel()
        return used / self.quantizer.codebook_size

    # --------------------------------------------------------
    # Save / Load (unchanged)
    # --------------------------------------------------------
    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "pytorch_model.bin")
        with open(path / "config.json", "w") as f:
            json.dump(self.config, f, indent=2)
        print(f"✅ VQVAE saved to {path}")

    @classmethod
    def from_pretrained(cls, path, map_location="cpu", strict=False):
        path = Path(path)
        with open(path / "config.json") as f:
            saved_config = json.load(f)
        model = cls(**saved_config)
        state_dict = torch.load(path / "pytorch_model.bin", map_location=map_location)
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        if missing:
            print("⚠️ Missing keys:", missing)
        if unexpected:
            print("⚠️ Unexpected keys:", unexpected)
        model.eval()
        return model