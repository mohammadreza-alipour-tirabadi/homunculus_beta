import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from pathlib import Path
from einops import rearrange
# =============================== #
#   Building Blocks
# =============================== #
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm="batch", activation="silu"):
        super().__init__()
        self.use_projection = in_channels != out_channels

        if norm == "batch":
            norm_layer = nn.BatchNorm2d
        elif norm == "group":
            norm_layer = lambda c: nn.GroupNorm(32, c)
        else:
            norm_layer = nn.Identity

        act_layer = {
            "relu": nn.ReLU(inplace=True),
            "leakyrelu": nn.LeakyReLU(0.2, inplace=True),
            "silu": nn.SiLU(inplace=True),
        }[activation]

        self.block = nn.Sequential(
            norm_layer(in_channels),
            act_layer,
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            norm_layer(out_channels),
            act_layer,
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )

        self.proj = (
            nn.Conv2d(in_channels, out_channels, 1)
            if self.use_projection
            else nn.Identity()
        )

    def forward(self, x):
        return self.block(x) + self.proj(x)


# =============================== #
#   Encoder
# =============================== #
class Encoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, latent_dim=256, num_blocks=3):
        super().__init__()
        channels = base_channels
        layers = [nn.Conv2d(in_channels, channels, 3, padding=1)]
        for i in range(num_blocks):
            layers.append(ResidualBlock(channels, channels * 2))
            layers.append(nn.Conv2d(channels * 2, channels * 2, 4, stride=2, padding=1))
            channels *= 2
        self.net = nn.Sequential(*layers)
        self.mean = nn.Conv2d(channels, latent_dim, 1)
        self.logvar = nn.Conv2d(channels, latent_dim, 1)

    def forward(self, x):
        h = self.net(x)
        return self.mean(h), self.logvar(h)


# =============================== #
#   Decoder
# =============================== #
class Decoder(nn.Module):
    def __init__(self, out_channels=3, base_channels=64, latent_dim=256, num_blocks=3):
        super().__init__()
        channels = base_channels * (2 ** num_blocks)
        layers = [nn.Conv2d(latent_dim, channels, 3, padding=1)]
        for i in range(num_blocks):
            layers.append(ResidualBlock(channels, channels // 2))
            layers.append(
                nn.ConvTranspose2d(channels // 2, channels // 2, 4, stride=2, padding=1)
            )
            channels //= 2
        layers.append(nn.Conv2d(channels, out_channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return torch.sigmoid(self.net(z))


# =============================== #
#   VAE + Save/Load Functionality
# =============================== #
class AutoencoderKL(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        base_channels=64,
        latent_dim=256,
        num_blocks=3,
        kl_weight=1.0,
    ):
        super().__init__()
        self.config = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            latent_dim=latent_dim,
            num_blocks=num_blocks,
            kl_weight=kl_weight,
        )

        self.encoder = Encoder(in_channels, base_channels, latent_dim, num_blocks)
        self.decoder = Decoder(out_channels, base_channels, latent_dim, num_blocks)
        self.kl_weight = kl_weight
        self.Vmean= torch.tensor([-0.3267,  0.2832,  0.2116], device='cuda:0').view(1, -1, 1, 1)
        self.Vstd= torch.tensor([1.7527, 2.0345, 1.2003], device='cuda:0').view(1, -1, 1, 1)
    def forward(self, x):
        mean, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        z = mean + torch.randn_like(std) * std
        recon = self.decoder(z)

        kl_loss = self.kl_weight * torch.mean(
            -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=[1, 2, 3])
        )

        return recon, kl_loss

    def encode(self, x):
        mean, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std, mean, logvar

    def decode(self, z):
        return self.decoder(z)
    def normalizing_encode(self,x):
        t=x.size(2)
        x=rearrange(x,"b c t h w-> (b t) c h w")
        latents,_=self.encoder(x)
        latents=(latents - self.Vmean) / (self.Vstd+1e-6)
        return rearrange(latents," (b t) c h w -> b c t h w",t=t)
    def denormalizing_decode(self,latents):
        x=latents * self.Vstd.unsqueeze(2) + self.Vmean.unsqueeze(2)
        t=latents.size(2)
        x=rearrange(x,"b c t h w-> (b t) c h w")
        print(self.decoder(x).shape)
        x=self.decoder(x)
        #x=(x - self.Vmean) / (self.Vstd+1e-8)
        return rearrange(x," (b t) c h w -> b c t h w",t=t)
    # ---------- Save & Load ----------
    def save_pretrained(self, save_dir):
        """
        Save model weights and config, similar to HuggingFace AutoencoderKL.
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save weights
        torch.save(self.state_dict(), save_path / "pytorch_model.bin")

        # Save config
        with open(save_path / "config.json", "w") as f:
            json.dump(self.config, f, indent=4)

        print(f"✅ Model saved to {save_dir}")

    @classmethod
    def from_pretrained(cls, load_dir, map_location=None):
        """
        Load model and config, mimicking HuggingFace from_pretrained logic.
        """
        load_path = Path(load_dir)
        with open(load_path / "config.json", "r") as f:
            config = json.load(f)

        model = cls(**config)
        state_dict = torch.load(load_path / "pytorch_model.bin", map_location=map_location)
        model.load_state_dict(state_dict)
        model.eval()

        print(f"🔄 Loaded model from {load_dir} in eval mode")
        return model


# =============================== #
#   Example Usage
# =============================== #
import math
import torch
import torch.nn as nn
import json
from pathlib import Path

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm="batch", activation="silu"):
        super().__init__()
        self.use_projection = in_channels != out_channels
        if norm == "batch":
            norm_layer = nn.BatchNorm2d
        elif norm == "group":
            norm_layer = lambda c: nn.GroupNorm(32, c)
        else:
            norm_layer = nn.Identity
        act_layer = {
            "relu": nn.ReLU(inplace=True),
            "leakyrelu": nn.LeakyReLU(0.2, inplace=True),
            "silu": nn.SiLU(inplace=True),
        }[activation]
        self.block = nn.Sequential(
            norm_layer(in_channels),
            act_layer,
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            norm_layer(out_channels),
            act_layer,
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.proj = nn.Conv2d(in_channels, out_channels, 1) if self.use_projection else nn.Identity()

    def forward(self, x):
        return self.block(x) + self.proj(x)

class Encoder(nn.Module):
    def __init__(self, in_channels, base_channels, latent_dim, num_blocks):
        super().__init__()
        channels = base_channels
        layers = [nn.Conv2d(in_channels, channels, 3, padding=1)]
        for _ in range(num_blocks):
            layers.append(ResidualBlock(channels, channels * 2))
            layers.append(nn.Conv2d(channels * 2, channels * 2, 4, stride=2, padding=1))
            channels *= 2
        self.net = nn.Sequential(*layers)
        self.mean   = nn.Conv2d(channels, latent_dim, 1)
        self.logvar = nn.Conv2d(channels, latent_dim, 1)

    def forward(self, x):
        h = self.net(x)
        return self.mean(h), self.logvar(h)

class Decoder(nn.Module):
    def __init__(self, out_channels, base_channels, latent_dim, num_blocks):
        super().__init__()
        init_channels = base_channels * (2 ** num_blocks)
        layers = [nn.Conv2d(latent_dim, init_channels, 1)]
        channels = init_channels
        for _ in range(num_blocks):
            layers.append(ResidualBlock(channels, channels // 2))
            layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
            layers.append(nn.Conv2d(channels // 2, channels // 2, 3, padding=1))
            channels //= 2
        layers.append(nn.Conv2d(channels, out_channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)

class AutoencoderKL2(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        base_channels=64,
        latent_dim=256,
        img_size=64,
        kl_weight=0.1,
        free_bits=0.1,
        sparsity_weight=0.5,  
        num_blocks=2 
    ):
        super().__init__()
       
        
        self.config = dict(
            in_channels=in_channels, out_channels=out_channels,
            base_channels=base_channels, latent_dim=latent_dim,
             kl_weight=kl_weight,
            free_bits=free_bits, sparsity_weight=sparsity_weight,
        )
        self.encoder = Encoder(in_channels, base_channels, latent_dim, num_blocks)
        self.decoder = Decoder(out_channels, base_channels, latent_dim, num_blocks)
        self.kl_weight = kl_weight
        self.free_bits = free_bits
        self.sparsity_weight = sparsity_weight
        self.Vmean= torch.tensor([-0.3267,  0.2832,  0.2116], device='cuda:0').view(1, -1, 1, 1)
        self.Vstd= torch.tensor([1.7527, 2.0345, 1.2003], device='cuda:0').view(1, -1, 1, 1)
    def forward(self, x, kl_weight_override=None):
        mean, logvar = self.encoder(x)          # (B, latent_dim, 1, 1)
        std = torch.exp(0.5 * logvar)
        z = mean + torch.randn_like(std) * std
        recon = nn.functional.sigmoid(self.decoder(z))

        # KL loss (with free bits)
        kl_per_sample = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=[1,2,3])
        min_kl = self.free_bits * self.config['latent_dim']
        kl_per_sample = torch.max(kl_per_sample, torch.full_like(kl_per_sample, min_kl))
        beta = self.kl_weight if kl_weight_override is None else kl_weight_override
        kl_loss = beta * kl_per_sample.mean()

        # Sparsity penalty on mean
        sparsity_loss = self.sparsity_weight * mean.abs().mean()

        return recon, kl_loss, sparsity_loss

    def encode(self, x):
        mean, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std, mean, logvar

    def decode(self, z):
        return self.decoder(z)
    def normalizing_encode(self,x):
        t=x.size(2)
        x=rearrange(x,"b c t h w-> (b t) c h w")
        latents,_=self.vae.encoder(x)
        latents=(latents - self.Vmean) / (self.Vstd+1e-6)
        return rearrange(latents," (b t) c h w -> b c t h w",t=t)
    def denormalizing_decode(self,latents):
        x=latents * self.Vstd.unsqueeze(2) + self.Vmean.unsqueeze(2)
        t=latents.size(2)
        x=rearrange(x,"b c t h w-> (b t) c h w")
        print(self.vae.decoder(x).shape)
        x=self.vae.decoder(x)
        #x=(x - self.Vmean) / (self.Vstd+1e-8)
        return rearrange(x," (b t) c h w -> b c t h w",t=t)
    def save_pretrained(self, save_dir):
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_path / "pytorch_model.bin")
        with open(save_path / "config.json", "w") as f:
            json.dump(self.config, f, indent=4)
        print(f"✅ Model saved to {save_dir}")

    @classmethod
    def from_pretrained(cls, load_dir, map_location=None):
        load_path = Path(load_dir)
        with open(load_path / "config.json", "r") as f:
            config = json.load(f)
        model = cls(**config)
    
        # Load whatever file you have (rename .pt to .bin, or just use .pt directly)
        checkpoint = torch.load(load_path / "pytorch_model.bin", map_location=map_location)
        # or: checkpoint = torch.load(load_path / "model.pt", map_location=map_location)
    
        # Extract the actual model state_dict from the loaded object
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                # It's a training checkpoint dict -> use the sub-dict
                state_dict = checkpoint["model_state_dict"]
            else:
                # Assume it's a plain state_dict (no extra keys)
                state_dict = checkpoint
        elif hasattr(checkpoint, "state_dict"):
            # It's a whole model object
            state_dict = checkpoint.state_dict()
        else:
            raise TypeError(f"Unrecognised object type: {type(checkpoint)}")
    
        model.load_state_dict(state_dict)
        model.eval()
        print(f"🔄 Loaded model from {load_dir} in eval mode")
        return model