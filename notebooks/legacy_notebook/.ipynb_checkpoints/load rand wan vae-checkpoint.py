import torch
from diffusers import AutoencoderKLWan

device = "cuda" if torch.cuda.is_available() else "cpu"

config = {
    "_class_name": "AutoencoderKLWan",
    "_diffusers_version": "0.34.0.dev0",

    # Architecture
    "base_dim": 32,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "dropout": 0.0,

    # Latent space
    "z_dim": 16,

    # Video / temporal behavior
    "temperal_downsample": [False, True, True],

    # Attention
    "attn_scales": [],

    # Latent normalization (required)
    "latents_mean": [
        -0.7571, -0.7089, -0.9113,  0.1075,
        -0.1745,  0.9653, -0.1517,  1.5508,
         0.4134, -0.0715,  0.5517, -0.3632,
        -0.1922, -0.9497,  0.2503, -0.2921,
    ],
    "latents_std": [
        2.8184, 1.4541, 2.3275, 2.6558,
        1.2196, 1.7708, 2.6052, 2.0743,
        3.2687, 2.1526, 2.8652, 1.5579,
        1.6382, 1.1253, 2.8251, 1.916,
],
}

# Randomly initialized WAN VAE
vae = AutoencoderKLWan(**config).to(device)
vae.train()
s=0
for p in vae.parameters():
    s+=p.numel()
print("parameter count:",s)
import torch
from diffusers import AutoencoderKLWan

device = "cuda" if torch.cuda.is_available() else "cpu"

vae = AutoencoderKLWan.from_pretrained(
    "../checkpoints/wanvae_14m_epoch/",
    #"C:/Users/moham/Downloads/models/wan_21-vae2/",
    torch_dtype=torch.float32
).to(device)