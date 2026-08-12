import torch
import torch.nn as nn
from einops import rearrange


class Attention(nn.Module):
    r"""
    Attention Module for DiT.
    This is same as VIT code and does not have any changes
    from it.
    """
    def __init__(self, config):
        super().__init__()
        self.n_heads = config['num_heads']
        self.hidden_size = config['hidden_size']
        self.head_dim = config['head_dim']

        self.att_dim = self.n_heads * self.head_dim

        # QKV projection for the input
        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.att_dim, bias=True)
        self.output_proj = nn.Sequential(
            nn.Linear(self.att_dim, self.hidden_size))

        ############################
        # DiT Layer Initialization #
        ############################
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.constant_(self.qkv_proj.bias, 0)
        nn.init.xavier_uniform_(self.output_proj[0].weight)
        nn.init.constant_(self.output_proj[0].bias, 0)
    def forward(self, x, mask=None):
        B, N = x.shape[:2]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.att_dim, dim=-1)
        
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.n_heads).clone()
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.n_heads).clone()
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.n_heads).clone()
        if torch.is_tensor(mask):
            mask=mask.clone()
        # Use PyTorch's fused/memory‑efficient implementation.
        # FlashAttention will be used automatically if the hardware supports it.
        #print("q:",q.shape,q.is_contiguous())
        #print("v:",v.shape,v.is_contiguous())
        #print("k:",k.shape,k.is_contiguous())
        #print("mask:",mask.shape,mask.is_contiguous())
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
        )
        
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.output_proj(out)
    '''def forward(self, x):
        #  Converting to Attention Dimension
        ######################################################
        # Batch Size x Number of Patches x Dimension
        B, N = x.shape[:2]
        # Projecting to 3*att_dim and then splitting to get q, k v(each of att_dim)
        # qkv -> Batch Size x Number of Patches x (3* Attention Dimension)
        # q(as well as k and v) -> Batch Size x Number of Patches x Attention Dimension
        q, k, v = self.qkv_proj(x).split(self.att_dim, dim=-1)
        # Batch Size x Number of Patches x Attention Dimension
        # -> Batch Size x Number of Patches x (Heads * Head Dimension)
        # -> Batch Size x Number of Patches x (Heads * Head Dimension)
        # -> Batch Size x Heads x Number of Patches x Head Dimension
        # -> B x H x N x Head Dimension
        q = rearrange(q, 'b n (n_h h_dim) -> b n_h n h_dim',
                      n_h=self.n_heads, h_dim=self.head_dim)
        k = rearrange(k, 'b n (n_h h_dim) -> b n_h n h_dim',
                      n_h=self.n_heads, h_dim=self.head_dim)
        v = rearrange(v, 'b n (n_h h_dim) -> b n_h n h_dim',
                      n_h=self.n_heads, h_dim=self.head_dim)
        #########################################################

        # Compute Attention Weights
        #########################################################
        # B x H x N x Head Dimension @ B x H x Head Dimension x N
        # -> B x H x N x N
        att = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** (-0.5))
        att = torch.nn.functional.softmax(att, dim=-1)
        #########################################################

        # Weighted Value Computation
        #########################################################
        #  B x H x N x N @ B x H x N x Head Dimension
        # -> B x H x N x Head Dimension
        out = torch.matmul(att, v)
        #########################################################

        # Converting to Transformer Dimension
        #########################################################
        # B x N x (Heads * Head Dimension) -> B x N x (Attention Dimension)
        out = rearrange(out, 'b n_h n h_dim -> b n (n_h h_dim)')
        #  B x N x Dimension
        out = self.output_proj(out)
        ##########################################################

        return out'''
