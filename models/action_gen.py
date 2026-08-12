
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, dim, kv_dim=None, num_heads=8, dropout=0.0):
        super().__init__()
        kv_dim = kv_dim or dim
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(kv_dim, dim, bias=False)
        self.to_v = nn.Linear(kv_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_q, x_kv, kv_mask=None):
        B, Nq, _ = x_q.shape
        Nkv = x_kv.shape[1]

        q = self.to_q(x_q).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(x_kv).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(x_kv).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_bias = None
        if kv_mask is not None:
            attn_bias = torch.zeros(B, 1, 1, Nkv, device=x_q.device, dtype=q.dtype)
            attn_bias = attn_bias.masked_fill(~kv_mask[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, Nq, -1)
        return self.dropout(self.to_out(out))


class GatedLanguageDecoderBlock(nn.Module):
    """
    Causal self-attn + gated cross-attn into ONE specific DiT layer's tokens + FFN.
    The gate starts at 0 (tanh(0)=0) so at init this block behaves like a
    plain text-only decoder block; the model learns how much to lean on
    this particular DiT layer's features as training progresses.
    """

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_kv = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, kv_dim=dim, num_heads=num_heads, dropout=dropout)
        self.cross_gate = nn.Parameter(torch.zeros(1))  # zero-init: starts as a no-op

        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, dit_layer_tokens, causal_mask=None,
                text_key_padding_mask=None, dit_mask=None):
        # causal self-attention with padding mask
        h = self.norm_self(x)
        attn_out, _ = self.self_attn(
            h, h, h,
            attn_mask=causal_mask,                # (T, T) upper-tri -inf
            key_padding_mask=text_key_padding_mask, # (B, T) True where pad
            need_weights=False
        )
        x = x + attn_out

        # cross-attention unchanged
        cross_out = self.cross_attn(
            self.norm_cross_q(x),
            self.norm_cross_kv(dit_layer_tokens),
            dit_mask
        )
        x = x + torch.tanh(self.cross_gate) * cross_out

        x = x + self.mlp(self.norm_mlp(x))
        return x


class LayerAlignedVideoCaptioner(nn.Module):
    """
    Captioner block i cross-attends into DiT block mapping(i)'s tokens.
    Handles depth mismatch between DiT (N_dit_layers) and captioner (decoder_depth)
    via simple stride mapping.
    """

    def __init__(self, vocab_size, dit_dim, n_dit_layers, dim=512,
                 decoder_depth=6, num_heads=8, max_len=384):
        super().__init__()
        self.n_dit_layers = n_dit_layers
        self.decoder_depth = decoder_depth

        # project DiT hidden dim -> captioner dim (shared across layers; use a
        # per-layer ModuleList of projections instead if your DiT layers have
        # different widths, e.g. a U-Net-style DiT)
        self.dit_proj = nn.Linear(dit_dim, dim) if dit_dim != dim else nn.Identity()

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        self.blocks = nn.ModuleList([
            GatedLanguageDecoderBlock(dim, num_heads=num_heads) for _ in range(decoder_depth)
        ])
        self.norm_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # precompute captioner-layer -> DiT-layer index mapping
        self.layer_map = [
            min(int(i * n_dit_layers / decoder_depth), n_dit_layers - 1)
            for i in range(decoder_depth)
        ]

    def forward(self, dit_hidden_states, text_ids, attention_mask=None, dit_mask=None):
        """
        dit_hidden_states: list of length n_dit_layers, each (B, N_dit, dit_dim)
                            -- one tensor of hidden states per DiT block
        text_ids: (B, T)
        """
        assert len(dit_hidden_states) == self.n_dit_layers, \
            f"expected {self.n_dit_layers} DiT layer tensors, got {len(dit_hidden_states)}"

        dit_hidden_states = [self.dit_proj(h) for h in dit_hidden_states]

        B, T = text_ids.shape
        x = self.tok_emb(text_ids) + self.pos_emb[:, :T]
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=text_ids.device), diagonal=1)

        text_key_padding_mask = None
        if attention_mask is not None:
            # attention_mask: (B, T) with 1=real, 0=pad
            # key_padding_mask expects True where to ignore
            text_key_padding_mask = (attention_mask == 0)

        for i, block in enumerate(self.blocks):
            dit_layer_idx = self.layer_map[i]
            x = block(x, dit_hidden_states[dit_layer_idx],
                      causal_mask=causal_mask,
                      text_key_padding_mask=text_key_padding_mask,
                      dit_mask=dit_mask)

        x = self.norm_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(self, dit_hidden_states, bos_id, eos_id, max_new_tokens=30,
                 temperature=1.0, top_p=None, dit_mask=None, device="cuda"):
        """
        Naive (no KV-cache) autoregressive generation: re-run the full forward
        pass each step, take the logits at the LAST position, sample the next
        token from those, append, repeat. Fine for short captions.
        """
        self.eval()
        B = dit_hidden_states[0].shape[0]
        tokens = torch.full((B, 1), bos_id, dtype=torch.long, device=device)  # (B, 1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
    
        for _ in range(max_new_tokens):
            logits = self(dit_hidden_states, tokens, dit_mask=dit_mask)  # (B, T, vocab)
            next_logits = logits[:, -1, :]                                 # (B, vocab) <- output at LAST position
    
            if temperature != 1.0:
                next_logits = next_logits / temperature
            if top_p is not None:
                next_logits = _top_p_filter(next_logits, top_p)
    
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)            # sampled from position T's output
            next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, eos_id), next_token)
    
            tokens = torch.cat([tokens, next_token], dim=1)                 # append -> feeds back in as input next step
            finished = finished | (next_token.squeeze(1) == eos_id)
    
            if finished.all():
                break
    
        return tokens  # (B, T_generated) including leading BOS


def _top_p_filter(logits, top_p):
    """Nucleus sampling: zero out tail of the distribution beyond cumulative prob top_p."""
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)

    sorted_mask = cum_probs > top_p
    sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
    sorted_mask[:, 0] = False

    sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(1, sorted_idx, sorted_logits)
    return out
