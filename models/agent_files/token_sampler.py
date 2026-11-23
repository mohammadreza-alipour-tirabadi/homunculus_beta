import torch
import torch.nn.functional as F


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k = None,
    top_p = None,
    repetition_penalty: float = 1.0,
    prev_tokens = None,
) -> torch.Tensor:
    """
    Sample the next token id from a transformer's output logits.

    Args:
        logits: shape (vocab_size,) or (batch, vocab_size) — raw logits
                for the LAST position only (not the whole sequence).
        temperature: >0. Lower = sharper/more deterministic, 0 = greedy argmax.
        top_k: if set, only keep the top_k highest-probability tokens.
        top_p: if set (0<p<=1), nucleus sampling — keep smallest set of
               tokens whose cumulative prob >= top_p.
        repetition_penalty: >1.0 discourages repeating tokens already
               generated (needs prev_tokens).
        prev_tokens: shape (seq_len,) or (batch, seq_len) — token ids
               generated so far, used only for repetition_penalty.

    Returns:
        token ids, shape (1,) or (batch,) — the sampled next token(s).
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)  # -> (1, vocab)

    logits = logits.clone().float()

    # 1. Repetition penalty
    if repetition_penalty != 1.0 and prev_tokens is not None:
        if prev_tokens.dim() == 1:
            prev_tokens = prev_tokens.unsqueeze(0)
        for b in range(logits.size(0)):
            seen = prev_tokens[b].unique()
            vals = logits[b, seen]
            logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

    # 2. Greedy decoding shortcut
    if temperature == 0:
        return logits.argmax(dim=-1)

    # 3. Temperature scaling
    logits = logits / temperature

    # 4. Top-k filtering
    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_vals = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
        logits[logits < kth_vals] = float("-inf")

    # 5. Top-p (nucleus) filtering
    if top_p is not None and 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # remove tokens beyond the cumulative top_p threshold
        sorted_mask = cum_probs - sorted_probs > top_p
        sorted_logits[sorted_mask] = float("-inf")

        # scatter back to original order
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(-1, sorted_idx, sorted_logits)

    # 6. Sample from the resulting distribution
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

    return next_token


if __name__ == "__main__":
    vocab_size = 50257
    fake_logits = torch.randn(vocab_size)

    print("Greedy:      ", sample_next_token(fake_logits, temperature=0))
    print("Temp=0.7:    ", sample_next_token(fake_logits, temperature=0.7))
    print("Top-k=50:    ", sample_next_token(fake_logits, temperature=1.0, top_k=50))
    print("Top-p=0.9:   ", sample_next_token(fake_logits, temperature=1.0, top_p=0.9))
    print("Top-k+top-p: ", sample_next_token(fake_logits, temperature=0.8, top_k=100, top_p=0.9))