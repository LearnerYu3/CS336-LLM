import torch



def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Numerical stable cross-entropy loss.
    Args:
        logits: (batch_size, seq_len, vocab_size)
        targets: (batch_size, seq_len)  
        
    Returns:
        (batch_size, seq_len)
    """

    # 展平为 2D
    orig_logits_shape = logits.shape
    vocab_size = orig_logits_shape[-1]

    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)

    # 减去 max 值，保证数值稳定性
    max_logits = logits_flat.max(dim=-1, keepdim=True).values # (N, 1)
    logits_stable = logits_flat - max_logits # (N, vocab_size)

    # 计算 log_sum-exp
    log_sum_exp = torch.log(torch.sum(torch.exp(logits_stable), dim=-1))

    # 用 gather 取每个 token 的 target logit
    target_logits = logits_stable.gather(
        dim=-1,
        index=targets_flat.unsqueeze(-1)
    ).squeeze(-1)

    # 计算每个 token 的loss
    per_token_loss = log_sum_exp - target_logits

    loss = per_token_loss.mean()

    return loss

def perplexity(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

    perplexity = cross_entropy(logits, targets)
    return perplexity
