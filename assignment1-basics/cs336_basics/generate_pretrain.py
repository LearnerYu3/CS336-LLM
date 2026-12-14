import torch
import torch.nn.functional as F


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.0,
    filter_value: float = -float("inf"),
) -> torch.Tensor:
    """
    Apply top-k and top-p filtering to logits.
    
    Args:
        logits: Logits from the model.
        top_k: Top-k value to filter.
        top_p: Top-p value to filter.
        filter_value: Value to use for filtering.
        
    Returns:
        Filtered logits.
    """

    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Find the first cumulative probability that exceeds top_p
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits[indices_to_remove] = filter_value

    if squeeze:
        logits = logits.squeeze(0)

    return logits


def generate(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    eos_token_id: int = None,
) -> torch.Tensor:

    model.eval()
    device = next(model.parameters()).device

    if input_ids.device != device:
        input_ids = input_ids.to(device)

    seq = input_ids.clone()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            seq_in = seq[:, -context_length:]
            # forward
            logits = model(seq_in)

            logits = logits[:, -1, :]

            if temperature > 0:
                logits = logits / temperature
            else:
                pass

            logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)

            if temperature == 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
        
            seq = torch.cat([seq, next_token], dim=-1)

            if eos_token_id is not None:
                # check if eos token is generated
                if (next_token == eos_token_id).any():
                    break

    return seq

def generate_greedy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    eos_token_id: int = None,
) -> torch.Tensor:
    return generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=0.0,
        top_k=0,
        top_p=0.0,
        eos_token_id=eos_token_id,
    )

def generate_sample(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    eos_token_id: int = None,
) -> torch.Tensor:
    return generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_token_id,
    )
