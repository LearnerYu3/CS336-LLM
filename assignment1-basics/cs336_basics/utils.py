import math
import torch


def learning_rate_schedule(
    t: int,
    T: int,
    T_w: int,
    eta_max: float,
    eta_min: float = 0.0,
) -> float:
    """
    Cosine annealing learning rate schedule with linear warmup.
    Args:
        t: current iteration
        T: total number of iterations
        T_w: number of warmup iterations
        eta_max: maximum learning rate
        eta_min: minimum learning rate
    Returns:
        learning rate at iteration t
    """

    if t < T_w:
        return eta_max * (t / T_w)

    if t <= T:
        progress = (t - T_w) / (T - T_w)
        return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * progress))

    return eta_min

def gradient_clipping(
    parameters,
    max_norm: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Global L2 gradient norm clipping.
    Args:
        parameters: parameters of the model
        max_norm: maximum gradient norm
        eps: small constant to avoid division by zero
    Returns:
        clipped gradients
    """

    grads = []
    for p in parameters:
        if p.grad is not None:
            grads.append(p.grad.data.view(-1)) # flatten the gradient

    if len(grads) == 0:
        return torch.tensor(0.0)
    # 逐参数累加平方和
    total_norm_sq = torch.tensor(0.0, device=grads[0].device)
    for g in grads:
        total_norm_sq += torch.sum(g ** 2)

    total_norm = torch.sqrt(total_norm_sq)
    # 计算裁剪系数
    clip_coef = max_norm / (total_norm + eps)
    # 当裁剪系数小于1时，对每个参数的梯度进行裁剪
    clip_coef_clamped = min(clip_coef.item(), 1.0)

    if clip_coef_clamped < 1.0:
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(clip_coef_clamped)

    return total_norm

import os
import typing

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str|os.PathLike|typing.BinaryIO|typing.IO[bytes]
):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iteration": iteration,
        },
        out,
    )

def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint["iteration"]