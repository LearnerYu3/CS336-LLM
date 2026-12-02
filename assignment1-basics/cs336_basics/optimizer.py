import torch
from collections.abc import Callable, Iterable
from typing import Optional
import math

class SGD(torch.optim.Optimizer):

    def __init__(
        self,
        params,
        lr: float = 1e-3
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        
        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data
                state = self.state[p]

                if "t" not in state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p.data) # 一阶矩
                    state["v"] = torch.zeros_like(p.data) # 二阶矩

                t = state["t"]
                m = state["m"]
                v = state["v"]

                t += 1
                state["t"] = t

                # m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                m.mul_(beta1).add_(grad, alpha=1-beta1)
                # v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                # m_hat_t = m_t / (1 - beta1^t)
                m_hat = m / (1 - beta1 ** t)
                # v_hat_t = v_t / (1 - beta2^t)
                v_hat = v / (1 - beta2 ** t)
                # step_size = lr * m_hat_t / (sqrt(v_hat_t) + eps)
                denom = v_hat.sqrt().add_(eps)
                step_size = lr * m_hat / denom
                # apply weight decay
                if weight_decay != 0:
                    step_size = step_size + lr * weight_decay * p.data
                # update parameter
                p.data.add_(-step_size)
        
        return loss