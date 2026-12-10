"""Generic building blocks."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def sincos_2d(h: int, w: int, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """Fixed 2-D sin/cos positional embedding, shape [h*w, dim] (row-major, like ViT patches)."""
    if dim % 4 != 0:
        raise ValueError("sincos_2d needs dim divisible by 4")
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing="ij")
    omega = torch.arange(dim // 4, dtype=torch.float32) / (dim // 4 - 1 if dim > 4 else 1)
    omega = 1.0 / (temperature ** omega)
    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, num_layers: int = 2,
                 norm_input: bool = False, act: type[nn.Module] = nn.GELU):
        super().__init__()
        layers: list[nn.Module] = []
        if norm_input:
            layers.append(nn.LayerNorm(in_dim))
        d = in_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden), act()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    @property
    def last(self) -> nn.Linear:
        return self.net[-1]  # type: ignore[return-value]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def init_last_layer(mlp: MLP, weight_std: float = 0.0, bias: float = 0.0) -> None:
    with torch.no_grad():
        if weight_std == 0.0:
            mlp.last.weight.zero_()
        else:
            mlp.last.weight.normal_(0.0, weight_std)
        mlp.last.bias.fill_(bias)


def dilate_mask_2d(mask: torch.Tensor, grid: tuple[int, int], radius: int) -> torch.Tensor:
    """Dilate boolean patch masks [..., N] laid out on a (h, w) grid by `radius` patches."""
    if radius <= 0:
        return mask
    h, w = grid
    shape = mask.shape
    m = mask.reshape(-1, 1, h, w).float()
    k = 2 * radius + 1
    m = torch.nn.functional.max_pool2d(m, kernel_size=k, stride=1, padding=radius)
    return (m > 0).reshape(shape)


def log_sigmoid_complement(x: torch.Tensor) -> torch.Tensor:
    """log(1 - sigmoid(x)) computed stably (= -softplus(x))."""
    return -torch.nn.functional.softplus(x)


def gaussian_nll(x: torch.Tensor, mean: torch.Tensor, logvar: torch.Tensor,
                 include_const: bool = False) -> torch.Tensor:
    """Element-wise Gaussian negative log-likelihood (diagonal)."""
    nll = 0.5 * ((x - mean) ** 2 * torch.exp(-logvar) + logvar)
    if include_const:
        nll = nll + 0.5 * math.log(2 * math.pi)
    return nll
