"""Shared building blocks: spectral convolutions, Fourier layers, residual conv blocks, helpers.

All spectral blocks are channels-last: (B, Nx, C) in 1D and (B, Nx, Ny, C) in 2D.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """FFT, multiply the lowest `modes` coefficients by learned weights, inverse FFT."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat) * scale
        )

    def forward(self, x):
        B, N, _ = x.shape
        x_ft = torch.fft.fft(x, dim=1)
        weights = self.weights.to(dtype=x_ft.dtype)

        out_ft = torch.zeros(B, N, self.out_channels,
                             dtype=x_ft.dtype, device=x.device)
        out_ft[:, :self.modes, :] = torch.einsum(
            'bmi,iom->bmo', x_ft[:, :self.modes, :], weights
        )
        return torch.fft.ifft(out_ft, dim=1).real


class FourierLayer1d(nn.Module):
    """Spectral convolution plus pointwise linear map, followed by an optional GELU."""

    def __init__(self, width, modes):
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.linear = nn.Linear(width, width)

    def forward(self, x, apply_activation=True):
        h = self.spectral(x) + self.linear(x)
        if apply_activation:
            h = F.gelu(h)
        return h


class SpectralConv2d(nn.Module):
    """Real-FFT spectral convolution with separate weights for the two retained corners."""

    def __init__(self, in_channels, out_channels, modes_x, modes_y):
        super().__init__()
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            torch.randn(in_channels, out_channels, modes_x, modes_y,
                        dtype=torch.cfloat) * scale)
        self.weights2 = nn.Parameter(
            torch.randn(in_channels, out_channels, modes_x, modes_y,
                        dtype=torch.cfloat) * scale)

    def forward(self, x):
        B, Nx, Ny, _ = x.shape
        x_ft = torch.fft.rfft2(x, dim=(1, 2))         # (B, Nx, Ny//2+1, in_C)
        Ny_ft = x_ft.shape[2]
        out_C = self.weights1.shape[1]
        out_ft = torch.zeros(B, Nx, Ny_ft, out_C,
                             dtype=x_ft.dtype, device=x.device)
        mx = min(self.modes_x, Nx)
        my = min(self.modes_y, Ny_ft)
        w1 = self.weights1[:, :, :mx, :my].to(dtype=x_ft.dtype)
        out_ft[:, :mx, :my, :] = torch.einsum(
            'bxyi,ioxy->bxyo', x_ft[:, :mx, :my, :], w1)
        w2 = self.weights2[:, :, :mx, :my].to(dtype=x_ft.dtype)
        out_ft[:, -mx:, :my, :] = torch.einsum(
            'bxyi,ioxy->bxyo', x_ft[:, -mx:, :my, :], w2)
        return torch.fft.irfft2(out_ft, s=(Nx, Ny), dim=(1, 2))


class FourierLayer2d(nn.Module):
    """Spectral convolution plus pointwise linear map, followed by an optional GELU."""

    def __init__(self, width, modes_x, modes_y):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes_x, modes_y)
        self.linear = nn.Linear(width, width)

    def forward(self, x, act=True):
        h = self.spectral(x) + self.linear(x)
        return F.gelu(h) if act else h


class FNO2dCore(nn.Module):
    """Plain 2D FNO: lift, Fourier layers, two-layer projection head."""

    def __init__(self, modes_x, modes_y, width, n_layers, in_channels, out_channels):
        super().__init__()
        self.n_layers = n_layers
        self.lift = nn.Linear(in_channels, width)
        self.layers = nn.ModuleList(
            [FourierLayer2d(width, modes_x, modes_y) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, out_channels)

    def forward(self, x):
        h = self.lift(x)
        for i, layer in enumerate(self.layers):
            h = layer(h, act=(i < self.n_layers - 1))
        return self.proj2(F.gelu(self.proj1(h)))


class ResBlock1d(nn.Module):
    """x + conv3(GELU(conv3(x))), channels-first."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class ResBlock2d(nn.Module):
    """x + conv3x3(GELU(conv3x3(x))), channels-first."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


def broadcast_delta(delta_steps, B, device, dtype):
    """Return the step size as a (B,) tensor; None means one step."""
    if delta_steps is None:
        return torch.ones(B, device=device, dtype=dtype)
    if isinstance(delta_steps, (int, float)):
        return torch.full((B,), float(delta_steps), device=device, dtype=dtype)
    delta_steps = torch.as_tensor(delta_steps, device=device, dtype=dtype)
    if delta_steps.dim() == 0:
        return delta_steps.repeat(B)
    if delta_steps.dim() == 1 and delta_steps.shape[0] == B:
        return delta_steps
    raise ValueError(f"delta_steps must be scalar or (B,), got {tuple(delta_steps.shape)}")


def grid_1d(B, Nx, device, dtype):
    """Normalised coordinate channel on [0, 1], shape (B, Nx, 1)."""
    g = torch.linspace(0, 1, Nx, device=device, dtype=dtype)
    return g.view(1, Nx, 1).expand(B, Nx, 1)


def time_embedding(t, dim=32):
    """Sinusoidal embedding of the step size. t: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(torch.linspace(0, math.log(1000), half, device=t.device,
                                     dtype=t.dtype))
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)
