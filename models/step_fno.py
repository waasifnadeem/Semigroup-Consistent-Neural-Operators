"""Step-conditioned Fourier neural operators: Phi(s, d) = s + d * G([s, d]).

The step size d (in units of the base time step) is broadcast as an extra input channel and
also scales the update. forcing is accepted and ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import FNO2dCore, FourierLayer1d, broadcast_delta, grid_1d


class StepFNO1d(nn.Module):
    """Step-conditioned FNO on (B, Nx, C); use_grid appends a coordinate channel."""

    def __init__(self, modes=32, width=64, n_layers=4, state_channels=1,
                 use_grid=False):
        super().__init__()
        self.state_channels = state_channels
        self.use_grid = use_grid
        in_ch = state_channels + (1 if use_grid else 0) + 1
        self.lift = nn.Linear(in_ch, width)
        self.layers = nn.ModuleList(
            [FourierLayer1d(width, modes) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, state_channels)
        self.n_layers = n_layers

    def forward(self, state, delta_steps=None, forcing=None):
        B, Nx, _ = state.shape
        steps = broadcast_delta(delta_steps, B, state.device, state.dtype)
        step_feat = steps.view(B, 1, 1).expand(B, Nx, 1)
        feats = [state]
        if self.use_grid:
            feats.append(grid_1d(B, Nx, state.device, state.dtype))
        feats.append(step_feat)
        h = self.lift(torch.cat(feats, dim=-1))
        for i, layer in enumerate(self.layers):
            h = layer(h, apply_activation=(i < self.n_layers - 1))
        delta = self.proj2(F.gelu(self.proj1(h)))
        return state + steps.view(B, 1, 1) * delta


class StepFNO2d(nn.Module):
    """Step-conditioned FNO on (B, Nx, Ny, C)."""

    def __init__(self, modes_x=12, modes_y=12, width=32, n_layers=4, state_channels=2):
        super().__init__()
        self.state_channels = state_channels
        self.core = FNO2dCore(modes_x, modes_y, width, n_layers,
                              in_channels=state_channels + 1,
                              out_channels=state_channels)

    def forward(self, state, delta_steps=None, forcing=None):
        B, Nx, Ny, _ = state.shape
        steps = broadcast_delta(delta_steps, B, state.device, state.dtype)
        step_feat = steps.view(B, 1, 1, 1).expand(B, Nx, Ny, 1)
        inp = torch.cat([state, step_feat], dim=-1)
        return state + steps.view(B, 1, 1, 1) * self.core(inp)
