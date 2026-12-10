"""Fixed-step Fourier neural operators: one call advances the state by one time step.

forward(state, delta_steps=None, forcing=None) -> next_state; delta_steps and forcing are
accepted for interface compatibility and ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import FNO2dCore, FourierLayer1d


class FixedFNO1d(nn.Module):
    """state + G([state, grid]) on (B, Nx, C); the grid coordinate is always appended."""

    def __init__(self, modes=16, width=64, n_layers=4, state_channels=3):
        super().__init__()
        self.lift = nn.Linear(state_channels + 1, width)
        self.layers = nn.ModuleList(
            [FourierLayer1d(width, modes) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, state_channels)
        self.n_layers = n_layers

    def forward(self, state, delta_steps=None, forcing=None):
        B, Nx, _ = state.shape
        grid = torch.linspace(0, 1, Nx, device=state.device, dtype=state.dtype)
        grid = grid.view(1, Nx, 1).expand(B, Nx, 1)
        h = self.lift(torch.cat([state, grid], dim=-1))
        for i, layer in enumerate(self.layers):
            h = layer(h, apply_activation=(i < self.n_layers - 1))
        delta = self.proj2(F.gelu(self.proj1(h)))
        return state + delta


class FixedFNO2d(nn.Module):
    """state + G(state) on (B, Nx, Ny, C)."""

    def __init__(self, modes_x=12, modes_y=12, width=32, n_layers=4, state_channels=2):
        super().__init__()
        self.core = FNO2dCore(modes_x, modes_y, width, n_layers,
                              in_channels=state_channels, out_channels=state_channels)

    def forward(self, state, delta_steps=None, forcing=None):
        return state + self.core(state)
