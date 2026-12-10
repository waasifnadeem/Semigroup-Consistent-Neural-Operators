"""Step-conditioned residual convolutional networks (TC-Conv).

A sinusoidal embedding of the step size is projected to the channel width and added after the
lift convolution. The output layer is zero-initialised, so the map starts at identity.
forcing is accepted and ignored.
"""
import torch
import torch.nn as nn

from .layers import ResBlock1d, ResBlock2d, broadcast_delta, grid_1d, time_embedding


class StepTCConv1d(nn.Module):
    """Step-conditioned residual CNN on (B, Nx, C); use_grid appends a coordinate channel."""

    def __init__(self, state_channels=1, width=64, n_blocks=4, t_dim=32,
                 use_grid=False):
        super().__init__()
        self.t_dim = t_dim
        self.use_grid = use_grid
        in_ch = state_channels + (1 if use_grid else 0)
        self.inp = nn.Conv1d(in_ch, width, 1)
        self.blocks = nn.ModuleList([ResBlock1d(width) for _ in range(n_blocks)])
        self.t_proj = nn.Linear(t_dim, width)
        self.out = nn.Sequential(
            nn.Conv1d(width, width, 1), nn.GELU(),
            nn.Conv1d(width, state_channels, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, state, delta_steps=None, forcing=None):
        B, Nx, _ = state.shape
        t = broadcast_delta(delta_steps, B, state.device, state.dtype)
        te = self.t_proj(time_embedding(t, self.t_dim))        # (B, width)
        if self.use_grid:
            inp = torch.cat([state, grid_1d(B, Nx, state.device, state.dtype)], dim=-1)
        else:
            inp = state
        x = self.inp(inp.permute(0, 2, 1))                     # (B, width, Nx)
        x = x + te[:, :, None]
        for blk in self.blocks:
            x = blk(x)
        delta = self.out(x).permute(0, 2, 1)                   # (B, Nx, C)
        return state + delta


class StepTCConv2d(nn.Module):
    """Step-conditioned residual CNN on (B, Nx, Ny, C)."""

    def __init__(self, state_channels=2, width=64, n_blocks=4, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.inp = nn.Conv2d(state_channels, width, 1)
        self.blocks = nn.ModuleList([ResBlock2d(width) for _ in range(n_blocks)])
        self.t_proj = nn.Linear(t_dim, width)
        self.out = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.GELU(),
            nn.Conv2d(width, state_channels, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, state, delta_steps=None, forcing=None):
        B, Nx, Ny, _ = state.shape
        t = broadcast_delta(delta_steps, B, state.device, state.dtype)
        te = self.t_proj(time_embedding(t, self.t_dim))   # (B, width)
        x = self.inp(state.permute(0, 3, 1, 2))           # (B, width, Nx, Ny)
        x = x + te[:, :, None, None]
        for blk in self.blocks:
            x = blk(x)
        delta = self.out(x).permute(0, 2, 3, 1)           # (B, Nx, Ny, C)
        return state + delta
