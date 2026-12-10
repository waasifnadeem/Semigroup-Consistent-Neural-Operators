"""Fixed-step residual convolutional networks (TC-Conv without the step embedding).

forward(state, delta_steps=None, forcing=None) -> next_state; delta_steps and forcing are
accepted and ignored. The output layer is zero-initialised, so the map starts at identity.
"""
import torch
import torch.nn as nn

from .layers import ResBlock1d, ResBlock2d


class FixedTCConv1d(nn.Module):
    """Residual CNN on (B, Nx, C). use_grid appends a coordinate channel so the
    translation-equivariant network can localise a boundary condition."""

    def __init__(self, state_channels=3, width=64, n_blocks=4, use_grid=False):
        super().__init__()
        self.use_grid = use_grid
        self.inp = nn.Conv1d(state_channels + (1 if use_grid else 0), width, 1)
        self.blocks = nn.ModuleList([ResBlock1d(width) for _ in range(n_blocks)])
        self.out = nn.Sequential(
            nn.Conv1d(width, width, 1), nn.GELU(),
            nn.Conv1d(width, state_channels, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, state, delta_steps=None, forcing=None):
        if self.use_grid:
            B, Nx, _ = state.shape
            grid = torch.linspace(0, 1, Nx, device=state.device,
                                  dtype=state.dtype).view(1, Nx, 1).expand(B, Nx, 1)
            inp = torch.cat([state, grid], dim=-1)
        else:
            inp = state
        x = self.inp(inp.permute(0, 2, 1))              # (B, width, Nx)
        for blk in self.blocks:
            x = blk(x)
        delta = self.out(x).permute(0, 2, 1)            # (B, Nx, C)
        return state + delta


class FixedTCConv2d(nn.Module):
    """Residual CNN on (B, Nx, Ny, C)."""

    def __init__(self, state_channels=2, width=64, n_blocks=4):
        super().__init__()
        self.inp = nn.Conv2d(state_channels, width, 1)
        self.blocks = nn.ModuleList([ResBlock2d(width) for _ in range(n_blocks)])
        self.out = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.GELU(),
            nn.Conv2d(width, state_channels, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, state, delta_steps=None, forcing=None):
        x = self.inp(state.permute(0, 3, 1, 2))    # (B, width, Nx, Ny)
        for blk in self.blocks:
            x = blk(x)
        delta = self.out(x).permute(0, 2, 3, 1)    # (B, Nx, Ny, C)
        return state + delta
