"""Fixed-step recurrent neural operators: an FNO acting on a buffer of past states.

The buffer holds the last `history_len` states concatenated along channels. forward() is
stateless (the buffer is rebuilt from the input on every call); step() and rollout() carry
the buffer explicitly. delta_steps and forcing are accepted and ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import FNO2dCore, FourierLayer1d


class FixedRNO1d(nn.Module):
    """Recurrent FNO on (B, Nx, C). use_grid appends a coordinate channel to the lift
    input (not stored in the buffer), needed for boundary-driven problems."""

    def __init__(self, modes=16, width=64, n_layers=4,
                 state_channels=3, history_len=2, use_grid=False):
        super().__init__()
        self.state_channels = state_channels
        self.history_len = history_len
        self.use_grid = use_grid
        in_ch = state_channels * history_len + (1 if use_grid else 0)
        self.lift = nn.Linear(in_ch, width)
        self.layers = nn.ModuleList(
            [FourierLayer1d(width, modes) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, state_channels)
        self.n_layers = n_layers

    def init_buffer(self, state):
        return state.repeat(1, 1, self.history_len)     # (B, Nx, C*H)

    def step(self, buffer, forcing=None):
        if self.use_grid:
            B, Nx, _ = buffer.shape
            grid = torch.linspace(0, 1, Nx, device=buffer.device,
                                  dtype=buffer.dtype).view(1, Nx, 1).expand(B, Nx, 1)
            h = self.lift(torch.cat([buffer, grid], dim=-1))
        else:
            h = self.lift(buffer)
        for i, layer in enumerate(self.layers):
            h = layer(h, apply_activation=(i < self.n_layers - 1))
        cur = buffer[..., -self.state_channels:]
        nxt = cur + self.proj2(F.gelu(self.proj1(h)))
        new_buf = torch.cat([buffer[..., self.state_channels:], nxt], dim=-1)
        return nxt, new_buf

    def forward(self, state, delta_steps=None, forcing=None):
        buf = self.init_buffer(state)
        nxt, _ = self.step(buf, forcing)
        return nxt

    @torch.no_grad()
    def rollout(self, state0, n_steps, forcing=None):
        squeeze = state0.dim() == 2
        if squeeze:
            state0 = state0.unsqueeze(0)
        buf = self.init_buffer(state0)
        traj = [state0]
        for _ in range(n_steps):
            nxt, buf = self.step(buf, forcing)
            traj.append(nxt)
        out = torch.stack(traj, dim=1)
        return out.squeeze(0) if squeeze else out


class FixedRNO2d(nn.Module):
    """Recurrent FNO on (B, Nx, Ny, C)."""

    def __init__(self, modes_x=12, modes_y=12, width=32, n_layers=4,
                 state_channels=2, history_len=2):
        super().__init__()
        self.state_channels = state_channels
        self.history_len = history_len
        in_ch = state_channels * history_len
        self.core = FNO2dCore(modes_x, modes_y, width, n_layers,
                              in_channels=in_ch, out_channels=state_channels)

    def init_buffer(self, state):
        return state.repeat(1, 1, 1, self.history_len)

    def step(self, buffer, forcing=None):
        cur = buffer[..., -self.state_channels:]
        nxt = cur + self.core(buffer)
        new_buf = torch.cat([buffer[..., self.state_channels:], nxt], dim=-1)
        return nxt, new_buf

    def forward(self, state, delta_steps=None, forcing=None):
        buf = self.init_buffer(state)
        nxt, _ = self.step(buf, forcing)
        return nxt

    @torch.no_grad()
    def rollout(self, state0, n_steps, forcing=None):
        squeeze = state0.dim() == 3
        if squeeze:
            state0 = state0.unsqueeze(0)
        buf = self.init_buffer(state0)
        traj = [state0]
        for _ in range(n_steps):
            nxt, buf = self.step(buf, forcing)
            traj.append(nxt)
        out = torch.stack(traj, dim=1)
        return out.squeeze(0) if squeeze else out
