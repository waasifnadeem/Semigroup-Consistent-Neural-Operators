"""Step-conditioned recurrent neural operators: an FNO on a buffer of past states.

The buffer holds the last `history_len` states concatenated along channels; the step size is
appended as one channel and scales the update. forward() is stateless (the buffer is rebuilt
from the input on every call); step() and rollout() carry the buffer explicitly. forcing is
accepted and ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import FNO2dCore, FourierLayer1d, broadcast_delta, grid_1d


class StepRNO1d(nn.Module):
    """Step-conditioned recurrent FNO on (B, Nx, C); use_grid appends a coordinate channel."""

    def __init__(self, modes=32, width=64, n_layers=4, state_channels=1,
                 history_len=2, use_grid=False):
        super().__init__()
        self.state_channels = state_channels
        self.history_len = history_len
        self.use_grid = use_grid
        in_ch = state_channels * history_len + (1 if use_grid else 0) + 1
        self.lift = nn.Linear(in_ch, width)
        self.layers = nn.ModuleList(
            [FourierLayer1d(width, modes) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, state_channels)
        self.n_layers = n_layers

    def init_buffer(self, state):
        return state.repeat(1, 1, self.history_len)            # (B, Nx, C*H)

    def step(self, buffer, delta_steps=None, forcing=None):
        B, Nx, _ = buffer.shape
        steps = broadcast_delta(delta_steps, B, buffer.device, buffer.dtype)
        step_feat = steps.view(B, 1, 1).expand(B, Nx, 1)
        feats = [buffer]
        if self.use_grid:
            feats.append(grid_1d(B, Nx, buffer.device, buffer.dtype))
        feats.append(step_feat)
        h = self.lift(torch.cat(feats, dim=-1))
        for i, layer in enumerate(self.layers):
            h = layer(h, apply_activation=(i < self.n_layers - 1))
        cur = buffer[..., -self.state_channels:]
        nxt = cur + steps.view(B, 1, 1) * self.proj2(F.gelu(self.proj1(h)))
        new_buf = torch.cat([buffer[..., self.state_channels:], nxt], dim=-1)
        return nxt, new_buf

    def forward(self, state, delta_steps=None, forcing=None):
        buf = self.init_buffer(state)
        nxt, _ = self.step(buf, delta_steps, forcing)
        return nxt

    @torch.no_grad()
    def rollout(self, state0, n_steps, forcing=None):
        squeeze = state0.dim() == 2
        if squeeze:
            state0 = state0.unsqueeze(0)
        buf = self.init_buffer(state0)
        traj = [state0]
        for _ in range(n_steps):
            nxt, buf = self.step(buf, 1.0, forcing)
            traj.append(nxt)
        out = torch.stack(traj, dim=1)
        return out.squeeze(0) if squeeze else out


class StepRNO2d(nn.Module):
    """Step-conditioned recurrent FNO on (B, Nx, Ny, C)."""

    def __init__(self, modes_x=12, modes_y=12, width=32, n_layers=4,
                 state_channels=2, history_len=2):
        super().__init__()
        self.state_channels = state_channels
        self.history_len = history_len
        in_ch = state_channels * history_len + 1
        self.core = FNO2dCore(modes_x, modes_y, width, n_layers,
                              in_channels=in_ch, out_channels=state_channels)

    def init_buffer(self, state):
        return state.repeat(1, 1, 1, self.history_len)

    def step(self, buffer, delta_steps=None, forcing=None):
        B, Nx, Ny, _ = buffer.shape
        steps = broadcast_delta(delta_steps, B, buffer.device, buffer.dtype)
        step_feat = steps.view(B, 1, 1, 1).expand(B, Nx, Ny, 1)
        inp = torch.cat([buffer, step_feat], dim=-1)
        cur = buffer[..., -self.state_channels:]
        nxt = cur + steps.view(B, 1, 1, 1) * self.core(inp)
        new_buf = torch.cat([buffer[..., self.state_channels:], nxt], dim=-1)
        return nxt, new_buf

    def forward(self, state, delta_steps=None, forcing=None):
        buf = self.init_buffer(state)
        nxt, _ = self.step(buf, delta_steps, forcing)
        return nxt

    @torch.no_grad()
    def rollout(self, state0, n_steps, forcing=None):
        squeeze = state0.dim() == 3
        if squeeze:
            state0 = state0.unsqueeze(0)
        buf = self.init_buffer(state0)
        traj = [state0]
        for _ in range(n_steps):
            nxt, buf = self.step(buf, 1.0, forcing)
            traj.append(nxt)
        out = torch.stack(traj, dim=1)
        return out.squeeze(0) if squeeze else out
