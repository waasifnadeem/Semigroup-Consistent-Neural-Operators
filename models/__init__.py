"""Neural operator backbones and their builders.

Two regimes, three backbones, 1D and 2D:
  fixed-step        one call advances the state by one time step
  step-conditioned  the step size is a model input, Phi(state, delta_steps)

Every model exposes forward(state, delta_steps=None, forcing=None) -> next_state on
channels-last states, (B, Nx, C) in 1D and (B, Nx, Ny, C) in 2D.
"""
import torch

from .fixed_fno import FixedFNO1d, FixedFNO2d
from .fixed_rno import FixedRNO1d, FixedRNO2d
from .fixed_tc_conv import FixedTCConv1d, FixedTCConv2d
from .step_fno import StepFNO1d, StepFNO2d
from .step_rno import StepRNO1d, StepRNO2d
from .step_tc_conv import StepTCConv1d, StepTCConv2d

BACKBONES = ("fno", "rno", "tc_conv")


def _check(dim, backbone):
    if dim not in ("1d", "2d"):
        raise ValueError(f"unknown dim {dim!r}; choices: '1d', '2d'")
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; choices: {BACKBONES}")


def build_fixed_model(dim, backbone, cfg, device, dtype=torch.float32):
    """Build a fixed-step model.

    1D reads modes, width, n_layers, history_len, use_grid, state_channels (default 3);
    2D reads modes_x, modes_y, width, n_layers, history_len, state_channels (default 2).
    For tc_conv, n_layers is the number of residual blocks. The 1D FNO always appends a grid
    channel and does not read use_grid.
    """
    _check(dim, backbone)
    if dim == "1d":
        C = int(cfg.get("state_channels", 3))
        ug = bool(cfg.get("use_grid", False))
        if backbone == "fno":
            model = FixedFNO1d(cfg.get("modes", 16), cfg.get("width", 64),
                               cfg.get("n_layers", 4), C)
        elif backbone == "rno":
            model = FixedRNO1d(cfg.get("modes", 16), cfg.get("width", 64),
                               cfg.get("n_layers", 4), C,
                               cfg.get("history_len", 2), use_grid=ug)
        else:
            model = FixedTCConv1d(C, width=cfg.get("width", 64),
                                  n_blocks=cfg.get("n_layers", 4), use_grid=ug)
    else:
        C = int(cfg.get("state_channels", 2))
        if backbone == "fno":
            model = FixedFNO2d(cfg.get("modes_x", 12), cfg.get("modes_y", 12),
                               cfg.get("width", 32), cfg.get("n_layers", 4), C)
        elif backbone == "rno":
            model = FixedRNO2d(cfg.get("modes_x", 12), cfg.get("modes_y", 12),
                               cfg.get("width", 32), cfg.get("n_layers", 4), C,
                               cfg.get("history_len", 2))
        else:
            model = FixedTCConv2d(C, width=cfg.get("width", 64),
                                  n_blocks=cfg.get("n_layers", 4))
    return model.to(device=device, dtype=dtype)


def build_step_model(dim, backbone, cfg, device, dtype=torch.float32):
    """Build a step-conditioned model.

    1D reads modes, width, n_layers, history_len, use_grid, state_channels (default 1);
    2D reads modes_x, modes_y, width, n_layers, history_len, state_channels (default 2).
    For tc_conv, n_layers is the number of residual blocks.
    """
    _check(dim, backbone)
    if dim == "1d":
        C = int(cfg.get("state_channels", 1))
        ug = bool(cfg.get("use_grid", False))
        if backbone == "fno":
            model = StepFNO1d(cfg.get("modes", 32), cfg.get("width", 64),
                              cfg.get("n_layers", 4), C, use_grid=ug)
        elif backbone == "rno":
            model = StepRNO1d(cfg.get("modes", 32), cfg.get("width", 64),
                              cfg.get("n_layers", 4), C,
                              cfg.get("history_len", 2), use_grid=ug)
        else:
            model = StepTCConv1d(C, width=cfg.get("width", 64),
                                 n_blocks=cfg.get("n_layers", 4), use_grid=ug)
    else:
        C = int(cfg.get("state_channels", 2))
        if backbone == "fno":
            model = StepFNO2d(cfg.get("modes_x", 12), cfg.get("modes_y", 12),
                              cfg.get("width", 32), cfg.get("n_layers", 4), C)
        elif backbone == "rno":
            model = StepRNO2d(cfg.get("modes_x", 12), cfg.get("modes_y", 12),
                              cfg.get("width", 32), cfg.get("n_layers", 4), C,
                              cfg.get("history_len", 2))
        else:
            model = StepTCConv2d(C, width=cfg.get("width", 64),
                                 n_blocks=cfg.get("n_layers", 4))
    return model.to(device=device, dtype=dtype)
