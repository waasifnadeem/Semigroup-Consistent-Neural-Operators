"""Crank-Nicolson residual of the 1D compressible Euler equations (PDEBench 1D CFD).

The data are generated with negligible viscosity (eta = zeta = 1e-8), so the residual uses the
inviscid equations in primitive form for w = (rho, v, p):

  drho/dt = -d(rho v)/dx
  dv/dt   = -v dv/dx - (1/rho) dp/dx
  dp/dt   = -gamma p dv/dx - v dp/dx

  R = (w_{k+1} - w_k) / dt - (F(w_k) + F(w_{k+1})) / 2

Derivatives are spectral (periodic). States are channels-last, (B, Nx, 3).
"""
import math

import torch

GAMMA = 1.4
DT = 0.01


def spectral_deriv(f, dx):
    """df/dx by spectral differentiation (periodic). f: (B, Nx, C)."""
    B, Nx, C = f.shape
    f_ft = torch.fft.rfft(f, dim=1)
    k = torch.arange(f_ft.shape[1], device=f.device, dtype=f.dtype)
    # The Nyquist mode is zeroed so that the derivative stays real.
    nyq = Nx // 2
    k[nyq] = 0.0
    freq = 2.0 * math.pi / (Nx * dx) * k
    df_ft = (1j * freq[:, None]).to(f_ft.dtype) * f_ft
    return torch.fft.irfft(df_ft, n=Nx, dim=1)


def cfd_rhs(w, dx, gamma=GAMMA):
    """Time derivative F(w). w: (B, Nx, 3)."""
    rho = w[..., 0:1]
    v = w[..., 1:2]
    p = w[..., 2:3]

    rho_v = rho * v
    drho_v_dx = spectral_deriv(rho_v, dx)
    dv_dx = spectral_deriv(v, dx)
    dp_dx = spectral_deriv(p, dx)

    F_rho = -drho_v_dx
    F_v = -v * dv_dx - dp_dx / rho.clamp(min=0.5)
    F_p = -gamma * p * dv_dx - v * spectral_deriv(p, dx)

    return torch.cat([F_rho, F_v, F_p], dim=-1)


def _spectral_lowpass_1d(f, modes):
    """Keep the lowest `modes` rfft wavenumbers. f: (B, Nx, C)."""
    Nx = f.shape[1]
    ft = torch.fft.rfft(f, dim=1)
    mask = torch.zeros(ft.shape[1], device=f.device, dtype=f.dtype)
    mask[:min(modes, ft.shape[1])] = 1.0
    return torch.fft.irfft(ft * mask.view(1, -1, 1), n=Nx, dim=1)


def make_cfd_cn_residual_normspace(Nx=1024, dx=None, dt=DT, gamma=GAMMA,
                                   mean=None, std=None, lowpass_modes=16,
                                   normalize=True):
    """Residual for a model that operates on standardised states.

    The states are mapped back to physical units with mean and std (shape (C,)), the residual
    is formed there, low-passed to lowpass_modes and, with normalize, divided by the RMS of
    F(w_k) (clamped below at 1).
    """
    if dx is None:
        dx = 1.0 / Nx
    if mean is not None:
        mean = mean.reshape(1, 1, -1)
        std = std.reshape(1, 1, -1)

    def residual_fn(w_k, w_kp1, forcing=None):
        if mean is not None:
            w_k = w_k * std + mean
            w_kp1 = w_kp1 * std + mean
        f_k = cfd_rhs(w_k, dx, gamma)
        f_kp1 = cfd_rhs(w_kp1, dx, gamma)
        R = (w_kp1 - w_k) / dt - 0.5 * (f_k + f_kp1)
        if lowpass_modes is not None:
            R = _spectral_lowpass_1d(R, lowpass_modes)
        if normalize:
            scale = f_k.detach().pow(2).mean().sqrt().clamp(min=1.0)
            R = R / scale
        return R

    return residual_fn
