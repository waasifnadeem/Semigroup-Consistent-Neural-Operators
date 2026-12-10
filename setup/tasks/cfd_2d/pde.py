"""Crank-Nicolson residual of the 2D compressible Euler equations (PDEBench 2D CFD).

The data have a small viscosity (eta = zeta = 0.01); as for the 1D problem the residual uses
the inviscid equations in primitive form for w = (rho, u, v, p):

  drho/dt = -(d(rho u)/dx + d(rho v)/dy)
  du/dt   = -(u du/dx + v du/dy) - (1/rho) dp/dx
  dv/dt   = -(u dv/dx + v dv/dy) - (1/rho) dp/dy
  dp/dt   = -gamma p (du/dx + dv/dy) - (u dp/dx + v dp/dy)

  R = (w_{k+1} - w_k) / dt - (F(w_k) + F(w_{k+1})) / 2

Derivatives are spectral (periodic). States are channels-last, (B, Nx, Ny, 4).
"""
import math

import torch

GAMMA = 5.0 / 3.0
DT = 0.05


def spectral_deriv(f, axis, dx):
    """Derivative along axis (1 = x, 2 = y) by spectral differentiation. f: (B, Nx, Ny, C)."""
    N = f.shape[axis]
    fh = torch.fft.fft(f, dim=axis)
    k = torch.fft.fftfreq(N, d=dx, device=f.device, dtype=f.dtype) * 2 * math.pi
    # The Nyquist mode is zeroed so that the derivative stays real.
    k[N // 2] = 0.0
    shape = [1, 1, 1, 1]
    shape[axis] = N
    dfh = (1j * k).to(fh.dtype).view(shape) * fh
    return torch.fft.ifft(dfh, dim=axis).real


def cfd2d_rhs(w, dx, gamma=GAMMA):
    """Time derivative F(w). w: (B, Nx, Ny, 4)."""
    rho = w[..., 0:1]
    u = w[..., 1:2]
    v = w[..., 2:3]
    p = w[..., 3:4]
    rho_u = rho * u
    rho_v = rho * v
    dux = spectral_deriv(u, 1, dx)
    duy = spectral_deriv(u, 2, dx)
    dvx = spectral_deriv(v, 1, dx)
    dvy = spectral_deriv(v, 2, dx)
    dpx = spectral_deriv(p, 1, dx)
    dpy = spectral_deriv(p, 2, dx)
    rho_c = rho.clamp(min=0.1)
    F_rho = -(spectral_deriv(rho_u, 1, dx) + spectral_deriv(rho_v, 2, dx))
    F_u = -(u * dux + v * duy) - dpx / rho_c
    F_v = -(u * dvx + v * dvy) - dpy / rho_c
    F_p = -gamma * p * (dux + dvy) - (u * dpx + v * dpy)
    return torch.cat([F_rho, F_u, F_v, F_p], dim=-1)


def _spectral_lowpass_2d(f, modes):
    """Keep the lowest `modes` wavenumbers per axis. f: (B, Nx, Ny, C)."""
    B, Nx, Ny, C = f.shape
    ft = torch.fft.fft2(f, dim=(1, 2))
    mask = torch.zeros(Nx, Ny, device=f.device, dtype=f.dtype)
    m = min(modes, Nx // 2)
    mask[:m, :m] = 1.0
    mask[:m, -m:] = 1.0
    mask[-m:, :m] = 1.0
    mask[-m:, -m:] = 1.0
    return torch.fft.ifft2(ft * mask.to(ft.dtype).view(1, Nx, Ny, 1), dim=(1, 2)).real


def make_cfd2d_cn_residual_normspace(Nx=128, dx=None, dt=DT, gamma=GAMMA,
                                     mean=None, std=None, lowpass_modes=16,
                                     normalize=True):
    """Residual for a model that operates on standardised states.

    The states are mapped back to physical units with mean and std (shape (4,)), the residual
    is formed there, low-passed to lowpass_modes and, with normalize, divided by the RMS of
    F(w_k) (clamped below at 1).
    """
    if dx is None:
        dx = 1.0 / Nx
    if mean is not None:
        mean = mean.reshape(1, 1, 1, -1)
        std = std.reshape(1, 1, 1, -1)

    def residual_fn(w_k, w_kp1, forcing=None):
        if mean is not None:
            w_k = w_k * std + mean
            w_kp1 = w_kp1 * std + mean
        f_k = cfd2d_rhs(w_k, dx, gamma)
        f_kp1 = cfd2d_rhs(w_kp1, dx, gamma)
        R = (w_kp1 - w_k) / dt - 0.5 * (f_k + f_kp1)
        if lowpass_modes is not None:
            R = _spectral_lowpass_2d(R, lowpass_modes)
        if normalize:
            scale = f_k.detach().pow(2).mean().sqrt().clamp(min=1.0)
            R = R / scale
        return R

    return residual_fn
