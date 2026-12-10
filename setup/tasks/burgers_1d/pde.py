"""Crank-Nicolson residual of the 1D viscous Burgers equation.

PDE: u_t + u u_x = nu u_xx with periodic boundary conditions, so F(u) = -u u_x + nu u_xx and

  R = (u_{k+1} - u_k) / dt - (F(u_k) + F(u_{k+1})) / 2

Derivatives are spectral. At nu = 0.001 the solution has steep fronts on which the spectral
derivative rings, so the residual is low-passed to the band the model resolves. States are
channels-last, (B, Nx, 1).
"""
import torch

NU = 0.001
L = 1.0
DT = 0.01


def _spectral_derivative(u, order, L):
    """d^order u / dx^order along dim 1 (periodic). u: (B, Nx, C)."""
    Nx = u.shape[1]
    k = 2.0 * torch.pi * torch.fft.fftfreq(Nx, d=L / Nx, device=u.device, dtype=u.dtype)
    mult = (1j * k) ** order
    uh = torch.fft.fft(u, dim=1)
    return torch.fft.ifft(uh * mult.view(1, Nx, 1), dim=1).real


def _spectral_lowpass_1d(f, modes):
    Nx = f.shape[1]
    ft = torch.fft.rfft(f, dim=1)
    mask = torch.zeros(ft.shape[1], device=f.device, dtype=f.dtype)
    mask[:min(modes, ft.shape[1])] = 1.0
    return torch.fft.irfft(ft * mask.view(1, -1, 1), n=Nx, dim=1)


def burgers_rhs(u, L=L, nu=NU):
    """F(u) = -u u_x + nu u_xx. u: (B, Nx, 1)."""
    ux = _spectral_derivative(u, 1, L)
    uxx = _spectral_derivative(u, 2, L)
    return -u * ux + nu * uxx


def make_burgers_cn_residual(Nx=1024, dt=DT, nu=NU, L=L, lowpass_modes=32,
                             normalize=True, f_scale=None):
    """Return residual_fn(w_k, w_kp1, forcing=None) -> residual of shape (B, Nx, 1).

    The residual is low-passed to lowpass_modes. With normalize it is divided by f_scale if
    given, otherwise by the RMS of F(w_k).
    """
    def residual_fn(w_k, w_kp1, forcing=None):
        f_k = burgers_rhs(w_k, L, nu)
        f_kp1 = burgers_rhs(w_kp1, L, nu)
        R = (w_kp1 - w_k) / dt - 0.5 * (f_k + f_kp1)
        if lowpass_modes is not None:
            R = _spectral_lowpass_1d(R, lowpass_modes)
        if normalize:
            if f_scale is not None:
                R = R / f_scale
            else:
                scale = f_k.pow(2).mean().sqrt().clamp(min=1e-6)
                R = R / scale
        return R

    return residual_fn
