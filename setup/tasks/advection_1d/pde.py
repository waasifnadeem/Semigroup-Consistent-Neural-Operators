"""Crank-Nicolson residual of the 1D linear advection equation.

PDE: u_t + beta u_x = 0 with periodic boundary conditions.

  R = (u_{k+1} - u_k) / dt + beta * d/dx[(u_k + u_{k+1}) / 2]

The derivative is spectral. States are channels-last, (B, Nx, 1).
"""
import torch


def _spectral_deriv(u, L=1.0):
    """du/dx by spectral differentiation (periodic). u: (B, Nx, C)."""
    B, Nx, C = u.shape
    k = torch.fft.rfftfreq(Nx, d=L / Nx, device=u.device, dtype=u.dtype) * 2.0 * torch.pi
    uh = torch.fft.rfft(u, dim=1)
    duh = 1j * k.view(1, -1, 1) * uh
    return torch.fft.irfft(duh, n=Nx, dim=1)


def make_advection_cn_residual(Nx=1024, dt=0.01, beta=0.1, L=1.0, normalize=True):
    """Return residual_fn(u_k, u_kp1, forcing=None) -> residual of shape (B, Nx, 1).

    With normalize the residual is divided by the RMS of beta * du_k/dx, which makes the
    loss dimensionless.
    """
    def residual_fn(u_k, u_kp1, forcing=None):
        time_deriv = (u_kp1 - u_k) / dt
        avg_u = 0.5 * (u_k + u_kp1)
        spatial = beta * _spectral_deriv(avg_u, L=L)
        R = time_deriv + spatial
        if normalize:
            rhs_k = beta * _spectral_deriv(u_k.detach(), L=L)
            scale = rhs_k.pow(2).mean().sqrt().clamp(min=1e-8)
            R = R / scale
        return R

    return residual_fn
