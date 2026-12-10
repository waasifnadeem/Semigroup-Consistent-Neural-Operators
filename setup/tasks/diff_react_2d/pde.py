"""Crank-Nicolson residual of the 2D FitzHugh-Nagumo system (PDEBench diffusion-reaction).

With no-flux boundary conditions on [-1, 1]^2 and the constants of the PDEBench generator:

  du/dt = Du lap(u) + (u - u^3 - k - v)
  dv/dt = Dv lap(v) + (u - v)

  R = (w_{k+1} - w_k) / dt - (F(w_{k+1}) + F(w_k)) / 2

The Laplacian is the 5-point stencil with replicate padding and the snapshot spacing is
dt = 5 / 100. States are channels-last, (B, Nx, Ny, 2), with channel 0 = u and 1 = v.
"""
import torch
import torch.nn.functional as F

DU = 1e-3
DV = 5e-3
K = 5e-3
DOMAIN = 2.0
NT_T = 5.0
NT = 101


def laplacian_neumann(field, dx):
    """5-point Laplacian with replicate padding. field: (B, Nx, Ny, C)."""
    B, Nx, Ny, C = field.shape
    x = field.permute(0, 3, 1, 2)
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    lap = (xp[:, :, :-2, 1:-1] + xp[:, :, 2:, 1:-1]
           + xp[:, :, 1:-1, :-2] + xp[:, :, 1:-1, 2:]
           - 4.0 * x) / (dx * dx)
    return lap.permute(0, 2, 3, 1)


def fhn_rhs(w, dx, Du=DU, Dv=DV, k=K):
    """Time derivative F(w). w: (B, Nx, Ny, 2)."""
    u = w[..., 0:1]
    v = w[..., 1:2]
    lap = laplacian_neumann(w, dx)
    react_u = u - u.pow(3) - k - v
    react_v = u - v
    u_t = Du * lap[..., 0:1] + react_u
    v_t = Dv * lap[..., 1:2] + react_v
    return torch.cat([u_t, v_t], dim=-1)


def spectral_lowpass(field, modes):
    """Keep the lowest `modes` wavenumbers per axis. field: (B, Nx, Ny, C)."""
    B, Nx, Ny, C = field.shape
    ft = torch.fft.rfft2(field, dim=(1, 2))
    Ny_ft = ft.shape[2]
    mx = min(modes, Nx // 2)
    my = min(modes, Ny_ft)
    mask = torch.zeros(Nx, Ny_ft, device=field.device, dtype=field.dtype)
    mask[:mx, :my] = 1.0
    mask[-mx:, :my] = 1.0
    ft = ft * mask.to(ft.dtype).view(1, Nx, Ny_ft, 1)
    return torch.fft.irfft2(ft, s=(Nx, Ny), dim=(1, 2))


def make_fhn_cn_residual(Nx=128, dx=None, dt=None, Du=DU, Dv=DV, k=K,
                         lowpass_modes=None):
    """Return residual_fn(w_k, w_kp1, forcing=None) -> residual of shape (B, Nx, Ny, 2).

    With lowpass_modes the residual is low-passed to that band. The diffusion term amplifies
    prediction error at wavenumber k by a factor of order (k / dx)^2, so without the filter
    the residual is dominated by scales that a band-limited operator does not represent.
    """
    if dx is None:
        dx = DOMAIN / Nx
    if dt is None:
        dt = NT_T / (NT - 1)

    def residual_fn(w_k, w_kp1, forcing=None):
        f_k = fhn_rhs(w_k, dx, Du, Dv, k)
        f_kp1 = fhn_rhs(w_kp1, dx, Du, Dv, k)
        R = (w_kp1 - w_k) / dt - 0.5 * (f_kp1 + f_k)
        if lowpass_modes is not None:
            R = spectral_lowpass(R, lowpass_modes)
        return R

    return residual_fn
