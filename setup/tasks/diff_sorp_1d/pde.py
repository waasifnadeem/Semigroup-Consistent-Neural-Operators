"""Crank-Nicolson residual of the 1D diffusion-sorption equation (PDEBench).

PDE for the solute concentration u on x in [0, 1]:

  du/dt = D / R(u) * d2u/dx2,   R(u) = 1 + (1 - phi)/phi * rho_s * k * n_f * u^(n_f - 1)

with the constants of the PDEBench generator. The boundary conditions are not periodic
(Dirichlet on the left, Cauchy on the right), so the second derivative is a second-order
finite difference with replicate padding. States are channels-last, (B, Nx, 1).
"""
import torch.nn.functional as F

D = 5e-4
PHI = 0.29
RHO_S = 2880.0
K = 3.5e-4
N_F = 0.874
DOMAIN = 1.0
DT = 1.0

# R(u) = 1 + A_RETARD * u^(n_f - 1)
A_RETARD = (1.0 - PHI) / PHI * RHO_S * K * N_F


def d2dx2(u, dx):
    """d2u/dx2 by central differences with replicate padding. u: (B, Nx, C)."""
    x = u.permute(0, 2, 1)
    xp = F.pad(x, (1, 1), mode="replicate")
    d2 = (xp[:, :, 2:] - 2.0 * xp[:, :, 1:-1] + xp[:, :, :-2]) / (dx * dx)
    return d2.permute(0, 2, 1)


def diff_sorp_rhs(u, dx, eps=1e-4):
    """F(u) = D / R(u) * d2u/dx2. u: (B, Nx, 1)."""
    R = 1.0 + A_RETARD * u.clamp(min=eps).pow(N_F - 1.0)
    return D / R * d2dx2(u, dx)


def make_diff_sorp_cn_residual(Nx=1024, dx=None, dt=DT, boundary_mask=64,
                               normalize=True, f_scale=0.2):
    """Return residual_fn(w_k, w_kp1, forcing=None) -> residual of shape (B, Nx, 1).

    R = (w_kp1 - w_k) / dt - (F(w_k) + F(w_kp1)) / 2

    The finite-difference stencil is not valid next to the two boundaries, so the residual is
    set to zero in a band of boundary_mask cells at each end. With normalize the residual is
    divided by the constant f_scale, the typical interior RMS of F on the data. A per-call RMS
    is not used because a nearly flat rollout state has F close to zero.
    """
    if dx is None:
        dx = DOMAIN / (Nx - 1)
    b = int(boundary_mask)

    def residual_fn(w_k, w_kp1, forcing=None):
        f_k = diff_sorp_rhs(w_k, dx)
        f_kp1 = diff_sorp_rhs(w_kp1, dx)
        R = (w_kp1 - w_k) / dt - 0.5 * (f_k + f_kp1)
        if b > 0:
            R = R.clone()
            R[:, :b] = 0.0
            R[:, -b:] = 0.0
        if normalize:
            R = R / f_scale
        return R

    return residual_fn
