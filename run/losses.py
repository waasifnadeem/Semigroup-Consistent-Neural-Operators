"""Consistency losses.

hybrid_anchor_loss
    Fixed-step operators. From several launch states u_a of the same trajectory the model is
    rolled out to a shared data endpoint u_M. The loss is the mean endpoint error over the
    launches, optionally plus the Crank-Nicolson residual of every model step along the
    rollouts.

multi_jump_data_cc_loss
    Step-conditioned operators. From u_0 the endpoint u_M is reached along routes of
    different depth; the route of depth k composes k model calls whose step sizes form a
    random ordered partition of M. The loss is the mean endpoint error over the routes plus a
    spread term on the pairwise disagreement of the route endpoints.

Both losses work on states of any rank; all means run over every dimension.
"""
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def apply_operator(model: nn.Module, state: torch.Tensor, delta_steps,
                   forcing: torch.Tensor = None) -> torch.Tensor:
    """One model call: state -> model(state, delta_steps, forcing)."""
    return model(state, delta_steps=delta_steps, forcing=forcing)


def apply_operator_checkpointed(model: nn.Module, state: torch.Tensor, delta_steps,
                                forcing: torch.Tensor = None) -> torch.Tensor:
    """One model call with activation checkpointing.

    The consistency losses compose many forward passes before one backward pass.
    Checkpointing recomputes activations in the backward pass and lowers the peak memory of
    the forward pass.
    """
    if not torch.is_grad_enabled():
        return apply_operator(model, state, delta_steps, forcing=forcing)
    if forcing is None:
        return checkpoint(
            lambda s: model(s, delta_steps=delta_steps),
            state,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    return checkpoint(
        lambda s, f: model(s, delta_steps=delta_steps, forcing=f),
        state, forcing,
        use_reentrant=False,
        preserve_rng_state=False,
    )


def sample_partition(M: int, J: int) -> list:
    """Random ordered partition of M into J positive integers.

    J - 1 cut points are drawn from {1, ..., M-1} without replacement and sorted; the parts
    are the consecutive differences. J > M is clamped to M.
    """
    if J < 2:
        raise ValueError(f"J must be >= 2, got {J}")
    if J > M:
        warnings.warn(
            f"J={J} > M={M}: impossible to partition M into J parts all >= 1; "
            f"clamping J to {M}.",
            stacklevel=3,
        )
        J = M
    if J == M:
        return [1] * M

    cuts = sorted(
        np.random.choice(range(1, M), size=J - 1, replace=False).tolist()
    )
    parts = (
        [cuts[0]]
        + [cuts[i] - cuts[i - 1] for i in range(1, J - 1)]
        + [M - cuts[-1]]
    )
    assert sum(parts) == M and all(p >= 1 for p in parts)
    return parts


def max_spread_consistency_loss(predicted_endpoints: list, mode: str = "softmax",
                                temperature: float = 1.0) -> torch.Tensor:
    """Pairwise disagreement between endpoints that should coincide.

    The distance of a pair is the mean squared difference over all dimensions.

    mode: "hardmax"        maximum over the pairs
          "softmax"        temperature * logsumexp(distances / temperature)
          "mean_pairwise"  mean over the pairs
    """
    P = len(predicted_endpoints)
    if P < 2:
        return predicted_endpoints[0].new_zeros(()).requires_grad_(
            predicted_endpoints[0].requires_grad
        )

    pairs = [
        (predicted_endpoints[i] - predicted_endpoints[j]).pow(2).mean()
        for i in range(P)
        for j in range(i + 1, P)
    ]
    dists = torch.stack(pairs)

    if mode == "hardmax":
        return dists.max()
    elif mode == "softmax":
        return temperature * torch.logsumexp(dists / temperature, dim=0)
    elif mode == "mean_pairwise":
        return dists.mean()
    else:
        raise ValueError(f"Unknown spread mode: '{mode}'.  "
                         f"Choose from: hardmax, softmax, mean_pairwise.")


def hybrid_anchor_loss(
    step_fn,
    pde_residual_fn,
    train_trajs: torch.Tensor,
    horizon_M: int = 8,
    batch_size: int = 64,
    k_fraction: float = 0.1,
    n_starts: int = None,
    lambda_endpoint: float = 1.0,
    lambda_phys: float = 0.5,
    lambda_spread: float = 0.1,
    spread_mode: str = "softmax",
    temperature: float = 1.0,
    forcing_bank: torch.Tensor = None,
    detach_seam: bool = True,
    substeps: int = 1,
    min_start: int = 0,
) -> torch.Tensor:
    """Multi-launch endpoint anchor with an optional residual on the rollout steps.

    For each launch index a in the launch set:
      1. start from the data state u_a,
      2. apply the model (M - a) * substeps times,
      3. add the endpoint error ||prediction - u_M||^2,
      4. if lambda_phys > 0, add the mean squared residual of every model step.

    Args:
        step_fn:         (state, forcing) -> state, one model step.
        pde_residual_fn: (u_k, u_kp1, forcing=None) -> residual tensor (not squared).
        train_trajs:     (n_train, T + 1, ...) trajectories on the training device.
        horizon_M:       index of the endpoint; clamped to T.
        batch_size:      trajectories sampled per call.
        k_fraction:      fraction of {1, ..., M-1} used as extra launches when n_starts is
                         None.
        n_starts:        size of the launch set including the first frame; 1 gives a single
                         launch.
        lambda_endpoint: weight of the endpoint error.
        lambda_phys:     weight of the residual term.
        lambda_spread:   weight of the pairwise spread of the predicted endpoints.
        spread_mode, temperature: passed to max_spread_consistency_loss.
        forcing_bank:    (n_train, ...) per-trajectory forcing, or None.
        detach_seam:     detach the state before each model step, so that gradients flow
                         through one step only.
        substeps:        model calls per data snapshot. The residual is evaluated at every
                         call; the endpoint is compared at the data index.
        min_start:       lowest launch frame.
    """
    n_train = train_trajs.shape[0]
    T = train_trajs.shape[1] - 1
    device = train_trajs.device
    dtype = train_trajs.dtype

    horizon_M = min(horizon_M, T)

    # Launch indices are shared by the batch: the lowest frame plus k indices drawn without
    # replacement from the frames between it and the endpoint.
    if n_starts is not None:
        k = max(0, int(n_starts) - 1)
    else:
        k = max(1, int(np.ceil(k_fraction * horizon_M)))
    k = min(k, max(horizon_M - 1, 1))

    lo = max(0, int(min_start))
    lo = min(lo, max(horizon_M - 1, 0))
    if k > 0 and horizon_M - lo > 1:
        restart_indices = sorted(
            np.random.choice(
                range(lo + 1, horizon_M),
                size=min(k, horizon_M - lo - 1), replace=False
            ).tolist()
        )
    else:
        restart_indices = []
    all_starts = [lo] + restart_indices

    traj_idx = torch.randint(0, n_train, (batch_size,), device=device)
    f_batch = forcing_bank[traj_idx] if forcing_bank is not None else None
    u_M = train_trajs[traj_idx, horizon_M].detach()

    ep_total = torch.tensor(0.0, device=device, dtype=dtype)
    phy_total = torch.tensor(0.0, device=device, dtype=dtype)
    predicted_endpoints: list = []

    for a_i in all_starts:
        steps = horizon_M - a_i
        n_calls = steps * substeps
        u_cur = train_trajs[traj_idx, a_i].detach()
        phy_accum = torch.tensor(0.0, device=device, dtype=dtype)

        for _ in range(n_calls):
            u_in = u_cur.detach() if detach_seam else u_cur
            u_nxt = step_fn(u_in, f_batch)

            if lambda_phys > 0.0:
                try:
                    R = pde_residual_fn(u_in, u_nxt, forcing=f_batch)
                except TypeError:
                    R = pde_residual_fn(u_in, u_nxt)
                phy_accum = phy_accum + R.pow(2).mean() / n_calls

            u_cur = u_nxt

        predicted_endpoints.append(u_cur)
        ep_total = ep_total + (u_cur - u_M).pow(2).mean()
        phy_total = phy_total + phy_accum

    n = len(all_starts)
    loss = (lambda_endpoint * ep_total + lambda_phys * phy_total) / max(n, 1)

    if lambda_spread > 0.0 and len(predicted_endpoints) >= 2:
        spread = max_spread_consistency_loss(
            predicted_endpoints, mode=spread_mode, temperature=temperature
        )
        loss = loss + lambda_spread * spread

    return loss


def multi_jump_data_cc_loss(
    model: nn.Module,
    u0: torch.Tensor,
    u_target: torch.Tensor,
    horizon_M: int,
    J: int = 4,
    forcing: torch.Tensor = None,
    step_conditioned: bool = True,
    lambda_spread: float = 0.1,
    spread_mode: str = "softmax",
    temperature: float = 1.0,
) -> torch.Tensor:
    """Multi-jump data anchor for step-conditioned operators.

    One route per depth 2, 3, ..., min(J + 1, horizon_M). The route of depth k draws a random
    ordered partition (d_1, ..., d_k) of horizon_M and composes
    u0 -> model(., d_1) -> ... -> model(., d_k).

        loss = mean_k ||endpoint_k - u_target||^2 + lambda_spread * spread(endpoints)

    u0 and u_target are detached; gradients flow through the whole composition of a route.

    Args:
        model:            called as model(u, delta_steps=d, forcing=forcing).
        u0:               (B, ...) launch states from data.
        u_target:         (B, ...) data states horizon_M snapshots later.
        horizon_M:        every partition sums to horizon_M.
        J:                number of routes.
        forcing:          (B, ...) per-trajectory forcing, or None.
        step_conditioned: if False only the depth-2 route is used.
        lambda_spread:    weight of the spread term.
        spread_mode, temperature: passed to max_spread_consistency_loss.
    """
    device = u0.device
    dtype = u0.dtype
    zero = torch.tensor(0.0, device=device, dtype=dtype)

    if horizon_M < 2:
        return zero

    u0_det = u0.detach()
    u_tgt = u_target.detach()

    max_depth = min(J + 1, horizon_M)
    depths = list(range(2, max_depth + 1))

    if not step_conditioned:
        depths = [2]

    endpoints = []
    total_mse = zero.clone()

    for depth in depths:
        parts = sample_partition(horizon_M, depth)
        u = u0_det
        for dj in parts:
            u = apply_operator_checkpointed(model, u, dj, forcing=forcing)
        endpoints.append(u)
        total_mse = total_mse + (u - u_tgt).pow(2).mean()

    n = len(depths)
    total_mse = total_mse / n

    spread = zero
    if lambda_spread > 0.0 and n >= 2:
        spread = max_spread_consistency_loss(
            endpoints, mode=spread_mode, temperature=temperature
        )

    return total_mse + lambda_spread * spread
