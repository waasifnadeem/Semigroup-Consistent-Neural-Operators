"""Measured local Lipschitz constants of the learned unit-step operators (assumption A1).

For every (task, backbone, method) checkpoint of one regime and seed, the unit head F is the map
the rollout evaluation applies once per data snapshot: `substeps` fixed-step calls (regime
"hybrid") or one call with delta_steps=1.0 (regime "data"). All norms are Euclidean norms of the
flattened state tensor as the model sees it. Three families of numbers are written:

  sigma1       top singular value of the Jacobian DF(u) at states u on the true test trajectories
               and on the model's own rollout, from tangent and adjoint products only: batched
               Lanczos on J^T J with full reorthogonalization (default), or plain power iteration
               (--solver power), which stalls far below sigma_1 when the spectrum is clustered
  ratios       finite-amplitude secant slopes ||F(a) - F(b)|| / ||a - b||: along the top singular
               direction and along a random band-limited direction (fd_top, fd_band), between the
               rollout state and the true state at the same step (error_amplification), and
               between different test trajectories at the same step (pairs)
  composition  top singular value of the Jacobian of the k-fold composition F^k along a rollout,
               evaluated by the chain rule (k tangent and k adjoint products per iteration, memory
               independent of k), and its k-th root, the effective per-step rate

Every number estimates, from below, the Lipschitz constant of the corresponding map on any convex
set that contains the states used: each sigma1 is ||J v|| for an explicit unit vector v, so it
can exceed the true top singular value only by the rounding error of the single-precision tangent
products (which grows with the depth of a composition). Samples whose state or Jacobian product
is not finite are reported as null and counted in `n_nonfinite`. The relative Ritz residual is
stored next to each sigma1; a solve that stops at its step limit with a residual above --tol is
not converged and its value is to be read as a lower estimate. A small Ritz residual certifies
an eigenpair of J^T J, not that it is the largest one, so the stop is only allowed after
--min-steps Lanczos steps, and an exhausted Krylov space is continued with a fresh random vector.

One process handles one regime and one seed. The checkpoints are those listed by the manifest of
the regime (experiments/fixed_step for "hybrid", experiments/step_conditioned for "data").
Dataset caches are only read: the loaders get a private directory of symbolic links under --out,
so a missing cache is rebuilt there and never next to the source.

Usage:
  python experiments/lipschitz/estimate.py --regime hybrid --seed 1 --out lipschitz
  python experiments/lipschitz/estimate.py --regime data --seed 2 --tasks cfd_1d --backbones fno \
      --methods baseline asg_hybrid --out lipschitz
  python experiments/lipschitz/estimate.py --regime hybrid --tasks advection_1d --backbones fno \
      --methods baseline --check-svd 2 --out lipschitz_check
Options: --ckpt-root (checkpoints as <ckpt-root>/<task>/<backbone>/<method>/best_model.pt)
         --cache-root (folders holding <task>/ dataset caches) --n-traj 16 --batch 16
         --steps (cap on the horizon) --sample-steps --comp-starts --comp-k --comp-n-traj
         --solver-steps 48 --comp-steps 32 --min-steps 8 --tol 1e-5 --device cuda
Output:  <out>/<regime>/seed<seed>/<task>__<backbone>__<method>.json
"""
import argparse
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models import build_fixed_model, build_step_model
from setup import paths
from setup.registry import get_task

REGIME_PACKAGE = {"hybrid": "fixed_step", "data": "step_conditioned"}
FD_EPS = (1e-1, 1e-2, 1e-3)


def flat_norm(x):
    return x.flatten(1).norm(dim=1)


def bview(a, x):
    return a.view(-1, *[1] * (x.dim() - 1))


def unit(x):
    return x / bview(flat_norm(x).clamp_min(1e-30), x)


def unit_head(model, substeps, delta):
    def F(u):
        for _ in range(substeps):
            u = model(u, forcing=None, delta_steps=delta)
        return u
    return F


class Linearization:
    """Tangent (J v) and adjoint (J^T w) products of F, batched over the leading dimension."""

    def __init__(self, F, probe, mode="auto"):
        self.F = F
        self.mode = "double_backward"
        if mode in ("auto", "forward"):
            v = unit(torch.randn_like(probe))
            ref = torch.autograd.functional.jvp(F, probe, v)[1]
            try:
                fwd = torch.func.jvp(F, (probe,), (v,))[1]
                gap = (flat_norm(fwd - ref) / flat_norm(ref).clamp_min(1e-30)).max().item()
                if gap < 1e-3:
                    self.mode = "forward"
            except (RuntimeError, NotImplementedError):
                pass
            if mode == "forward" and self.mode != "forward":
                raise RuntimeError("forward-mode jvp is unavailable or inconsistent for this model")

    def jvp(self, u, v):
        if self.mode == "forward":
            return torch.func.jvp(self.F, (u,), (v,))[1]
        return torch.autograd.functional.jvp(self.F, u, v)[1]

    def vjp(self, u, w):
        return torch.autograd.functional.vjp(self.F, u, w)[1]

    def chain_jvp(self, states, v):
        """D(F^k)(states[0]) v as a unit direction and the log of its norm, k = len(states)."""
        logs = torch.zeros(v.shape[0], device=v.device, dtype=torch.float64)
        for u in states:
            v = self.jvp(u, v)
            n = flat_norm(v)
            logs = logs + n.double().log()
            v = v / bview(n.clamp_min(1e-30), v)
        return v, logs

    def chain_vjp(self, states, w):
        logs = torch.zeros(w.shape[0], device=w.device, dtype=torch.float64)
        for u in reversed(states):
            w = self.vjp(u, w)
            n = flat_norm(w)
            logs = logs + n.double().log()
            w = w / bview(n.clamp_min(1e-30), w)
        return w, logs


def _power_iteration(lin, states, v0, steps, tol, restarts, gen):
    u0 = states[0]
    B = u0.shape[0]
    best = torch.full((B,), -math.inf, device=u0.device, dtype=torch.float64)
    best_v = torch.zeros_like(u0)
    best_rel = torch.full((B,), math.nan, device=u0.device, dtype=torch.float64)
    n_steps = 0
    for r in range(restarts):
        if r == 0 and v0 is not None:
            v = unit(v0)
        else:
            v = unit(torch.randn(u0.shape, generator=gen, device=u0.device, dtype=u0.dtype))
        prev = None
        rel = torch.full((B,), math.nan, device=u0.device, dtype=torch.float64)
        for _ in range(steps):
            n_steps += 1
            Jv, logs = lin.chain_jvp(states, v)
            w, _ = lin.chain_vjp(states, Jv)
            v_used, v = v, w
            if prev is not None:
                rel = (logs - prev).expm1().abs()
                ok = torch.isfinite(rel)
                if not ok.any() or rel[ok].max().item() < tol:
                    break
            elif not torch.isfinite(logs).any():
                break
            prev = logs
        better = torch.isfinite(logs) & (logs > best)
        best = torch.where(better, logs, best)
        best_rel = torch.where(better, rel, best_rel)
        best_v[better] = v_used[better]
    best[torch.isinf(best)] = math.nan
    return best, best_v, best_rel, n_steps


def _lanczos(lin, states, v0, steps, tol, gen, min_steps=8):
    """Symmetric Lanczos with full reorthogonalization on M = J^T J, J = D(F^k)(states[0]).
    M is applied as a unit direction times exp(log scale); the recurrence runs on M / c with a
    per-sample constant c fixed by the first application. The basis is kept orthonormal in
    float64 and only rounded to the model precision when M is applied. The residual test is only
    applied from step `min_steps` on. A sample whose Krylov space is exhausted (beta below the
    rounding level of the model precision) is continued with a random vector orthogonal to the
    basis built so far."""
    u0 = states[0]
    B, shape = u0.shape[0], u0.shape
    N = u0[0].numel()
    steps = min(steps, N)
    min_steps = min(min_steps, steps)
    dev = u0.device
    q = v0 if v0 is not None else torch.randn(shape, generator=gen, device=dev, dtype=u0.dtype)
    q = q.flatten(1).double()
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-300)
    floor = torch.finfo(u0.dtype).eps
    Q = torch.zeros(B, steps, N, device=dev, dtype=torch.float64)
    alpha = torch.zeros(B, steps, device=dev, dtype=torch.float64)
    beta = torch.zeros(B, steps, device=dev, dtype=torch.float64)
    bad = torch.zeros(B, dtype=torch.bool, device=dev)
    ref = None
    for j in range(steps):
        Q[:, j] = q
        Jq, l1 = lin.chain_jvp(states, q.reshape(shape).to(u0.dtype))
        w, l2 = lin.chain_vjp(states, Jq)
        logs = l1 + l2
        if ref is None:
            ref = logs
        w = w.flatten(1).double() * (logs - ref).exp()[:, None]
        bad |= ~torch.isfinite(w).all(1)
        w[bad] = 0.0
        alpha[:, j] = (w * Q[:, j]).sum(1)
        for _ in range(2):
            w = w - torch.einsum("bjn,bj->bn", Q[:, :j + 1], torch.einsum("bjn,bn->bj", Q[:, :j + 1], w))
        beta[:, j] = w.norm(dim=1)
        T = torch.diag_embed(alpha[:, :j + 1])
        if j:
            off = torch.diag_embed(beta[:, :j], offset=1)
            T = T + off + off.transpose(1, 2)
        theta, S = torch.linalg.eigh(T)
        theta, coef = theta[:, -1], S[:, :, -1]
        resid = beta[:, j] * coef[:, -1].abs() / theta.clamp_min(1e-300)
        if j == steps - 1 or bad.all() or (j + 1 >= min_steps and resid[~bad].max().item() < tol):
            break
        spent = beta[:, j] <= floor * theta.abs().clamp_min(1e-300)
        if spent.any():
            r = torch.randn(shape, generator=gen, device=dev, dtype=u0.dtype).flatten(1).double()
            for _ in range(2):
                r = r - torch.einsum("bjn,bj->bn", Q[:, :j + 1], torch.einsum("bjn,bn->bj", Q[:, :j + 1], r))
            w = torch.where(spent[:, None], r, w)
            scale = w.norm(dim=1)
            beta[:, j] = torch.where(spent, torch.zeros_like(scale), scale)
        else:
            scale = beta[:, j]
        q = w / scale.clamp_min(1e-300)[:, None]
    y = unit(torch.einsum("bjn,bj->bn", Q[:, :j + 1], coef).reshape(shape).to(u0.dtype))
    _, log_sigma = lin.chain_jvp(states, y)
    log_sigma[bad | ~torch.isfinite(log_sigma)] = math.nan
    return log_sigma, y, resid, j + 1


def top_singular(lin, states, v0=None, solver="lanczos", steps=48, tol=1e-5, restarts=2, gen=None,
                 batch=16, min_steps=8):
    """log sigma_1 of J = D(F^k)(states[0]) per sample, with k = len(states). Returns (log_sigma,
    unit direction v, convergence indicator, number of J^T J products). log_sigma is log ||J v||
    for the returned v, so it does not exceed the true value beyond the rounding error of the
    tangent products. The indicator is the relative Ritz residual of J^T J (lanczos) or the last
    relative change of ||J v|| (power)."""
    B = states[0].shape[0]
    out = []
    for i in range(0, B, batch):
        sl = slice(i, i + batch)
        sub, v = [s[sl] for s in states], None if v0 is None else v0[sl]
        if solver == "lanczos":
            out.append(_lanczos(lin, sub, v, steps, tol, gen, min_steps))
        else:
            out.append(_power_iteration(lin, sub, v, steps, tol, restarts, gen))
    return (torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out]),
            torch.cat([o[2] for o in out]), max(o[3] for o in out))


@torch.no_grad()
def apply(F, u, batch):
    return torch.cat([F(u[i:i + batch]) for i in range(0, u.shape[0], batch)])


@torch.no_grad()
def rollout(F, u0, n, batch):
    states = [u0]
    for _ in range(n):
        states.append(apply(F, states[-1], batch))
    return states


def band_limited(shape, modes, gen, device, dtype):
    """Unit random direction whose spatial spectrum is confined to wavenumbers |k| <= modes."""
    d = torch.randn(shape, generator=gen, device=device, dtype=dtype)
    dims = tuple(range(1, len(shape) - 1))
    ft = torch.fft.fftn(d, dim=dims)
    for ax in dims:
        k = torch.fft.fftfreq(shape[ax], d=1.0 / shape[ax], device=device).abs()
        keep = (k <= modes).to(ft.real.dtype)
        ft = ft * keep.view(*[-1 if i == ax else 1 for i in range(len(shape))])
    return unit(torch.fft.ifftn(ft, dim=dims).real.to(dtype))


@torch.no_grad()
def secant_gain(F, u, Fu, d, batch):
    """||F(u + eps ||u|| d) - F(u)|| / (eps ||u||) for each eps in FD_EPS, d a unit direction."""
    scale = flat_norm(u)
    out = {}
    for eps in FD_EPS:
        h = bview(eps * scale, u) * d
        out[f"{eps:g}"] = flat_norm(apply(F, u + h, batch) - Fu) / flat_norm(h).clamp_min(1e-30)
    return out


@torch.no_grad()
def pair_ratios(u, Fu):
    """Secant slopes between all pairs of distinct samples, non-finite samples excluded."""
    ok = torch.isfinite(u.flatten(1)).all(1) & torch.isfinite(Fu.flatten(1)).all(1)
    a, b = u[ok].flatten(1).double(), Fu[ok].flatten(1).double()
    if a.shape[0] < 2:
        return torch.zeros(0, dtype=torch.float64)
    i, j = torch.triu_indices(a.shape[0], a.shape[0], offset=1, device=a.device)
    return (b[i] - b[j]).norm(dim=1) / (a[i] - a[j]).norm(dim=1).clamp_min(1e-30)


def full_jacobian_sigma1(F, u):
    """sigma_1 of the dense Jacobian of F at one state u (leading batch dimension of 1)."""
    J = torch.autograd.functional.jacobian(F, u, vectorize=True)
    J = J.reshape(u.numel(), u.numel()).double()
    return torch.linalg.svdvals(J)[0].item()


def tolist(x):
    return [v if math.isfinite(v) else None for v in x.detach().double().flatten().tolist()]


def finite(values):
    return [v for v in values if v is not None and math.isfinite(v)]


def median(values):
    v = sorted(finite(values))
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])


def vmax(values):
    v = finite(values)
    return max(v) if v else None


def log10_geometric_sum(log_l, k):
    """log10 of Lambda_k(L) = sum_{j<k} L^j, given log L."""
    if abs(log_l) < 1e-12:
        return math.log10(k)
    if log_l > 0:
        return (k * log_l + math.log1p(-math.exp(-k * log_l)) - math.log(math.expm1(log_l))) / math.log(10)
    return math.log10(math.expm1(k * log_l) / math.expm1(log_l))


def log10_lambda_tilde(ks, log_lip, horizon):
    """log10 of sum_{i<horizon} Lip(F^i) with log Lip(F^i) interpolated linearly in i between the
    sampled compositions (Lip(F^0) = 1). Stops at the last sampled k that has a finite value."""
    pts = [(0, 0.0)] + [(k, l) for k, l in zip(ks, log_lip) if l is not None and math.isfinite(l)]
    terms = []
    for (k0, l0), (k1, l1) in zip(pts[:-1], pts[1:]):
        for i in range(k0, min(k1, horizon)):
            terms.append(l0 + (l1 - l0) * (i - k0) / (k1 - k0))
    if not terms:
        return None, 0
    m = max(terms)
    return (m + math.log(sum(math.exp(t - m) for t in terms))) / math.log(10), len(terms)


def load_test(spec, task, h5, n_steps, a, link_dir):
    """Test trajectories exactly as the rollout evaluation loads them, on the CPU, with the
    dataset cache exposed through symbolic links so that the loader cannot write next to it."""
    kw = dict(n_train=spec.data_cfg["n_train"], n_test=spec.data_cfg["n_test"],
              t_train=spec.data_cfg["t_train"], t_test=n_steps, device="cpu")
    if h5 and n_steps > 100:
        kw["h5_path"] = h5
        source = os.path.basename(h5)
    else:
        roots = a.cache_root
        os.makedirs(link_dir, exist_ok=True)
        source = None
        for root in roots:
            d = os.path.join(root, task)
            files = sorted(f for f in os.listdir(d) if f.endswith(".npz")) if os.path.isdir(d) else []
            if files:
                for f in files:
                    os.symlink(os.path.abspath(os.path.join(d, f)), os.path.join(link_dir, f))
                source = os.path.join(os.path.basename(os.path.abspath(root)), task)
                break
        kw["cache_dir"] = link_dir
    _, test, _ = spec.data_loader(**kw)
    if "cache_dir" in kw:
        built = [f for f in os.listdir(link_dir) if not os.path.islink(os.path.join(link_dir, f))]
        if built:
            print(f"  note: no cache for {task} at {n_steps} steps under {source}; "
                  f"rebuilt from the raw file and discarded", flush=True)
    return test, source


def build_model(spec, entry, regime, device):
    cfg = dict(entry["cfg"], state_channels=entry["channels"])
    build = build_fixed_model if regime == "hybrid" else build_step_model
    return build(spec.dim, entry["backbone"], cfg, device)


def state_record(lin, F, name, n, u, a, gen):
    """sigma_1 and the directional secant gains at one batch of states."""
    ok = torch.isfinite(u.flatten(1)).all(1)
    rec = dict(set=name, step=n, n_nonfinite_states=int((~ok).sum()))
    if not ok.any():
        rec.update(sigma1=[None] * u.shape[0], n_nonfinite=u.shape[0])
        return rec, None
    logs, v, rel, n_iter = top_singular(lin, [u], None, a.solver, a.solver_steps, a.tol, a.restarts,
                                        gen, a.batch, a.min_steps)
    Fu = apply(F, u, a.batch)
    d = band_limited(u.shape, a.band_modes, gen, u.device, u.dtype)
    sigma = logs.exp()
    rec.update(sigma1=tolist(sigma), residual=tolist(rel), solver_steps=n_iter,
               n_nonfinite=int((~torch.isfinite(sigma)).sum()),
               fd_top={k: tolist(x) for k, x in secant_gain(F, u, Fu, v, a.batch).items()},
               fd_band={k: tolist(x) for k, x in secant_gain(F, u, Fu, d, a.batch).items()})
    return rec, Fu


def composition_record(lin, states, start, ks, a, gen):
    """sigma_1 of D(F^k) at states[0] for each k in ks, warm-started from the previous k."""
    rows, v = [], None
    for k in ks:
        sub = states[:k]
        ok = torch.stack([torch.isfinite(s.flatten(1)).all(1) for s in states[:k + 1]]).all(0)
        if not ok.any():
            rows.append(dict(k=k, log_sigma1=[None] * ok.numel(), rate=[None] * ok.numel(),
                             n_nonfinite=ok.numel()))
            continue
        t0 = time.time()
        logs, v_new, rel, n_iter = top_singular(
            lin, sub, v, a.solver, a.solver_steps if v is None else a.comp_steps, a.tol,
            a.restarts if v is None else 1, gen, a.comp_batch, a.min_steps)
        logs = torch.where(ok, logs, torch.full_like(logs, math.nan))
        good = torch.isfinite(logs)
        if v is None:
            v = v_new
        else:
            v[good] = v_new[good]
        rows.append(dict(k=k, log_sigma1=tolist(logs), rate=tolist((logs / k).exp()),
                         residual=tolist(rel), solver_steps=n_iter,
                         n_nonfinite=int((~good).sum()), seconds=round(time.time() - t0, 2)))
    return dict(start=start, rows=rows)


def summarize(res, horizon):
    """Aggregates used by make_table.py; every entry is derived from the raw fields."""
    s = {}
    for name in ("true", "rollout"):
        for tag, keep in (("", lambda n: True), ("_excl_step0", lambda n: n > 0)):
            vals = [x for r in res["states"] if r["set"] == name and keep(r["step"]) for x in r["sigma1"]]
            s[f"sigma1_{name}_max{tag}"] = vmax(vals)
            s[f"sigma1_{name}_median{tag}"] = median(vals)
            s[f"sigma1_{name}_n{tag}"] = len(finite(vals))
            s[f"sigma1_{name}_nonfinite{tag}"] = len(vals) - len(finite(vals))
            s[f"sigma1_{name}_residual_max{tag}"] = vmax(
                [x for r in res["states"] if r["set"] == name and keep(r["step"])
                 for x in r.get("residual", [])])
    for key in ("fd_top", "fd_band"):
        for eps in (f"{e:g}" for e in FD_EPS):
            s[f"{key}_max_eps{eps}"] = vmax([x for r in res["states"] if key in r for x in r[key][eps]])
    amp = [x for row in res["error_amplification"]["ratio"][1:] for x in row]
    s["error_amplification_max"] = vmax(amp)
    s["error_amplification_median"] = median(amp)
    s["error_amplification_nonfinite"] = len(amp) - len(finite(amp))
    s["pairs_max"] = vmax([x for r in res["pairs"] for x in r["ratio"]])
    s["first_nonfinite_rollout_step"] = res["rollout"]["first_nonfinite_step"]
    for comp in res["composition"]:
        tag = f"comp_start{comp['start']}"
        ks = [r["k"] for r in comp["rows"]]
        log_lip = [vmax(r["log_sigma1"]) for r in comp["rows"]]
        usable = [(k, l) for k, l in zip(ks, log_lip) if l is not None]
        if not usable:
            s[f"{tag}_k"] = None
            continue
        k, l = usable[-1]
        row = comp["rows"][ks.index(k)]
        s[f"{tag}_k"] = k
        s[f"{tag}_k_requested"] = ks[-1]
        s[f"{tag}_log_sigma1_max"] = l
        s[f"{tag}_rate_max"] = math.exp(l / k)
        s[f"{tag}_rate_median"] = median(row["rate"])
        s[f"{tag}_nonfinite"] = row["n_nonfinite"]
        s[f"{tag}_residual_max"] = vmax(row["residual"])
        s[f"{tag}_residual_max_all_k"] = vmax([x for r in comp["rows"] if r["k"] <= k
                                               for x in r.get("residual", [])])
        s[f"{tag}_n_traj"] = len(row["log_sigma1"])
        lt, n_terms = log10_lambda_tilde(ks, log_lip, ks[-1])
        s[f"{tag}_log10_lambda_tilde"] = lt
        s[f"{tag}_lambda_tilde_terms"] = n_terms
    s["horizon"] = horizon
    for tag in ("", "_excl_step0"):
        l_hat = vmax([s[f"sigma1_true_max{tag}"], s[f"sigma1_rollout_max{tag}"]])
        s[f"L_hat{tag}"] = l_hat
        s[f"log10_lambda_plugin{tag}"] = log10_geometric_sum(math.log(l_hat), horizon) if l_hat else None
    return s


def run_entry(entry, spec, test, source, regime, a, out_path):
    t_start = time.time()
    device = a.device
    gen = torch.Generator(device=device).manual_seed(a.rng_seed)
    model = build_model(spec, entry, regime, device)
    sd = torch.load(entry["ckpt"], map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    keys = model.load_state_dict(sd, strict=False)
    if keys.missing_keys or keys.unexpected_keys:
        print(f"  WARNING: missing={keys.missing_keys} unexpected={keys.unexpected_keys}", flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    substeps = entry.get("substeps", 1)
    F = unit_head(model, substeps, None if regime == "hybrid" else 1.0)

    horizon = min(entry["max_steps"], test.shape[1] - 1, a.steps or 10 ** 9)
    true = test[:a.n_traj, :horizon + 1].to(device)
    B = true.shape[0]
    lin = Linearization(F, true[:1, 0], a.jvp_mode)
    roll = rollout(F, true[:, 0], horizon, a.batch)
    finite_step = torch.stack([torch.isfinite(s.flatten(1)).all(1) for s in roll])
    first_bad = [int((~finite_step[:, b]).nonzero()[0]) if (~finite_step[:, b]).any() else None
                 for b in range(B)]
    rel_err = torch.stack([flat_norm(roll[n] - true[:, n]) / flat_norm(true[:, n]).clamp_min(1e-30)
                           for n in range(horizon + 1)])
    res = dict(
        regime=regime, seed=a.seed, task=entry["task"], backbone=entry["backbone"],
        method=entry["method"], checkpoint=os.path.relpath(entry["ckpt"], a.ckpt_root or paths.OUT_ROOT), cfg=entry["cfg"],
        substeps=substeps, delta_steps=None if regime == "hybrid" else 1.0, horizon=horizon,
        n_traj=B, state_shape=list(true.shape[2:]), dtype=str(true.dtype), data_source=source,
        jvp_mode=lin.mode, missing_keys=list(keys.missing_keys),
        unexpected_keys=list(keys.unexpected_keys),
        settings=dict(solver=a.solver, solver_steps=a.solver_steps, comp_steps=a.comp_steps,
                      min_steps=a.min_steps, tol=a.tol,
                      restarts=a.restarts, comp_n_traj=a.comp_n_traj,
                      band_modes=a.band_modes, batch=a.batch, comp_batch=a.comp_batch,
                      rng_seed=a.rng_seed, fd_eps=list(FD_EPS)),
        rollout=dict(first_nonfinite_step=first_bad, rel_l2=[tolist(r) for r in rel_err]),
    )

    v = unit(torch.randn(true[:, 0].shape, generator=gen, device=device, dtype=true.dtype))
    w = unit(torch.randn(true[:, 0].shape, generator=gen, device=device, dtype=true.dtype))
    jv = lin.jvp(true[:, 0], v)
    lhs = (jv * w).flatten(1).sum(1)
    rhs = (v * lin.vjp(true[:, 0], w)).flatten(1).sum(1)
    res["adjoint_test_rel_gap"] = tolist((lhs - rhs).abs() / flat_norm(jv).clamp_min(1e-30))

    steps = sorted({n if n >= 0 else horizon + n for n in a.sample_steps
                    if -horizon <= n < horizon})
    res["sample_steps"] = steps
    res["states"], res["pairs"] = [], []
    for n in steps:
        rec, Fu = state_record(lin, F, "true", n, true[:, n], a, gen)
        res["states"].append(rec)
        res["pairs"].append(dict(step=n, ratio=tolist(pair_ratios(true[:, n], Fu))))
        if n > 0:
            res["states"].append(state_record(lin, F, "rollout", n, roll[n], a, gen)[0])

    ratio, gap = [[None] * B], [[0.0] * B]
    for n in range(1, horizon):
        den = flat_norm(roll[n] - true[:, n])
        num = flat_norm(roll[n + 1] - apply(F, true[:, n], a.batch))
        r = torch.where(den > 0, num / den, torch.full_like(den, math.nan))
        ratio.append(tolist(r))
        gap.append(tolist(den))
    res["error_amplification"] = dict(
        definition="ratio[n][b] = ||F(roll_n) - F(true_n)|| / ||roll_n - true_n||, n = 0..horizon-1",
        ratio=ratio, distance=gap)

    res["composition"] = []
    for start in a.comp_starts:
        if not 0 <= start < horizon:
            continue
        k_max = horizon - start
        ks = sorted({k for k in a.comp_k if 1 <= k < k_max} | {k_max})
        if a.comp_max_k and k_max > a.comp_max_k:
            ks = sorted({k for k in ks if k <= a.comp_max_k} | {a.comp_max_k})
        states = roll if start == 0 else rollout(F, true[:, start], k_max, a.batch)
        states = [x[:a.comp_n_traj or B] for x in states]
        comp = composition_record(lin, states, start, ks, a, gen)
        comp["k_max_available"] = k_max
        comp["capped"] = bool(a.comp_max_k and k_max > a.comp_max_k)
        res["composition"].append(comp)

    if a.check_svd:
        checks = []
        for b in range(min(a.check_svd, B)):
            u = true[b:b + 1, steps[len(steps) // 2]]
            ref = full_jacobian_sigma1(F, u)
            est = top_singular(lin, [u], None, a.solver, a.solver_steps, a.tol, a.restarts, gen,
                               min_steps=a.min_steps)[0]
            k = min(4, horizon)
            chain = rollout(F, true[b:b + 1, 0], k, 1)

            def Fk(x):
                for _ in range(k):
                    x = F(x)
                return x
            ref_k = full_jacobian_sigma1(Fk, chain[0])
            est_k = top_singular(lin, chain[:k], None, a.solver, a.solver_steps, a.tol, a.restarts, gen,
                                 min_steps=a.min_steps)[0]
            checks.append(dict(sample=b, step=steps[len(steps) // 2], svd_sigma1=ref,
                               estimate_sigma1=est.exp().item(), k=k, svd_sigma1_comp=ref_k,
                               estimate_sigma1_comp=est_k.exp().item()))
        res["svd_check"] = checks

    res["summary"] = summarize(res, horizon)
    res["seconds"] = round(time.time() - t_start, 1)
    if device.startswith("cuda"):
        res["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        torch.cuda.reset_peak_memory_stats()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + ".tmp", "w") as f:
        json.dump(res, f, allow_nan=False)
    os.replace(out_path + ".tmp", out_path)
    s = res["summary"]

    def fmt(x):
        return "nan" if x is None else f"{x:.4g}"
    print(f"  {entry['task']}/{entry['backbone']}/{entry['method']}: "
          f"sigma1 true max={fmt(s['sigma1_true_max'])} med={fmt(s['sigma1_true_median'])} "
          f"rollout max={fmt(s['sigma1_rollout_max'])} amp max={fmt(s['error_amplification_max'])} "
          f"rate(k={s.get('comp_start0_k')})={fmt(s.get('comp_start0_rate_max'))} "
          f"jvp={lin.mode} {res['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", required=True, choices=sorted(REGIME_PACKAGE))
    ap.add_argument("--seed", type=int, default=1, help="seed of the checkpoints")
    ap.add_argument("--ckpt-root", default=None,
                    help="read checkpoints from <ckpt-root>/<task>/<backbone>/<method>/ instead of the "
                         "folders recipe.py trains into")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--backbones", nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=["baseline", "asg_hybrid", "asg_finetuned"])
    ap.add_argument("--cache-root", nargs="+", default=[paths.CACHE_ROOT],
                    help="folders searched in order for <task>/*.npz dataset caches (default: ASG_CACHE_ROOT)")
    ap.add_argument("--dr-h5-200", default=None,
                    help="file with 200-step diff_react_2d trajectories; without it diff_react_2d uses 100 steps")
    ap.add_argument("--steps", type=int, default=None, help="cap on the rollout horizon (default: manifest max_steps)")
    ap.add_argument("--n-traj", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--comp-batch", type=int, default=16)
    ap.add_argument("--sample-steps", type=int, nargs="+", default=[0, 1, 5, 10, 25, 50, 100, 150, -1],
                    help="steps n at which DF(u_n) is measured; negative values count from the horizon")
    ap.add_argument("--comp-starts", type=int, nargs="+", default=[0],
                    help="true-trajectory steps from which the k-fold composition is started")
    ap.add_argument("--comp-k", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--comp-n-traj", type=int, default=None,
                    help="trajectories used for the compositions (default: all of --n-traj)")
    ap.add_argument("--comp-max-k", type=int, default=None, help="cap on k; the cap is recorded")
    ap.add_argument("--solver", default="lanczos", choices=["lanczos", "power"])
    ap.add_argument("--solver-steps", type=int, default=48, help="maximum number of J^T J products per state")
    ap.add_argument("--comp-steps", type=int, default=32,
                    help="maximum number of J^T J products per composition after the first k (warm-started)")
    ap.add_argument("--min-steps", type=int, default=8,
                    help="Lanczos steps before the residual test may stop a solve")
    ap.add_argument("--restarts", type=int, default=2, help="random restarts (power solver only)")
    ap.add_argument("--tol", type=float, default=1e-5,
                    help="stopping tolerance: relative Ritz residual of J^T J (lanczos)")
    ap.add_argument("--band-modes", type=int, default=16)
    ap.add_argument("--jvp-mode", default="auto", choices=["auto", "forward", "double_backward"])
    ap.add_argument("--check-svd", type=int, default=0,
                    help="compare against a dense Jacobian SVD on this many states (small states only)")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    manifest = importlib.import_module(f"experiments.{REGIME_PACKAGE[a.regime]}.manifest")
    entries = []
    for e in manifest.build_manifest(a.seed, a.ckpt_root, a.dr_h5_200):
        if e["method"] not in a.methods or (a.tasks and e["task"] not in a.tasks) \
                or (a.backbones and e["backbone"] not in a.backbones):
            continue
        e["ckpt"] = e["best"]
        entries.append(e)
    print(f"[{a.regime} seed{a.seed}] {len(entries)} checkpoints", flush=True)

    out_dir = os.path.join(a.out, a.regime, f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    for task in dict.fromkeys(e["task"] for e in entries):
        pending = []
        for e in entries:
            path = os.path.join(out_dir, f"{task}__{e['backbone']}__{e['method']}.json")
            if e["task"] == task and (a.overwrite or not os.path.isfile(path)):
                pending.append((e, path))
        if not pending:
            print(f"[{task}] all outputs present, skipping", flush=True)
            continue
        spec = get_task(task)
        n_steps = min(manifest.max_steps(task, a.dr_h5_200), a.steps or 10 ** 9)
        h5 = a.dr_h5_200 if task in manifest.LONG_FILE_TASKS else None
        link_dir = tempfile.mkdtemp(prefix=f"cache_{task}_", dir=out_dir)
        try:
            test, source = load_test(spec, task, h5, n_steps, a, link_dir)
        finally:
            shutil.rmtree(link_dir, ignore_errors=True)
        print(f"[{task}] test {tuple(test.shape)} from {source}", flush=True)
        for e, path in pending:
            run_entry(e, spec, test, source, a.regime, a, path)
        del test


if __name__ == "__main__":
    main()
