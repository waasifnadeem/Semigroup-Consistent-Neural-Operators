"""Evaluate one step-conditioned checkpoint by unit-step rollout, plus semigroup diagnostics.

Rollout: unit-step autoregressive rollout with delta_steps=1.0 from the first test state,
per-step relative L2 averaged over the test set, GMean over the finite positive steps and the
final-step value.

Diagnostics on the same test trajectories:
  direct jump   relative L2 error of the single query S_k(u_0) against u_k for k in --jump-k,
                and its relative distance to the k-fold unit-step composition. Training queries
                steps 1..M-1 only (the data term uses step 1, routes have depth >= 2), so a
                jump with k >= M is an unseen step size; each entry carries `trained_step`.
  route spread  the quantity the spread term of multi_jump_data_cc penalises: endpoints of
                routes of depth 2..J+1 (random ordered partitions of the horizon M, sampled as
                in training) are compared pairwise. Reported as the mean pairwise MSE (the
                training quantity, `mean_pairwise` mode) and as the mean pairwise relative L2
                distance, for the window launched at t=0 (the training launch state) and
                averaged over all windows [t, t+M] with t = 0, M, 2M, ... inside the rollout.
                Windows with a non-finite value are left out of that average and counted in
                `n_finite_windows`; `n_finite_steps` does the same for the rollout GMean.

With --train-log the JSON also records the training history of the checkpoint: the epoch targets
of the stages, the final learning rate, and the epoch at which best_model.pt was written (the
minimum of the logged total loss) with the consistency weight in force at that epoch. Since the
total includes the ramped consistency term, that epoch can fall inside the ramp.

Writes <out-dir>/<name>.json and <out-dir>/<name>__perstep<N>.npy.

  python -m run.eval_step --task advection_1d --backbone fno --ckpt path/to/best_model.pt \
      --out-dir eval --name adv_fno_s1
"""
import argparse
import json
import math
import os
import re

import numpy as np
import torch

from models import build_step_model
from run.losses import apply_operator, max_spread_consistency_loss, sample_partition
from setup import paths
from setup.registry import get_task


def gmean(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[(x > 0) & np.isfinite(x)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def rel_l2(pred, true):
    """Per-sample relative L2 over all non-batch dimensions."""
    num = (pred - true).pow(2).flatten(1).sum(1)
    den = true.pow(2).flatten(1).sum(1).clamp(min=1e-12)
    return torch.sqrt(num / den)


def finite(v):
    """JSON-safe number: non-finite values become None."""
    if isinstance(v, (list, tuple)):
        return [finite(x) for x in v]
    v = float(v)
    return v if math.isfinite(v) else None


def fmt(v):
    return "nan" if v is None else f"{v:.4g}"


def nanmean(xs):
    xs = [x for x in xs if math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def training_record(log):
    """Stages, final learning rate and best-total epoch parsed from a run.train log.

    The log is appended to across invocations: a header that follows a "Resumed" line continues
    the run, any other header starts it again from scratch.
    """
    stages, rows, resumed = [], {}, False
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            if re.search(r"Resumed .* from epoch \d+", line):
                resumed = True
                continue
            m = re.match(r"\s+epochs=(\d+) ", line)
            if m:
                if not resumed:
                    stages, rows = [], {}
                stages.append(int(m.group(1)))
                resumed = False
                continue
            m = re.match(r"\[\s*(\d+)/\d+\] .*total=(\S+) .*cc=(\S+) lr=(\S+)", line)
            if m:
                rows[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    if not rows:
        return dict(log=os.path.abspath(log), stages=stages, epochs_logged=0)
    epochs = sorted(rows)
    best = min(epochs, key=lambda e: (not math.isfinite(rows[e][0]), rows[e][0], e))
    return dict(log=os.path.abspath(log), stages=stages, epochs_logged=len(epochs),
                last_epoch=epochs[-1], final_lr=rows[epochs[-1]][2],
                best_epoch=best, best_total=finite(rows[best][0]),
                lambda_cc_at_best=rows[best][1],
                lambda_cc_max=max(r[1] for r in rows.values()))


@torch.no_grad()
def unit_rollout(model, test, n_steps, keep):
    """Per-step relative L2 of the unit-step rollout; also returns the states at steps `keep`."""
    rel = np.zeros(n_steps, dtype=np.float32)
    states = {}
    s = test[:, 0]
    for k in range(1, n_steps + 1):
        s = model(s, delta_steps=1.0, forcing=None)
        rel[k - 1] = rel_l2(s, test[:, k]).mean().item()
        if k in keep:
            states[k] = s
    return rel, states


@torch.no_grad()
def direct_jumps(model, test, ks, unit_states, max_trained_step):
    out = {}
    u0 = test[:, 0]
    for k in ks:
        direct = model(u0, delta_steps=float(k), forcing=None)
        out[str(k)] = dict(
            trained_step=bool(k <= max_trained_step),
            direct_rel_l2=finite(rel_l2(direct, test[:, k]).mean().item()),
            unit_rel_l2=finite(rel_l2(unit_states[k], test[:, k]).mean().item()),
            direct_vs_unit_rel=finite(
                torch.sqrt((direct - unit_states[k]).pow(2).flatten(1).sum(1)
                           / test[:, k].pow(2).flatten(1).sum(1).clamp(min=1e-12)).mean().item()),
        )
    return out


@torch.no_grad()
def route_spread(model, test, horizon, J, n_steps, n_partitions, batch_size, seed):
    """Pairwise disagreement between route endpoints on the windows [t, t + horizon]."""
    np.random.seed(seed)
    batch_size = batch_size if batch_size > 0 else test.shape[0]
    depths = list(range(2, min(J + 1, horizon) + 1))
    N = test.shape[0]
    per_window = []
    for t0 in range(0, n_steps - horizon + 1, horizon):
        mse = rel = err = 0.0
        for _ in range(n_partitions):
            routes = [sample_partition(horizon, d) for d in depths]
            for b in range(0, N, batch_size):
                u0 = test[b:b + batch_size, t0]
                target = test[b:b + batch_size, t0 + horizon]
                ends = []
                for parts in routes:
                    u = u0
                    for dj in parts:
                        u = apply_operator(model, u, dj, forcing=None)
                    ends.append(u)
                w = u0.shape[0] / N
                mse += w * max_spread_consistency_loss(ends, mode="mean_pairwise").item()
                den = target.pow(2).flatten(1).sum(1).clamp(min=1e-12)
                pairs = [torch.sqrt((ends[i] - ends[j]).pow(2).flatten(1).sum(1) / den)
                         for i in range(len(ends)) for j in range(i + 1, len(ends))]
                rel += w * torch.stack(pairs).mean().item()
                err += w * torch.stack([rel_l2(e, target) for e in ends]).mean().item()
        per_window.append(dict(start=t0, spread_mse=mse / n_partitions,
                               disagreement_rel=rel / n_partitions,
                               endpoint_rel_l2=err / n_partitions))
    if not per_window:
        return dict(horizon_M=horizon, depths=depths, n_windows=0)
    out = dict(horizon_M=horizon, depths=depths, n_partitions=n_partitions,
               n_windows=len(per_window),
               n_finite_windows=sum(all(math.isfinite(v) for v in w.values()) for w in per_window))
    for key in ("spread_mse", "disagreement_rel", "endpoint_rel_l2"):
        out[key + "_t0"] = finite(per_window[0][key])
        out[key] = finite(nanmean([w[key] for w in per_window]))
    out["windows"] = [{k: (v if k == "start" else finite(v)) for k, v in w.items()}
                      for w in per_window]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="fno")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", required=True, help="where the JSON and the per-step array are written")
    ap.add_argument("--name", default=None, help="output file stem (default: <task>__<backbone>__<ckpt stem>)")
    ap.add_argument("--cache-dir", default=None,
                    help="dataset cache folder (default: <ASG_CACHE_ROOT>/<task>)")
    ap.add_argument("--h5", default=None, help="read the test trajectories from this file instead of the cache "
                         "(loaders with an h5_path argument)")
    ap.add_argument("--cfg", default=None, help="JSON dict of model_cfg overrides")
    ap.add_argument("--jump-k", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--horizon-M", dest="horizon_M", type=int, default=None,
                    help="route length (default: the task's training horizon_M)")
    ap.add_argument("--J", type=int, default=4, help="routes per window, depths 2..J+1 (training default 4)")
    ap.add_argument("--n-partitions", type=int, default=4, help="random partition draws per window")
    ap.add_argument("--route-seed", type=int, default=0, help="seed of the partition sampler")
    ap.add_argument("--batch-size", type=int, default=200, help="batch size of the route evaluation (0: whole test set)")
    ap.add_argument("--train-log", default=None,
                    help="run.train log of the checkpoint; adds stages and best epoch to the JSON")
    ap.add_argument("--meta", nargs="*", default=[], help="key=value pairs copied into the JSON")
    a = ap.parse_args()

    spec = get_task(a.task)

    kw = dict(n_train=spec.data_cfg["n_train"], n_test=spec.data_cfg["n_test"],
              t_train=spec.data_cfg["t_train"], t_test=a.steps, device=a.device)
    if a.h5:
        kw["h5_path"] = a.h5
    else:
        kw["cache_dir"] = a.cache_dir or paths.cache_dir(a.task)
    _, test, _ = spec.data_loader(**kw)

    model_cfg = dict(spec.model_cfg)
    if a.cfg:
        model_cfg.update(json.loads(a.cfg))
    cfg = dict(**model_cfg, state_channels=test.shape[-1])
    model = build_step_model(spec.dim, a.backbone, cfg, a.device)
    sd = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    missing = model.load_state_dict(sd, strict=False)
    if missing.missing_keys or missing.unexpected_keys:
        print(f"WARNING: missing={missing.missing_keys} unexpected={missing.unexpected_keys}")
    model.eval()

    n_steps = min(a.steps, test.shape[1] - 1)
    ks = [k for k in a.jump_k if k <= n_steps]
    rel, unit_states = unit_rollout(model, test, n_steps, set(ks))
    train_horizon = spec.train_cfg.get("horizon_M", 8)
    horizon = a.horizon_M or train_horizon

    res = dict(
        task=a.task, backbone=a.backbone, ckpt=os.path.abspath(a.ckpt),
        n_test=int(test.shape[0]), steps=n_steps,
        gmean=finite(gmean(rel)), final=finite(rel[-1]),
        gmean_50=finite(gmean(rel[:50])), gmean_100=finite(gmean(rel[:100])),
        n_finite_steps=int(np.sum((rel > 0) & np.isfinite(rel))),
        max_trained_step=train_horizon - 1,
        direct_jump=direct_jumps(model, test, ks, unit_states, train_horizon - 1),
        route=route_spread(model, test, horizon, a.J, n_steps, a.n_partitions,
                           a.batch_size, a.route_seed),
        meta=dict(kv.split("=", 1) for kv in a.meta),
    )
    if a.train_log:
        res["train"] = training_record(a.train_log)

    name = a.name or f"{a.task}__{a.backbone}__{os.path.splitext(os.path.basename(a.ckpt))[0]}"
    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, f"{name}__perstep{n_steps}.npy"), rel)
    with open(os.path.join(a.out_dir, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1)

    print(f"{a.task}/{a.backbone}  {a.ckpt}")
    print(f"  steps={n_steps} (finite: {res['n_finite_steps']})  gmean={gmean(rel):.4f}  "
          f"final={rel[-1]:.4f}  gmean@50={gmean(rel[:50]):.4f}  gmean@100={gmean(rel[:100]):.4f}")
    for k, v in res["direct_jump"].items():
        print(f"  S_{k}: direct={fmt(v['direct_rel_l2'])}  unit={fmt(v['unit_rel_l2'])}  "
              f"direct_vs_unit={fmt(v['direct_vs_unit_rel'])}"
              + ("" if v["trained_step"] else "  (step size not seen in training)"))
    r = res["route"]
    if r["n_windows"]:
        print(f"  routes M={horizon} depths={r['depths']}: "
              f"spread_mse t0={fmt(r['spread_mse_t0'])} all={fmt(r['spread_mse'])}  "
              f"rel t0={fmt(r['disagreement_rel_t0'])} all={fmt(r['disagreement_rel'])}  "
              f"finite windows {r['n_finite_windows']}/{r['n_windows']}")
    t = res.get("train")
    if t and t["epochs_logged"]:
        print(f"  training: stages={t['stages']}  final lr={t['final_lr']:.1e}  best total at epoch "
              f"{t['best_epoch']} (consistency weight {t['lambda_cc_at_best']} of {t['lambda_cc_max']})")


if __name__ == "__main__":
    main()
