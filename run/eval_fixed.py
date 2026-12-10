"""Evaluate one fixed-step checkpoint by autoregressive rollout.

The model is rolled out from the first test state for --steps data snapshots (substeps model
calls per snapshot). Reported are the per-step relative L2 error averaged over the test set,
its geometric mean over the rollout and the final-step value. The per-step array is saved to
<npy-dir>/<name>__perstep<N>.npy.

  python -m run.eval_fixed --task advection_1d --backbone fno --ckpt path/to/best_model.pt
"""
import argparse
import json
import os

import numpy as np
import torch

from models import build_fixed_model
from setup import paths
from setup.registry import get_task


def gmean(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[(x > 0) & np.isfinite(x)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="fno")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--npy-dir", default=".", help="where the per-step array is saved")
    ap.add_argument("--name", default=None, help="output file stem (default: <task>__<backbone>__<ckpt stem>)")
    ap.add_argument("--cache-dir", default=None,
                    help="dataset cache folder (default: <ASG_CACHE_ROOT>/<task>)")
    ap.add_argument("--h5", default=None,
                    help="read the test trajectories from this file instead of the cache "
                         "(loaders with an h5_path argument)")
    ap.add_argument("--cfg", default=None,
                    help="JSON dict of model_cfg overrides, e.g. "
                         "'{\"modes_x\":20,\"modes_y\":20,\"modes\":20,\"width\":64}'")
    ap.add_argument("--substeps", type=int, default=None,
                    help="model calls per data snapshot (default: registry)")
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
    model = build_fixed_model(spec.dim, a.backbone, cfg, a.device)
    sd = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    missing = model.load_state_dict(sd, strict=False)
    if missing.missing_keys or missing.unexpected_keys:
        print(f"WARNING: missing={missing.missing_keys} unexpected={missing.unexpected_keys}")
    model.eval()

    substeps = a.substeps if a.substeps is not None else spec.train_cfg.get("substeps", 1)
    n_steps = min(a.steps, test.shape[1] - 1)
    rel = np.zeros(n_steps, dtype=np.float32)
    with torch.no_grad():
        s = test[:, 0]
        for k in range(1, n_steps + 1):
            for _ in range(substeps):
                s = model(s, forcing=None, delta_steps=None)
            tk = test[:, k]
            num = (s - tk).pow(2).flatten(1).sum(1)
            den = tk.pow(2).flatten(1).sum(1).clamp(min=1e-12)
            rel[k - 1] = torch.sqrt(num / den).mean().item()

    print(f"{a.task}/{a.backbone}  {a.ckpt}")
    print(f"  steps={n_steps}  gmean={gmean(rel):.4f}  final={rel[-1]:.4f}  "
          f"gmean@50={gmean(rel[:50]):.4f}  gmean@100={gmean(rel[:100]):.4f}")
    name = a.name or f"{a.task}__{a.backbone}__{os.path.splitext(os.path.basename(a.ckpt))[0]}"
    os.makedirs(a.npy_dir, exist_ok=True)
    np.save(os.path.join(a.npy_dir, f"{name}__perstep{n_steps}.npy"), rel)


if __name__ == "__main__":
    main()
