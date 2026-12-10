"""Roll out every fixed-step checkpoint of the main table on the test set.

Each model is composed autoregressively from the first test state, `substeps` model calls per
data snapshot, for as many steps as the task has data (see manifest.py). The relative L2 error
of every step is averaged over the test trajectories.

Outputs in --out-dir:
  rollout_perstep.csv     task, backbone, method, step, rel_l2
  summary_100steps.csv    n_steps, GMean and final-step error over the first min(100, max) steps
  summary_200steps.csv    the same over the first min(200, max) steps

  python experiments/fixed_step/eval_all.py --seed 1 --task cfd_1d --device cuda:0    one task
  python experiments/fixed_step/eval_all.py --seed 1 --merge                          combine
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import eval_all_main, gmean, write_shard
from experiments.fixed_step.manifest import TASKS, build_manifest, max_steps
from models import build_fixed_model
from setup.registry import get_task


def load_test(task, n_steps, device, cache_root, h5_200):
    spec = get_task(task)
    kw = dict(n_train=spec.data_cfg["n_train"], n_test=spec.data_cfg["n_test"],
              t_train=spec.data_cfg["t_train"], t_test=n_steps, device=device)
    if h5_200 and n_steps > 100:
        kw["h5_path"] = h5_200
    else:
        kw["cache_dir"] = os.path.join(cache_root, task)
    _, test, _ = spec.data_loader(**kw)
    return test


@torch.no_grad()
def rollout(entry, test, device):
    """Per-step relative L2 error of the autoregressive rollout."""
    cfg = dict(entry["cfg"], state_channels=entry["channels"])
    model = build_fixed_model(entry["dim"], entry["backbone"], cfg, device)
    sd = torch.load(entry["best"], map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    model.load_state_dict(sd, strict=False)
    model.eval()

    n_steps = min(entry["max_steps"], test.shape[1] - 1)
    rel = np.zeros(n_steps, dtype=np.float32)
    s = test[:, 0]
    for k in range(1, n_steps + 1):
        for _ in range(entry["substeps"]):
            s = model(s, forcing=None, delta_steps=None)
        tk = test[:, k]
        num = (s - tk).pow(2).flatten(1).sum(1)
        den = tk.pow(2).flatten(1).sum(1).clamp(min=1e-12)
        rel[k - 1] = torch.sqrt(num / den).mean().item()
    return rel


def run_task(a):
    entries = [e for e in build_manifest(a.seed, a.ckpt_root, a.dr_h5_200) if e["task"] == a.task]
    test = load_test(a.task, max_steps(a.task, a.dr_h5_200), a.device, a.cache_root, a.dr_h5_200)
    perstep = []
    for e in entries:
        rel = rollout(e, test, a.device)
        for step, v in enumerate(rel, start=1):
            perstep.append((a.task, e["backbone"], e["method"], step, float(v)))
        print(f"  {a.task}/{e['backbone']}/{e['method']}: "
              f"gmean@{len(rel)}={gmean(rel):.4f} final={rel[-1]:.4f}", flush=True)
    write_shard(a.out_dir, a.task, perstep)


if __name__ == "__main__":
    eval_all_main(__doc__, "fixed_step", run_task, TASKS)
