"""Roll out the checkpoints of the single-launch experiment and of its partner runs.

Every existing best_model.pt and final_model.pt of the runs listed in layout.py is rolled out
autoregressively from the first test state (per-step relative L2 error averaged over the test
set, as in run.eval_fixed) and stored separately:

  <out-dir>/<arm>/<task>__<backbone>__s<seed>__<best|final>.npy
  <out-dir>/index.json    one record per array: checkpoint, md5, epochs, best epoch, LR schedule

An array whose checkpoint md5 is unchanged since the last call is kept; --force rolls it out
again and --match restricts the call to the keys that contain a substring.

Models are built with the registry architecture; diff_react_2d uses the architecture of the
residual cells (--dr2d-cfg) and is rolled out only if --dr-h5-200 names a file of 200-step
trajectories. cfd_1d is rolled out for 100 steps.

  python experiments/single_launch/eval_arms.py --out-dir <root>/eval
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import gmean
from experiments.single_launch import layout
from models import build_fixed_model
from setup import paths
from setup.registry import get_task

KINDS = {"best": "best_model.pt", "final": "final_model.pt"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_record(ckpt_dir):
    """Epochs trained, epoch of the lowest training total and the step-LR period of the run,
    from the sibling last_checkpoint.pt. A run resumed with a larger epoch count keeps the
    period of its first launch, so the period tells a resumed run from a single one."""
    none = dict(epochs=None, best_epoch=None, lr_step=None, last_lr=None)
    lc = os.path.join(ckpt_dir, "last_checkpoint.pt")
    if not os.path.isfile(lc):
        return dict(none, record="no last_checkpoint.pt")
    try:
        d = torch.load(lc, map_location="cpu", weights_only=False)
    except Exception as e:
        return dict(none, record=f"unreadable last_checkpoint.pt ({type(e).__name__})")
    total = [float(v) for v in d.get("history", {}).get("total", [])]
    best = int(np.argmin(total)) + 1 if total else None
    sched = d.get("scheduler_state") or {}
    last_lr = sched.get("_last_lr") or [None]
    return dict(epochs=int(d.get("epoch", len(total))), best_epoch=best, lr_step=sched.get("step_size"),
                last_lr=last_lr[0], record="last_checkpoint.pt")


def rollout(model, test, n_steps, substeps):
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
    return rel


def evaluate_task(task, jobs, a, index):
    spec = get_task(task)
    steps = a.cfd1d_steps if task == "cfd_1d" else a.steps
    kw = dict(n_train=spec.data_cfg["n_train"], n_test=spec.data_cfg["n_test"], t_train=spec.data_cfg["t_train"], t_test=steps)
    model_cfg = dict(spec.model_cfg)
    if task == "diff_react_2d":
        _, test, _ = spec.data_loader(device="cpu", cache_dir=None, h5_path=a.dr_h5_200, **kw)
        test = test.to(a.device)
        model_cfg.update(json.loads(a.dr2d_cfg))
    else:
        _, test, _ = spec.data_loader(device=a.device, cache_dir=os.path.join(a.cache_root, task), **kw)
    n_steps = min(steps, test.shape[1] - 1)
    substeps = spec.train_cfg.get("substeps", 1)
    for key, rec, ckpt, dst in jobs:
        cfg = dict(**model_cfg, state_channels=test.shape[-1])
        model = build_fixed_model(spec.dim, rec["backbone"], cfg, a.device)
        sd = torch.load(ckpt, map_location=a.device, weights_only=False)
        if isinstance(sd, dict) and "model_state" in sd:
            sd = sd["model_state"]
        try:
            model.load_state_dict(sd, strict=True)
        except RuntimeError as e:
            print(f"skip  {key}: state dict does not fit the registry architecture ({str(e).splitlines()[0]})")
            continue
        model.eval()
        rel = rollout(model, test, n_steps, substeps)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.save(dst, rel)
        rec.update(steps=n_steps, source="rollout", array=os.path.relpath(dst, a.out_dir))
        index[key] = rec
        save_index(index, a.out_dir)
        print(f"eval  {key}  steps={n_steps}  gmean={gmean(rel):.4f}", flush=True)
        del model


def save_index(index, out_dir):
    path = os.path.join(out_dir, "index.json")
    with open(path + ".tmp", "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=layout.DEFAULT_ROOT, help="output root of the single-launch runs")
    ap.add_argument("--phys-only-root", default=layout.DEFAULT_PHYS_ONLY_ROOT,
                    help="checkpoint root of experiments/physics_ablation (residual-only arm of diff_sorp_1d)")
    ap.add_argument("--cache-root", default=paths.CACHE_ROOT, help="dataset caches, one sub-folder per task")
    ap.add_argument("--dr-h5-200", default=None, help="file with 200-step diff_react_2d trajectories; "
                    "without it diff_react_2d is skipped")
    ap.add_argument("--dr2d-cfg", default='{"modes_x": 20, "modes_y": 20, "modes": 20, "width": 64}',
                    help="JSON overrides of the registry model size for diff_react_2d")
    ap.add_argument("--force", action="store_true", help="roll out again even when the checkpoint md5 is unchanged")
    ap.add_argument("--match", default=None, help="only handle keys (<arm>/<task>__<backbone>__s<seed>__<kind>) containing this substring")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", nargs="+", default=["advection_1d", "burgers_1d", "diff_sorp_1d", "cfd_1d", "diff_react_2d"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(layout.SEEDS))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--cfd1d-steps", type=int, default=100, help="cfd_1d has 100 data steps")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    index_path = os.path.join(a.out_dir, "index.json")
    index = {}
    if os.path.isfile(index_path):
        with open(index_path) as f:
            index = json.load(f)

    per_task = {t: [] for t in a.tasks}
    for arm, task, bb, seed, d, _ in layout.runs(a.root, a.phys_only_root, a.seeds):
        if task not in per_task:
            continue
        info = run_record(d) if os.path.isdir(d) else None
        for kind, fname in KINDS.items():
            ckpt = os.path.join(d, fname)
            key = f"{arm}/{task}__{bb}__s{seed}__{kind}"
            if a.match and a.match not in key:
                continue
            if not os.path.isfile(ckpt):
                index.pop(key, None)
                continue
            rec = dict(arm=arm, task=task, backbone=bb, seed=seed, kind=kind, checkpoint=os.path.realpath(ckpt),
                       md5=md5(ckpt), mtime=int(os.path.getmtime(ckpt)), **info)
            dst = os.path.join(a.out_dir, key + ".npy")
            old = index.get(key)
            if old and old["md5"] == rec["md5"] and os.path.isfile(dst) and not a.force:
                index[key] = dict(old, **rec)
                print(f"keep  {key}")
                continue
            per_task[task].append((key, rec, ckpt, dst))

    for task, jobs in per_task.items():
        if not jobs:
            continue
        if task == "diff_react_2d" and not a.dr_h5_200:
            print("skip  diff_react_2d: --dr-h5-200 not given")
            continue
        evaluate_task(task, jobs, a, index)

    print(f"{len(index)} arrays indexed in {save_index(index, a.out_dir)}")


if __name__ == "__main__":
    main()
