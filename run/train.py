"""Generic training driver: one task, one operator class, one or more backbones.

  python -m run.train --task advection_1d --mode fixed --variant baseline --seed 1
  python -m run.train --task advection_1d --mode fixed --variant hybrid_cc --seed 1
  python -m run.train --task advection_1d --mode step --variant multi_jump_data_cc --seed 1

--mode fixed trains fixed-step operators (variants baseline, hybrid_cc), --mode step trains
step-conditioned operators (variants baseline, multi_jump_data_cc). Architecture and training
hyperparameters come from setup/registry.py.

Outputs, with <out_root> = --out-root (default <ASG_OUT_ROOT>/<mode>) and <task_short> the
task name without its _1d / _2d suffix:
  <out_root>/checkpoints/<dim>/<task_short>/<backbone>/<variant>/[seeds/seed_<N>/]
      best_model.pt  final_model.pt  last_checkpoint.pt
  <out_root>/logs/<dim>_<task_short>/[seeds/seed_<N>/]<backbone>__<variant>.log

A run resumes from last_checkpoint.pt if it exists; calling again with a larger --epochs
continues the same run to that epoch count. --no-resume starts over.
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

from models import build_fixed_model, build_step_model
from run.trainer import train
from setup import paths
from setup.registry import PHYSICS_CELLS, TASK_NAMES, get_task

MODES = ["fixed", "step"]
VARIANTS_BY_MODE = {
    "fixed": ["baseline", "hybrid_cc"],
    "step": ["baseline", "multi_jump_data_cc"],
}


def task_short(task_name):
    return task_name.replace("_1d", "").replace("_2d", "")


class _Tee:
    def __init__(self, stream, path):
        self._stream = stream
        self._file = open(path, "a")

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def __getattr__(self, attr):
        return getattr(self._stream, attr)


def _tee(log_path):
    sys.stdout = _Tee(sys.stdout, log_path)
    sys.stderr = _Tee(sys.stderr, log_path)


def default_out_root(mode):
    return os.path.join(paths.OUT_ROOT, mode)


def run_one(spec, mode, variant, model_name, args, data=None):
    out_root = args.out_root or default_out_root(mode)
    tshort = task_short(spec.name)
    checkpoints_root = os.path.join(out_root, "checkpoints", spec.dim, tshort, model_name, variant)
    logdir_root = os.path.join(out_root, "logs", f"{spec.dim}_{tshort}")

    if data is None:
        data = spec.data_loader(n_train=args.n_train, n_test=args.n_test,
                                t_train=args.t_train, t_test=args.t_test,
                                device=args.device, cache_dir=args.cache_dir)
    train_trajs, _, meta = data

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    build = build_fixed_model if mode == "fixed" else build_step_model
    cfg = dict(**spec.model_cfg, state_channels=train_trajs.shape[-1])
    model = build(spec.dim, model_name, cfg, args.device)

    logdir = os.path.join(logdir_root, "seeds", f"seed_{args.seed}") if args.seed is not None else logdir_root
    os.makedirs(logdir, exist_ok=True)
    _tee(os.path.join(logdir, f"{model_name}__{variant}.log"))

    # Residual weights: zero unless the variant is the fixed-step hybrid_cc; there a
    # PHYSICS_CELLS entry takes precedence over the task's train_cfg.
    residual_on = mode == "fixed" and variant == "hybrid_cc"
    cell = PHYSICS_CELLS.get((args.task, model_name)) if residual_on else None
    tc = spec.train_cfg
    lam_pde = cell["lambda_pde"] if cell else (tc.get("lambda_pde", 0.0) if residual_on else 0.0)
    lam_phys = cell["lambda_phys"] if cell else (tc.get("lambda_phys", 0.0) if residual_on else 0.0)

    res_fn = None
    if residual_on and (lam_pde > 0.0 or lam_phys > 0.0) and spec.residual_factory is not None:
        res_fn = spec.residual_factory(meta)

    save_dir = (os.path.join(checkpoints_root, "seeds", f"seed_{args.seed}")
                if args.seed is not None else checkpoints_root)
    train(model, model_name, variant, train_trajs, save_dir,
          n_epochs=args.epochs or tc["epochs"], lr=tc.get("lr", 1e-3),
          batch_size=tc.get("batch_size", 8), batches_per_epoch=tc.get("bpe", 50),
          pde_residual_fn=res_fn,
          lambda_pde=lam_pde,
          lambda_phys=lam_phys,
          pde_only_epochs=tc.get("pde_only_epochs", 0) if residual_on else 0,
          substeps=tc.get("substeps", 1),
          horizon_M=tc.get("horizon_M", 8),
          n_starts=args.n_starts if args.n_starts is not None else tc.get("n_starts", 4),
          lambda_cc=tc.get("lambda_cc", 0.5) if variant != "baseline" else 0.0,
          lambda_data=tc.get("lambda_data", 1.0),
          ramp_epochs=tc.get("ramp_epochs", 30), warmup_epochs=tc.get("warmup_epochs", 0),
          data_only_epochs=tc.get("data_only_epochs", 0),
          cc_short_epochs=tc.get("cc_short_epochs", 0), horizon_short=tc.get("horizon_short"),
          cc_batch_size=tc.get("cc_batch_size"),
          bench_label=spec.label, device=args.device, resume=not args.no_resume,
          **({} if args.lambda_spread is None else {"lambda_spread": args.lambda_spread}))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--variant", choices=["baseline", "hybrid_cc", "multi_jump_data_cc"], default=None)
    ap.add_argument("--all", action="store_true", help="train both variants of --mode")
    ap.add_argument("--models", nargs="+", default=None, help="backbones (default: all of the task)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None, help="total epochs (default: registry)")
    ap.add_argument("--n-starts", dest="n_starts", type=int, default=None,
                    help="launches per window of hybrid_cc (default: registry); 1 = single launch")
    ap.add_argument("--lambda-spread", dest="lambda_spread", type=float, default=None,
                    help="weight of the spread term of multi_jump_data_cc (default 0.1)")
    ap.add_argument("--n-train", dest="n_train", type=int, default=None)
    ap.add_argument("--n-test", dest="n_test", type=int, default=None)
    ap.add_argument("--t-train", dest="t_train", type=int, default=None)
    ap.add_argument("--t-test", dest="t_test", type=int, default=None)
    ap.add_argument("--cache-dir", dest="cache_dir", default=None,
                    help="dataset cache folder (default: <ASG_CACHE_ROOT>/<task>)")
    ap.add_argument("--out-root", dest="out_root", default=None,
                    help="output root (default: <ASG_OUT_ROOT>/<mode>)")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    spec = get_task(args.task)
    for k, default in spec.data_cfg.items():
        if getattr(args, k, None) is None:
            setattr(args, k, default)
    if args.cache_dir is None:
        args.cache_dir = paths.cache_dir(args.task)

    models = args.models or spec.backbones
    variants = VARIANTS_BY_MODE[args.mode] if args.all else ([args.variant] if args.variant else [])
    assert variants, "need --variant or --all"

    data = None
    for v in variants:
        for m in models:
            print(f"\n########## {args.task} [{args.mode}] {m} / {v} (seed={args.seed}) ##########")
            data = run_one(spec, args.mode, v, m, args, data=data)


if __name__ == "__main__":
    main()
