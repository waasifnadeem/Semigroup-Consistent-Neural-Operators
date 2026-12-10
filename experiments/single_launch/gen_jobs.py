"""Write the training jobs of the single-launch experiment (see layout.py for the arms).

  python experiments/single_launch/gen_jobs.py
  python -m run.gpu_pool --jobs <root>/train_jobs.tsv --gpus 0 1 --log-dir <root>/logs
  python experiments/single_launch/eval_arms.py --out-dir <root>/eval
  python experiments/single_launch/make_table.py --eval-dir <root>/eval --out-dir <root>/tables

The partner runs (main-table baseline and ASG-Hyb, residual-only arm of the physics ablation)
are trained by experiments/fixed_step/train_all.py and experiments/physics_ablation.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import gpu_job
from experiments.single_launch import layout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=layout.DEFAULT_ROOT, help="checkpoints and the job file go here")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(layout.SEEDS))
    ap.add_argument("--arms", nargs="+", default=None, help="subset of the arms (default: all)")
    ap.add_argument("--tasks", nargs="+", default=None, help="subset of the tasks (default: all)")
    ap.add_argument("--cache-root", default=None, help="dataset cache root (default: ASG_CACHE_ROOT)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    jobs = []
    for arm, task, bb, seed, _, cmd in layout.runs(a.root, seeds=a.seeds):
        if cmd is None or (a.arms and arm not in a.arms) or (a.tasks and task not in a.tasks):
            continue
        if a.cache_root:
            cmd = cmd.replace("-m run.train_physics", f"-m run.train_physics --cache-root {a.cache_root}")
            cmd = cmd.replace("-m run.train --task", f"-m run.train --cache-dir {os.path.join(a.cache_root, task)} --task")
        jobs.append((f"{task}__{bb}__{arm}__s{seed}", gpu_job(cmd, a.python)))
    path = os.path.join(a.root, "train_jobs.tsv")
    with open(path, "w") as f:
        for name, cmd in jobs:
            f.write(f"{name}\t{cmd}\n")
    print(f"wrote {path} ({len(jobs)} jobs)")


if __name__ == "__main__":
    main()
