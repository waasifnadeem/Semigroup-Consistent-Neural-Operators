"""Write the job files of the residual / anchor ablation of ASG-Hyb.

Cells: (cfd_2d, diff_react_2d, diff_sorp_1d) x (fno, rno), seeds 0, 1, 2. Every arm uses the
ASG-Hyb recipe of the cell (experiments/fixed_step/recipe.py) and switches one term off:

  phys_only     Crank-Nicolson residual, no hybrid anchor   (--cc-schedule ramp --lambda-cc 0)
  anchor_only   hybrid anchor, no residual                  (--lambda-pde 0 --lambda-phys 0)

cfd_2d trains 300 epochs and is continued to 500, diff_react_2d trains 400 epochs and is
continued to 500 with horizon_M = 30, diff_sorp_1d trains 500 epochs.

  train_jobs.tsv   the 36 training runs
  eval_jobs.tsv    run.eval_fixed on the two arms above and on the baseline (base) and ASG-Hyb
                   (both) checkpoints of the main table, which are located through
                   experiments/fixed_step/recipe.py at the same seed. Each run is evaluated
                   twice: at the selected checkpoint (best_model.pt if the run wrote one, else
                   final_model.pt; name suffix __sel) and at final_model.pt (__final).

cfd_2d is rolled out for 20 steps and diff_sorp_1d for 200. diff_react_2d is rolled out for
200 steps if --dr-h5-200 names a file of 200-step trajectories, else for 100.

  python experiments/physics_ablation/gen_jobs.py
  python -m run.gpu_pool --jobs <out-dir>/train_jobs.tsv --gpus 0 1 --log-dir <out-dir>/logs/train
  python -m run.gpu_pool --jobs <out-dir>/eval_jobs.tsv --gpus 0 1 --log-dir <out-dir>/logs/eval
  python experiments/physics_ablation/make_table.py --npy-dir <out-dir>/eval
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.fixed_step.manifest import cfg_for
from experiments.fixed_step.recipe import recipe
from setup import paths

TASKS = ["cfd_2d", "diff_react_2d", "diff_sorp_1d"]
BACKBONES = ["fno", "rno"]
ARM_FLAGS = {"phys_only": "--cc-schedule ramp --lambda-cc 0",
             "anchor_only": "--lambda-pde 0 --lambda-phys 0"}
# task -> (suffix of the continued variant, extra flags of the continuation), None: single run
CONTINUE = {"cfd_2d": ("_cont", ""), "diff_react_2d": ("_hm30", "--horizon-M 30"), "diff_sorp_1d": None}
STEPS = {"cfd_2d": 20, "diff_react_2d": 200, "diff_sorp_1d": 200}
EVAL_CFG_KEYS = ("modes_x", "modes_y", "modes", "width")


def train_job(a, task, bb, arm, seed):
    head = (f"cd {paths.REPO_ROOT} && {a.python} -m run.train_physics --out-root {a.ckpt_root} "
            f"--cache-root {a.cache_root} --gpu {{gpu}} --task {task} --backbone {bb}")
    flags = ARM_FLAGS[arm]
    cmd = f"{head} --variant asg --seed {seed} {flags} --out-variant {arm}"
    variant = arm
    if CONTINUE[task]:
        suffix, extra = CONTINUE[task]
        variant = arm + suffix
        cmd += (f" && {head} --variant continue --from-variant {arm} --out-variant {variant} "
                f"{extra} --epochs 500 --seed {seed} {flags}")
    ckpt_dir = os.path.join(a.ckpt_root, task, bb, variant, "seeds", f"seed_{seed}")
    return cmd, ckpt_dir


def eval_job(a, task, bb, name, ckpt):
    steps = STEPS[task]
    extra = ""
    if task == "diff_react_2d":
        cfg = {k: v for k, v in cfg_for(task, bb).items() if k in EVAL_CFG_KEYS}
        extra = " --cfg '" + json.dumps(cfg, separators=(",", ":")) + "'"
        if a.dr_h5_200:
            extra = f" --h5 {a.dr_h5_200}" + extra
        else:
            steps = 100
    return (f"cd {paths.REPO_ROOT} && CUDA_VISIBLE_DEVICES={{gpu}} {a.python} -m run.eval_fixed --device cuda "
            f"--npy-dir {a.eval_dir} --name {name} --cache-dir {os.path.join(a.cache_root, task)} "
            f"--task {task} --backbone {bb} --ckpt {ckpt} --steps {steps}{extra}")


def main():
    default_out = os.path.join(paths.OUT_ROOT, "physics_ablation")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=default_out, help="the two job files are written here")
    ap.add_argument("--ckpt-root", default=None, help="checkpoints of the two arms (default: <out-dir>/checkpoints)")
    ap.add_argument("--eval-dir", default=None, help="per-step arrays (default: <out-dir>/eval)")
    ap.add_argument("--cache-root", default=paths.CACHE_ROOT, help="dataset cache root (one folder per task)")
    ap.add_argument("--dr-h5-200", default=None, help="file with 200-step diff_react_2d trajectories")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    a.ckpt_root = a.ckpt_root or os.path.join(a.out_dir, "checkpoints")
    a.eval_dir = a.eval_dir or os.path.join(a.out_dir, "eval")
    os.makedirs(a.out_dir, exist_ok=True)

    train, evals = [], []
    for task in TASKS:
        for bb in BACKBONES:
            for seed in a.seeds:
                dirs = {"base": recipe(task, bb, "baseline", seed)["ckpt_dir"],
                        "both": recipe(task, bb, "asg_hybrid", seed)["ckpt_dir"]}
                for arm in ARM_FLAGS:
                    cmd, dirs[arm] = train_job(a, task, bb, arm, seed)
                    train.append((f"{task}__{bb}__{arm}__s{seed}", cmd))
                for arm in ("base", "both", "phys_only", "anchor_only"):
                    best, final = (os.path.join(dirs[arm], f) for f in ("best_model.pt", "final_model.pt"))
                    sel = f"$([ -f {best} ] && echo {best} || echo {final})"
                    for tag, ckpt in (("sel", sel), ("final", final)):
                        name = f"{task}__{bb}__{arm}__s{seed}__{tag}"
                        evals.append((name, eval_job(a, task, bb, name, ckpt)))

    for fname, jobs in (("train_jobs.tsv", train), ("eval_jobs.tsv", evals)):
        path = os.path.join(a.out_dir, fname)
        with open(path, "w") as f:
            for name, cmd in jobs:
                f.write(f"{name}\t{cmd}\n")
        print(f"wrote {path} ({len(jobs)} jobs)")


if __name__ == "__main__":
    main()
