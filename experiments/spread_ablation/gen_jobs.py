"""Write the job files of the route-spread ablation of the step-conditioned objective.

The ablation retrains multi_jump_data_cc cells with --lambda-spread 0 and pairs each run, by
seed, with the main-table run trained at the default weight 0.1 (the partner). Each new run
repeats the epoch schedule of its partner, read from the partner's training log: a partner
trained in one stage is repeated in one stage, a partner that was resumed and extended (which
also changes the step learning-rate schedule) is repeated with the same stages. One partner is
retrained at 0.1 as a reproducibility check. A staged job restarts its first stage from scratch
when the pool reruns it.

  jobs.tsv       training jobs, outputs under <out-root>/runs/{spr0,spr0p1}
  eval_jobs.tsv  run.eval_step on best_model.pt and final_model.pt of the new runs and of the
                 partners, outputs under <out-root>/eval; each job passes the run's training log
                 so that the best epoch and the stages reach the table

The partners are the multi_jump_data_cc runs of run.train under --partner-root (default
<ASG_OUT_ROOT>/step); they have to be trained first.

  python experiments/spread_ablation/gen_jobs.py
  python -m run.gpu_pool --jobs <out-root>/jobs.tsv --gpus 0 1 --log-dir <out-root>/logs/train
  python -m run.gpu_pool --jobs <out-root>/eval_jobs.tsv --gpus 0 1 --log-dir <out-root>/logs/eval
  python experiments/spread_ablation/make_table.py --eval-dir <out-root>/eval --out-dir <out-root>/tables
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from setup import paths

CELLS = [("advection_1d", "fno"), ("burgers_1d", "fno"), ("diff_sorp_1d", "fno"),
         ("cfd_2d", "fno"), ("cfd_1d", "rno"), ("diff_react_2d", "tc_conv")]
RERUN = ("advection_1d", "fno", 1)
EVAL_STEPS = dict(advection_1d=200, burgers_1d=200, cfd_1d=100, cfd_2d=20,
                  diff_react_2d=200, diff_sorp_1d=200)
VARIANT = "multi_jump_data_cc"


def dim_short(task):
    return task[-2:], task[:-3]


def ckpt_dir(root, task, bb, seed):
    dim, short = dim_short(task)
    return os.path.join(root, "checkpoints", dim, short, bb, VARIANT, "seeds", f"seed_{seed}")


def train_log(root, task, bb, seed):
    dim, short = dim_short(task)
    return os.path.join(root, "logs", f"{dim}_{short}", "seeds", f"seed_{seed}",
                        f"{bb}__{VARIANT}.log")


def partner_stages(root, task, bb, seed):
    """Epoch targets of the successive training stages recorded in the partner's log."""
    log = train_log(root, task, bb, seed)
    stages, resumed, last = [], [], None
    pending = None
    with open(log, errors="replace") as f:
        for line in f:
            m = re.search(r"Resumed .* from epoch (\d+)", line)
            if m:
                pending = int(m.group(1))
            m = re.match(r"\s+epochs=(\d+) ", line)
            if m:
                stages.append(int(m.group(1)))
                resumed.append(pending)
                pending = None
            m = re.match(r"\[\s*(\d+)/(\d+)\]", line)
            if m:
                last = (int(m.group(1)), int(m.group(2)))
    if not stages or resumed[0] is not None or last != (stages[-1], stages[-1]):
        raise RuntimeError(f"unexpected training history in {log}: stages={stages} "
                           f"resumed={resumed} last={last}")
    for prev, res in zip(stages[:-1], resumed[1:]):
        if res != prev:
            raise RuntimeError(f"stage boundaries do not match in {log}: {stages} {resumed}")
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partner-root", default=os.path.join(paths.OUT_ROOT, "step"),
                    help="output root of run.train --mode step holding the lambda_spread=0.1 checkpoints and logs")
    ap.add_argument("--cache-root", default=paths.CACHE_ROOT, help="dataset caches, one folder per task")
    ap.add_argument("--out-root", default=os.path.join(paths.OUT_ROOT, "spread_ablation"),
                    help="job files, runs/ and eval/ are placed here")
    ap.add_argument("--dr-h5-200", default=None,
                    help="200-step diff_react_2d file; without it that task is evaluated on the 100-step cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    env = f"cd {paths.REPO_ROOT} && CUDA_VISIBLE_DEVICES={{gpu}} {a.python}"
    runs = {"spr0": os.path.join(a.out_root, "runs", "spr0"),
            "spr0p1": os.path.join(a.out_root, "runs", "spr0p1")}
    eval_dir = os.path.join(a.out_root, "eval")

    def train(task, bb, seed, lam, root):
        cmds = []
        for i, epochs in enumerate(partner_stages(a.partner_root, task, bb, seed)):
            cmds.append(
                f"{env} -m run.train --task {task} --mode step --variant {VARIANT} "
                f"--models {bb} --seed {seed} --epochs {epochs} --lambda-spread {lam} "
                f"--out-root {root} --cache-dir {os.path.join(a.cache_root, task)}"
                + (" --no-resume" if i == 0 else ""))
        return " && ".join(cmds)

    def evaluate(task, bb, seed, arm, lam, root, kind):
        tag = {"partner": "spr0p1", "ablation": "spr0", "rerun": "spr0p1rerun"}[arm]
        name = f"{task}__{bb}__{tag}__s{seed}__{kind}"
        steps = EVAL_STEPS[task]
        if task == "diff_react_2d" and a.dr_h5_200:
            data = f"--h5 {a.dr_h5_200}"
        else:
            steps = min(steps, 100) if task == "diff_react_2d" else steps
            data = f"--cache-dir {os.path.join(a.cache_root, task)}"
        return name, (
            f"{env} -m run.eval_step --task {task} --backbone {bb} "
            f"--ckpt {os.path.join(ckpt_dir(root, task, bb, seed), kind + '_model.pt')} "
            f"--steps {steps} {data} --out-dir {eval_dir} --name {name} "
            f"--train-log {train_log(root, task, bb, seed)} "
            f"--meta arm={arm} lambda_spread={lam} seed={seed} ckpt={kind}")

    jobs, evals = [], []
    for task, bb in CELLS:
        for seed in a.seeds:
            jobs.append((f"{task}__{bb}__spr0__s{seed}", train(task, bb, seed, "0", runs["spr0"])))
            for kind in ("best", "final"):
                evals.append(evaluate(task, bb, seed, "partner", "0.1", a.partner_root, kind))
                evals.append(evaluate(task, bb, seed, "ablation", "0", runs["spr0"], kind))
    task, bb, seed = RERUN
    jobs.append((f"{task}__{bb}__spr0p1rerun__s{seed}", train(task, bb, seed, "0.1", runs["spr0p1"])))
    for kind in ("best", "final"):
        evals.append(evaluate(task, bb, seed, "rerun", "0.1", runs["spr0p1"], kind))

    os.makedirs(a.out_root, exist_ok=True)
    for fname, rows in (("jobs.tsv", jobs), ("eval_jobs.tsv", evals)):
        with open(os.path.join(a.out_root, fname), "w") as f:
            for name, cmd in rows:
                f.write(f"{name}\t{cmd}\n")
        print(f"wrote {os.path.join(a.out_root, fname)} ({len(rows)} jobs)")


if __name__ == "__main__":
    main()
