"""Helpers of the experiment scripts: job commands, and the command-line entry points and
tables shared by fixed_step/ and step_conditioned/."""
import argparse
import csv
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np

from setup import paths

REPO_ROOT = paths.REPO_ROOT
VARMAP = {"baseline": "baseline", "asg": "asg_hybrid", "finetune": "asg_finetuned"}
PDE = {"advection_1d": "Advection-1D", "burgers_1d": "Burgers-1D", "cfd_1d": "CFD-1D",
       "cfd_2d": "NS-2D", "diff_react_2d": "Diff-React-2D", "diff_sorp_1d": "Diff-Sorp-1D"}
BB = {"fno": "FNO", "rno": "RNO", "tc_conv": "TC-Conv"}
LABEL = {"baseline": "Baseline", "asg_hybrid": "ASG-Hyb", "asg_finetuned": "ASG-FT"}


def gmean(x):
    """Geometric mean over the finite positive entries."""
    x = np.asarray(x, dtype=np.float64)
    x = x[(x > 0) & np.isfinite(x)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def gpu_job(cmd, python="python"):
    """A recipe command as a run.gpu_pool job: runs from the repository root on the slot's GPU."""
    cmd = cmd.replace("python -m run.train_physics", "python -m run.train_physics --gpu {gpu}")
    cmd = cmd.replace("python -m", f"{python} -m")
    return f"cd {REPO_ROOT} && export CUDA_VISIBLE_DEVICES={{gpu}} && {cmd}"


def set_epochs(cmd, epochs):
    """Replace the epoch count of every phase of a recipe command."""
    if epochs is None:
        return cmd
    phases = []
    for phase in cmd.split(" && "):
        if "--epochs" in phase:
            phases.append(re.sub(r"--epochs \d+", f"--epochs {epochs}", phase))
        else:
            phases.append(phase + f" --epochs {epochs}")
    return " && ".join(phases)


def waves(recipe, cells, seed, epochs=None, models=None, variants=None):
    """(wave 1, wave 2) lists of (name, command); wave 2 holds the runs that start from a
    checkpoint of wave 1."""
    methods = set(VARMAP.get(v, v) for v in variants) if variants else None
    w1, w2 = [], []
    for task, bb, method in cells:
        if models and bb not in models:
            continue
        if methods and method not in methods:
            continue
        cmd = set_epochs(recipe(task, bb, method, seed)["cmd"], epochs)
        fine = ("--init-ckpt " in cmd) and ("--init-ckpt scratch" not in cmd)
        (w2 if fine else w1).append((f"{task}__{bb}__{method}__s{seed}", cmd))
    return w1, w2


def train_all_main(doc, regime, recipe, cells):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the epoch count of every cell (for a quick test of the pipeline)")
    ap.add_argument("--models", nargs="+", default=None, help="subset of {fno rno tc_conv}")
    ap.add_argument("--variants", nargs="+", default=None, choices=list(VARMAP),
                    help="subset of {baseline asg finetune} (default: all)")
    ap.add_argument("--run", action="store_true", help="run the commands with run.gpu_pool instead of printing them")
    ap.add_argument("--gpus", nargs="+", default=["0"])
    ap.add_argument("--per-gpu", type=int, default=1, help="concurrent jobs per GPU")
    ap.add_argument("--jobs-dir", default=os.path.join(paths.OUT_ROOT, "jobs", regime),
                    help="job files and job logs are written here")
    a = ap.parse_args()
    w1, w2 = waves(recipe, list(cells), a.seed, a.epochs, a.models, a.variants)
    if not a.run:
        print(f"# wave 1 ({len(w1)}): baselines and from-scratch ASG")
        print("\n".join(c for _, c in w1))
        print(f"\n# wave 2 ({len(w2)}): fine-tuning")
        print("\n".join(c for _, c in w2))
        return
    os.makedirs(a.jobs_dir, exist_ok=True)
    for i, w in enumerate((w1, w2), 1):
        if not w:
            continue
        jf = os.path.join(a.jobs_dir, f"seed{a.seed}_wave{i}.tsv")
        with open(jf, "w") as f:
            for name, cmd in w:
                f.write(f"{name}\t{gpu_job(cmd, sys.executable)}\n")
        print(f"[train_all] wave {i}: {len(w)} jobs", flush=True)
        subprocess.run([sys.executable, "-m", "run.gpu_pool", "--jobs", jf, "--gpus", *a.gpus,
                        "--per-gpu", str(a.per_gpu), "--log-dir",
                        os.path.join(a.jobs_dir, f"seed{a.seed}_logs")], cwd=REPO_ROOT, check=False)


def _fmt(x):
    if x != x:
        return "nan"
    if abs(x) >= 1e4:
        return f"{x:.3e}"
    return f"{x:.4f}"


def write_shard(out_dir, task, rows):
    shards = os.path.join(out_dir, "_shards")
    os.makedirs(shards, exist_ok=True)
    with open(os.path.join(shards, f"{task}.csv"), "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[{task}] wrote shard ({len(rows)} rows)", flush=True)


def merge(out_dir, tasks):
    """Combine the per-task shards into rollout_perstep.csv and summary_{100,200}steps.csv."""
    perstep_rows = [("task", "backbone", "method", "step", "rel_l2")]
    data = {}
    for task in tasks:
        p = os.path.join(out_dir, "_shards", f"{task}.csv")
        if not os.path.isfile(p):
            print(f"  (no shard for {task})")
            continue
        with open(p) as f:
            for row in csv.reader(f):
                perstep_rows.append(tuple(row))
                data.setdefault((row[0], row[1], row[2]), []).append((int(row[3]), float(row[4])))
    with open(os.path.join(out_dir, "rollout_perstep.csv"), "w", newline="") as f:
        csv.writer(f).writerows(perstep_rows)
    print(f"wrote rollout_perstep.csv ({len(perstep_rows) - 1} rows)")
    for horizon in (100, 200):
        rows = [("task", "backbone", "method", "n_steps", "gmean", "final_step")]
        for (task, bb, method), pairs in sorted(data.items()):
            pairs.sort()
            vals = np.array([v for step, v in pairs if step <= horizon], dtype=np.float64)
            rows.append((task, bb, method, len(vals), _fmt(gmean(vals)), _fmt(float(vals[-1]))))
        out = os.path.join(out_dir, f"summary_{horizon}steps.csv")
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        print(f"wrote {out} ({len(rows) - 1} rows)")


def eval_all_main(doc, regime, run_task, tasks):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=tasks)
    ap.add_argument("--merge", action="store_true", help="combine the per-task shards into the result CSVs")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt-root", default=None,
                    help="read checkpoints from <ckpt-root>/<task>/<backbone>/<method>/ instead of the "
                         "folders recipe.py trains into")
    ap.add_argument("--cache-root", default=paths.CACHE_ROOT, help="dataset cache root (one folder per task)")
    ap.add_argument("--dr-h5-200", default=None,
                    help="file with 200-step diff_react_2d trajectories; without it diff_react_2d is "
                         "rolled out for the 100 steps of the PDEBench file")
    ap.add_argument("--out-dir", default=None, help=f"default: <ASG_OUT_ROOT>/eval/{regime}/seed_<seed>")
    a = ap.parse_args()
    if a.out_dir is None:
        a.out_dir = os.path.join(paths.OUT_ROOT, "eval", regime, f"seed_{a.seed}")
    if a.merge:
        merge(a.out_dir, tasks)
    elif a.task:
        run_task(a)
    else:
        sys.exit("need --task or --merge")


def _cell(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def tex_table(G, NS, methods, rows, caption, label):
    def fmt(v):
        x = _cell(v)
        if x is None:
            return "--"
        return r"$>\!10^4$" if x >= 1e4 else f"{x:.3f}"

    cols = "l l r " + " ".join("r" for _ in methods)
    out = [r"\begin{table}[t]\centering", r"\small", rf"\caption{{{caption}}}",
           rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
           "PDE & Backbone & $n$ & " + " & ".join(label[m] for m in methods) + r" \\", r"\midrule"]
    prev = None
    for t, bb in rows:
        if prev is not None and t != prev:
            out.append(r"\midrule")
        prev = t
        cells = " & ".join(fmt(G[(t, bb)].get(m)) for m in methods)
        out.append(f"{PDE[t]} & {BB[bb]} & {NS.get(t, '')} & {cells} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def md_table(G, NS, methods, rows, caption, label):
    def fmt(v):
        x = _cell(v)
        if x is None:
            return "--"
        return ">1e4" if x >= 1e4 else f"{x:.3f}"

    out = [caption, "", "| PDE | Backbone | n | " + " | ".join(label[m] for m in methods) + " |",
           "|---|---|---:|" + "---:|" * len(methods)]
    for t, bb in rows:
        cells = " | ".join(fmt(G[(t, bb)].get(m)) for m in methods)
        out.append(f"| {PDE[t]} | {BB[bb]} | {NS.get(t, '')} | {cells} |")
    return "\n".join(out) + "\n"


def make_tables_main(doc, regime, regime_label, tasks, backbones, methods, asg_label="ASG-Hyb"):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--results-dir", default=None,
                    help=f"folder with summary_200steps.csv (default: <ASG_OUT_ROOT>/eval/{regime}/seed_<seed>)")
    ap.add_argument("--out-dir", default=None, help="default: <results-dir>/tables")
    a = ap.parse_args()
    res = a.results_dir or os.path.join(paths.OUT_ROOT, "eval", regime, f"seed_{a.seed}")
    out = a.out_dir or os.path.join(res, "tables")
    os.makedirs(out, exist_ok=True)
    G = defaultdict(dict)
    NS = {}
    with open(os.path.join(res, "summary_200steps.csv")) as f:
        for r in csv.DictReader(f):
            G[(r["task"], r["backbone"])][r["method"]] = r["gmean"]
            NS[r["task"]] = r["n_steps"]
    rows = [(t, bb) for t in tasks for bb in backbones if (t, bb) in G]
    label = dict(LABEL, asg_hybrid=asg_label)
    with open(os.path.join(out, "table_gmean.tex"), "w") as f:
        f.write(tex_table(G, NS, methods, rows,
                          f"Rollout GMean ({regime_label}, seed {a.seed}). $n$=rollout steps; $>\\!10^4$=diverged.", label))
    with open(os.path.join(out, "table_gmean.md"), "w") as f:
        f.write(md_table(G, NS, methods, rows,
                         f"Rollout GMean ({regime_label}, seed {a.seed}); n = rollout steps, >1e4 = diverged.", label))
    print(f"wrote {out}/table_gmean.tex and table_gmean.md ({len(rows)} rows)")
