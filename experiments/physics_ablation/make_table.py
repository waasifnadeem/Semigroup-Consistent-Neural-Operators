"""Build the residual / anchor ablation table.

Input is either the folder of per-step arrays written by the evaluation jobs of gen_jobs.py
(<task>__<backbone>__<arm>__s<seed>__<sel|final>__perstep<N>.npy) or a JSON file that maps
"<task>|<backbone>|<arm>|<sel|final>|<seed>" to a GMean. The metric is the geometric mean of
the per-step relative L2 error over the finite positive steps of the rollout.

Arms: base (one-step data loss), phys_only (Crank-Nicolson residual), anchor_only (hybrid
anchor), both (ASG-Hyb). "sel" is best_model.pt where the run wrote one and final_model.pt
otherwise; "final" is final_model.pt.

Writes <out>.md and <out>.json (the GMean values behind the table).

  python experiments/physics_ablation/make_table.py --npy-dir <eval dir> --out physics_ablation
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import gmean

TASKS = [("cfd_2d", "NS-2D"), ("diff_react_2d", "DR-2D"), ("diff_sorp_1d", "DS-1D")]
BACKBONES = [("fno", "FNO"), ("rno", "RNO")]
ARMS = [("base", "Baseline"), ("phys_only", "Residual only"), ("anchor_only", "Anchor only"),
        ("both", "Anchor + residual")]
SELECTIONS = [("sel", "the selected checkpoint (best_model.pt where the run wrote one, else final_model.pt)"),
              ("final", "final_model.pt")]
NAME = re.compile(r"^(?P<task>.+_[12]d)__(?P<bb>.+)__(?P<arm>base|phys_only|anchor_only|both)"
                  r"__s(?P<seed>\d+)__(?P<sel>sel|final)__perstep\d+\.npy$")


def from_arrays(npy_dir):
    values = {}
    for path in sorted(glob.glob(os.path.join(npy_dir, "*.npy"))):
        m = NAME.match(os.path.basename(path))
        if m:
            values["|".join(m.group("task", "bb", "arm", "sel", "seed"))] = gmean(np.load(path))
    return values


def fmt(x):
    if x is None or x != x:
        return "--"
    return f"{x:.3e}" if abs(x) >= 1e4 else f"{x:.4f}"


def build(values, dr_steps):
    seeds = sorted({int(k.split("|")[4]) for k in values})
    lines = ["GMean of the per-step relative L2 error of the fixed-step rollout "
             f"(NS-2D: 20 steps; DR-2D: {dr_steps} steps; DS-1D: 200 steps). "
             "\"Mean\" is the arithmetic mean over the seeds.", ""]
    for sel, sel_label in SELECTIONS:
        lines += [f"Evaluated at {sel_label}:", "",
                  "| Task | Backbone | Seed | " + " | ".join(label for _, label in ARMS) + " |",
                  "|---|---|---|" + "---:|" * len(ARMS)]
        for task, task_label in TASKS:
            for bb, bb_label in BACKBONES:
                per_arm = {arm: [values.get(f"{task}|{bb}|{arm}|{sel}|{s}") for s in seeds] for arm, _ in ARMS}
                if all(v is None for vs in per_arm.values() for v in vs):
                    continue
                means = []
                for arm, _ in ARMS:
                    vs = [v for v in per_arm[arm] if v is not None]
                    means.append(float(np.mean(vs)) if vs else None)
                lines.append(f"| {task_label} | {bb_label} | mean | " + " | ".join(fmt(m) for m in means) + " |")
                for i, s in enumerate(seeds):
                    lines.append(f"| | | {s} | " + " | ".join(fmt(per_arm[arm][i]) for arm, _ in ARMS) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--npy-dir", help="folder with the per-step arrays of the evaluation jobs")
    src.add_argument("--gmean-json", help="JSON file with the GMean per task|backbone|arm|sel-or-final|seed")
    ap.add_argument("--out", default="physics_ablation", help="output path without extension")
    ap.add_argument("--dr-steps", type=int, default=200,
                    help="rollout length of diff_react_2d stated in the caption (100 without the 200-step file)")
    a = ap.parse_args()
    if a.npy_dir:
        values = from_arrays(a.npy_dir)
    else:
        with open(a.gmean_json) as f:
            values = json.load(f)
    if not values:
        sys.exit("no values found")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".md", "w") as f:
        f.write(build(values, a.dr_steps))
    with open(a.out + ".json", "w") as f:
        json.dump(dict(sorted(values.items())), f, indent=1)
    print(f"wrote {a.out}.md and {a.out}.json ({len(values)} values)")


if __name__ == "__main__":
    main()
