"""Draw the result figures of the README.

  python experiments/make_figures.py

The rollout figures read the per-step errors that eval_all.py of the two main-table folders
writes to <ASG_OUT_ROOT>/eval/<regime>/seed_<N>/rollout_perstep.csv for seeds 0, 1, 2. The
ablation figure reads experiments/physics_ablation/results/physics_ablation.json. Output:
figures/rollout_fixed_step.png, figures/rollout_step_conditioned.png, figures/physics_ablation.png.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from setup import paths

FIG = os.path.join(ROOT, "figures")
SEEDS = (0, 1, 2)
TASKS = [("advection_1d", "Adv-1D"), ("burgers_1d", "Burgers-1D"), ("cfd_1d", "CFD-1D"),
         ("diff_sorp_1d", "DS-1D"), ("cfd_2d", "NS-2D"), ("diff_react_2d", "DR-2D")]
BACKBONES = [("fno", "FNO"), ("rno", "RNO"), ("tc_conv", "TC-Conv")]
GREY, BLUE, ORANGE = "#666666", "#257de0", "#f47230"
CLIP = 1e2

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def read_curves(regime):
    curves = defaultdict(dict)
    for seed in SEEDS:
        path = os.path.join(paths.OUT_ROOT, "eval", regime, f"seed_{seed}", "rollout_perstep.csv")
        rows = defaultdict(list)
        with open(path) as f:
            for r in csv.DictReader(f):
                rows[(r["task"], r["backbone"], r["method"])].append((int(r["step"]), float(r["rel_l2"])))
        for key, pts in rows.items():
            curves[key][seed] = np.array([v for _, v in sorted(pts)])
    return curves


def seed_mean(per_seed):
    n = min(len(v) for v in per_seed.values())
    stack = np.stack([v[:n] for v in per_seed.values()])
    stack = np.where(np.isfinite(stack) & (stack > 0), stack, np.nan)
    return np.exp(np.nanmean(np.log(stack), axis=0)), np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)


def rollout_figure(regime, asg_label, title, name):
    curves = read_curves(regime)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=False)
    for ax, (task, label) in zip(axes.ravel(), TASKS):
        for method, text, color, style in (("baseline", "Baseline", GREY, "--"),
                                           ("asg_hybrid", asg_label, BLUE, "-")):
            mean, low, high = seed_mean(curves[(task, "fno", method)])
            steps = np.arange(1, len(mean) + 1)
            ax.fill_between(steps, np.clip(low, None, CLIP), np.clip(high, None, CLIP),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(steps, np.clip(mean, None, CLIP), style, color=color, linewidth=2, label=text)
        ax.set_yscale("log")
        ax.set_title(label, fontsize=10)
        ax.grid(True, which="major")
        ax.set_xlabel("rollout step")
    for ax in axes[:, 0]:
        ax.set_ylabel("relative $L_2$ error")
    axes[0, 0].legend(frameon=False, loc="best")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=160)
    plt.close(fig)


def ablation_figure():
    path = os.path.join(ROOT, "experiments", "physics_ablation", "results", "physics_ablation.json")
    with open(path) as f:
        data = json.load(f)
    arms = [("base", "Baseline", GREY), ("phys_only", "Residual only", "#f2a600"),
            ("anchor_only", "Anchor only", ORANGE), ("both", "Both (ASG-Hyb)", BLUE)]
    cells = [(t, tl, b, bl) for t, tl in (("diff_sorp_1d", "DS-1D"), ("cfd_2d", "NS-2D"),
                                         ("diff_react_2d", "DR-2D"))
             for b, bl in (("fno", "FNO"), ("rno", "RNO"))]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    width = 0.19
    for j, (arm, text, color) in enumerate(arms):
        for i, (task, _, backbone, _) in enumerate(cells):
            vals = [data[f"{task}|{backbone}|{arm}|sel|{s}"] for s in SEEDS]
            x = i + (j - 1.5) * (width + 0.02)
            ax.bar(x, np.mean(vals), width, color=color, label=text if i == 0 else None)
            ax.plot([x] * len(vals), vals, "o", color="#191919", markersize=2.5, alpha=0.6)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{tl}\n{bl}" for _, tl, _, bl in cells])
    ax.set_ylabel("rollout GMean")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "physics_ablation.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    os.makedirs(FIG, exist_ok=True)
    for regime, label, title in (("fixed_step", "ASG-Hyb", "Fixed-step operators (FNO), three seeds"),
                                 ("step_conditioned", "ASG-Data",
                                  "Step-conditioned operators (FNO), three seeds")):
        try:
            rollout_figure(regime, label, title, f"rollout_{regime}.png")
        except FileNotFoundError as err:
            print(f"skipping rollout_{regime}.png: {err.filename} not found")
    ablation_figure()
