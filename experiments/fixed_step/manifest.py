"""Checkpoint, architecture and rollout settings of every fixed-step cell.

build_manifest(seed) lists one entry per (task, backbone, method) whose checkpoint exists. The
checkpoint folder is the one recipe.py trains into; with ckpt_root the checkpoints are read
from <ckpt_root>/<task>/<backbone>/<method>/ instead.

Architectures other than the registry default:
  cfd_1d / fno                  modes 48, width 128
  diff_react_2d / fno, rno      modes 20, width 64
  cfd_2d / tc_conv              width 96, 6 blocks (the registry size diverges after 3 steps)

cfd_1d is trained with one model call per data snapshot (substeps = 1). The tc_conv baseline
diverges in that setting, so its baseline and its fine-tuned model use 4 calls per snapshot and
are rolled out with 4.

Rollout length is limited by the data: 200 steps for advection_1d, burgers_1d, diff_sorp_1d,
100 for cfd_1d, 20 for cfd_2d. diff_react_2d has 100 steps in the PDEBench file; with a file
of 200-step trajectories (dr_h5_200) it is rolled out for 200.
"""
import os

from experiments.fixed_step.recipe import METHODS, dim_short, recipe

SUBSTEPS_OVERRIDE = {("cfd_1d", "tc_conv", "baseline"): 4,
                     ("cfd_1d", "tc_conv", "asg_finetuned"): 4}

BACKBONES = ["fno", "rno", "tc_conv"]

TASK_INFO = {
    "advection_1d":  dict(channels=1, max_steps=200, substeps=1,
                          cfg=dict(modes=32, width=64, n_layers=4)),
    "burgers_1d":    dict(channels=1, max_steps=200, substeps=1,
                          cfg=dict(modes=32, width=64, n_layers=4)),
    "cfd_1d":        dict(channels=3, max_steps=100, substeps=1,
                          cfg=dict(modes=32, width=64, n_layers=4)),
    "cfd_2d":        dict(channels=4, max_steps=20, substeps=1,
                          cfg=dict(modes_x=20, modes_y=20, modes=20, width=32, n_layers=4)),
    "diff_react_2d": dict(channels=2, max_steps=200, substeps=1,
                          cfg=dict(modes_x=12, modes_y=12, modes=12, width=32, n_layers=4)),
    "diff_sorp_1d":  dict(channels=1, max_steps=200, substeps=1,
                          cfg=dict(modes=32, width=64, n_layers=4, use_grid=True)),
}
TASKS = list(TASK_INFO.keys())
# Tasks whose rollout beyond 100 steps needs a separate file of longer trajectories.
LONG_FILE_TASKS = ["diff_react_2d"]

CFD1D_FNO_BIG = dict(modes=48, width=128, n_layers=4)
DR_BIG = dict(modes_x=20, modes_y=20, modes=20, width=64, n_layers=4)
CFD2D_TC_BIG = dict(modes_x=20, modes_y=20, modes=20, width=96, n_layers=6)


def cfg_for(task, backbone):
    if task == "cfd_1d" and backbone == "fno":
        return dict(CFD1D_FNO_BIG)
    if task == "diff_react_2d" and backbone in ("fno", "rno"):
        return dict(DR_BIG)
    if task == "cfd_2d" and backbone == "tc_conv":
        return dict(CFD2D_TC_BIG)
    return dict(TASK_INFO[task]["cfg"])


def max_steps(task, dr_h5_200=None):
    n = TASK_INFO[task]["max_steps"]
    if task in LONG_FILE_TASKS and not dr_h5_200:
        n = min(n, 100)
    return n


def cells():
    """All (task, backbone, method), whether or not a checkpoint exists."""
    for task in TASKS:
        for backbone in BACKBONES:
            for method in METHODS:
                yield task, backbone, method


def build_manifest(seed=1, ckpt_root=None, dr_h5_200=None):
    entries = []
    for task, backbone, method in cells():
        info = TASK_INFO[task]
        dim, short = dim_short(task)
        if ckpt_root:
            src = os.path.join(ckpt_root, task, backbone, method)
        else:
            src = recipe(task, backbone, method, seed)["ckpt_dir"]
        best = os.path.join(src, "best_model.pt")
        if not os.path.isfile(best):
            best = os.path.join(src, "final_model.pt")
        if not os.path.isfile(best):
            continue
        entries.append(dict(
            task=task, backbone=backbone, method=method, src_dir=src, best=best,
            final=os.path.join(src, "final_model.pt"),
            cfg=cfg_for(task, backbone),
            dim=dim, short=short,
            substeps=SUBSTEPS_OVERRIDE.get((task, backbone, method), info["substeps"]),
            max_steps=max_steps(task, dr_h5_200),
            h5_200=dr_h5_200 if task in LONG_FILE_TASKS else None,
            channels=info["channels"],
        ))
    return entries
