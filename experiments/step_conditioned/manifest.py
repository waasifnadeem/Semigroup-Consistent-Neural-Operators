"""Checkpoint, architecture and rollout settings of every step-conditioned cell.

The models take the step size as an additional input; rollouts use delta_steps = 1.0.
build_manifest(seed) lists one entry per (task, backbone, method) whose checkpoint exists. The
checkpoint folder is the one recipe.py trains into; with ckpt_root the checkpoints are read
from <ckpt_root>/<task>/<backbone>/<method>/ instead.

The architecture is the registry model_cfg with the overrides of recipe.BIG_CFG.

Rollout length is limited by the data: 200 steps for advection_1d, burgers_1d, diff_sorp_1d,
100 for cfd_1d, 20 for cfd_2d. diff_react_2d has 100 steps in the PDEBench file; with a file
of 200-step trajectories (dr_h5_200) it is rolled out for 200.
"""
import os

from experiments.step_conditioned.recipe import BIG_CFG, METHODS, dim_short, recipe
from setup.registry import get_task

BACKBONES = ["fno", "rno", "tc_conv"]

TASK_INFO = {
    "advection_1d":  dict(channels=1, max_steps=200),
    "burgers_1d":    dict(channels=1, max_steps=200),
    "cfd_1d":        dict(channels=3, max_steps=100),
    "cfd_2d":        dict(channels=4, max_steps=20),
    "diff_react_2d": dict(channels=2, max_steps=200),
    "diff_sorp_1d":  dict(channels=1, max_steps=200),
}
TASKS = list(TASK_INFO.keys())
# Tasks whose rollout beyond 100 steps needs a separate file of longer trajectories.
LONG_FILE_TASKS = ["diff_react_2d"]


def cfg_for(task, backbone):
    c = dict(get_task(task).model_cfg)
    c.update(BIG_CFG.get((task, backbone), {}))
    return c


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
            dim=dim, short=short, substeps=1,
            max_steps=max_steps(task, dr_h5_200),
            h5_200=dr_h5_200 if task in LONG_FILE_TASKS else None,
            channels=info["channels"],
        ))
    return entries
