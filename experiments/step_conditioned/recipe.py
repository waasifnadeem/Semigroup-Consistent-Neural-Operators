"""Training command and checkpoint folder of every step-conditioned cell (task, backbone, method).

Methods:
  baseline       one-step data loss
  asg_hybrid     ASG-Data trained from scratch (multi-jump data anchor)
  asg_finetuned  ASG fine-tuning of the baseline checkpoint

Trainers:
  run.train          baseline and multi_jump_data_cc with the registry architecture
  run.train_staged   other architectures and the fine-tuning stage

recipe(...) returns the shell command (to be run from the repository root) and the folder that
will hold best_model.pt and final_model.pt.
"""
import json
import os

from setup import paths

STEP_ROOT = os.path.join(paths.OUT_ROOT, "step", "checkpoints")
STAGED_ROOT = os.path.join(paths.OUT_ROOT, "staged_step", "checkpoints")

METHODS = ["baseline", "asg_hybrid", "asg_finetuned"]
EPOCHS = dict(advection_1d=300, burgers_1d=2000, cfd_1d=500, cfd_2d=300, diff_react_2d=400, diff_sorp_1d=500)
# Baselines of these tasks train for 1000 epochs and ASG-Data to 500 epochs in total;
# burgers_1d keeps 2000 epochs for both.
BASELINE_EPOCHS_OVERRIDE = {"advection_1d": 1000, "cfd_1d": 1000, "cfd_2d": 1000,
                            "diff_react_2d": 1000, "diff_sorp_1d": 1000}
ASG_HYBRID_TARGET = 500
ASG_HYBRID_CONT_TASKS = {"advection_1d", "cfd_1d", "cfd_2d", "diff_react_2d", "diff_sorp_1d"}

# Architecture overrides on top of the registry model_cfg. The registry-size tc_conv diverges
# on burgers_1d, cfd_1d and cfd_2d.
BIG_CFG = {
    ("cfd_1d", "fno"):        dict(modes=48, width=128),
    ("diff_react_2d", "fno"): dict(modes_x=20, modes_y=20, modes=20, width=64),
    ("diff_react_2d", "rno"): dict(modes_x=20, modes_y=20, modes=20, width=64),
    ("cfd_2d", "tc_conv"):    dict(width=96, n_layers=6),
    ("burgers_1d", "tc_conv"): dict(width=96, n_layers=6),
    ("cfd_1d", "tc_conv"):    dict(width=96, n_layers=6),
}


def dim_short(task):
    """('1d', 'advection') for 'advection_1d'."""
    return task[-2:], task[:-3]


def _extra(cfg):
    return "--extra-cfg '" + json.dumps(cfg, separators=(",", ":")) + "'"


def _sd(root, dim, short, bb, variant, seed):
    d = os.path.join(root, dim, short, bb, variant)
    return os.path.join(d, "seeds", f"seed_{seed}") if seed is not None else d


def recipe(task, bb, method, seed=1):
    """{'cmd': shell command, 'ckpt_dir': folder the command writes its checkpoints to}."""
    dim, short = dim_short(task)
    E = EPOCHS[task]
    big = (task, bb) in BIG_CFG
    ax = _extra(BIG_CFG[(task, bb)]) if big else ""

    def staged(variant, epochs, extra="", init="scratch"):
        cmd = (f"python -m run.train_staged --task {task} --model {bb} --mode step --stage asg "
               f"--init-ckpt {init} --out-variant {variant} --epochs {epochs} {extra} --seed {seed}")
        return dict(cmd=cmd, ckpt_dir=_sd(STAGED_ROOT, dim, short, bb, variant, seed))

    def staged_baseline(variant, epochs, extra=""):
        cmd = (f"python -m run.train_staged --task {task} --model {bb} --mode step --stage baseline "
               f"--init-ckpt scratch --out-variant {variant} --epochs {epochs} {extra} --seed {seed}")
        return dict(cmd=cmd, ckpt_dir=_sd(STAGED_ROOT, dim, short, bb, variant, seed))

    def generic(variant, epochs=None):
        ex = f" --epochs {epochs}" if epochs is not None else ""
        cmd = f"python -m run.train --task {task} --mode step --variant {variant} --models {bb} --seed {seed}{ex}"
        return dict(cmd=cmd, ckpt_dir=_sd(STEP_ROOT, dim, short, bb, variant, seed))

    BE = BASELINE_EPOCHS_OVERRIDE.get(task)
    AE = ASG_HYBRID_TARGET if task in ASG_HYBRID_CONT_TASKS else E

    if method == "baseline":
        return staged_baseline("baseline_bigger", BE or E, ax) if big else generic("baseline", epochs=BE)

    if method == "asg_hybrid":
        if (task, bb) == ("cfd_1d", "tc_conv"):
            # Training this cell from scratch diverges at some seeds; it is started from the
            # baseline of the same architecture instead.
            base = _sd(STAGED_ROOT, dim, short, bb, "baseline_bigger", seed)
            return staged("asg_bigger", AE, f"--lambda-cc 0.1 --ramp-epochs 100 {ax}", init=os.path.join(base, "best_model.pt"))
        return staged("asg_bigger", AE, ax) if big else generic("multi_jump_data_cc", epochs=(AE if task in ASG_HYBRID_CONT_TASKS else None))

    if method == "asg_finetuned":
        if big:
            base = _sd(STAGED_ROOT, dim, short, bb, "baseline_bigger", seed)
            gentle = "--lambda-cc 0.2 --ramp-epochs 50" if (task, bb) != ("cfd_2d", "tc_conv") else ""
            return staged("hybrid_ft_bigger", max(100, E // 4), f"{gentle} {ax}", init=os.path.join(base, "best_model.pt"))
        base = _sd(STEP_ROOT, dim, short, bb, "baseline", seed)
        return staged("hybrid_ft100", 100, init=os.path.join(base, "best_model.pt"))

    raise ValueError(f"no recipe for {task}/{bb}/{method}")
