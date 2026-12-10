"""Training command and checkpoint folder of every fixed-step cell (task, backbone, method).

Methods:
  baseline       one-step data loss
  asg_hybrid     ASG-Hyb trained from scratch (hybrid anchor loss; with the Crank-Nicolson
                 residual for fno / rno on cfd_2d, diff_react_2d and diff_sorp_1d)
  asg_finetuned  ASG fine-tuning of the baseline checkpoint

Three trainers are used:
  run.train          baseline and hybrid_cc with the registry architecture
  run.train_staged   other architectures, other substeps, and the fine-tuning stage
  run.train_physics  the cells trained with the Crank-Nicolson residual

recipe(...) returns the shell command (to be run from the repository root) and the folder that
will hold best_model.pt and final_model.pt. Both follow the default output roots of the
trainers, so they change together with ASG_OUT_ROOT.
"""
import json
import os

from setup import paths

FIXED_ROOT = os.path.join(paths.OUT_ROOT, "fixed", "checkpoints")
STAGED_ROOT = os.path.join(paths.OUT_ROOT, "staged_fixed", "checkpoints")
PHYSICS_ROOT = os.path.join(paths.OUT_ROOT, "physics", "checkpoints")

METHODS = ["baseline", "asg_hybrid", "asg_finetuned"]
PHYSICS_HYBRID = {("cfd_2d", "fno"), ("cfd_2d", "rno"),
                  ("diff_react_2d", "fno"), ("diff_react_2d", "rno"),
                  ("diff_sorp_1d", "fno"), ("diff_sorp_1d", "rno")}
EPOCHS = dict(advection_1d=300, burgers_1d=2000, cfd_1d=500, cfd_2d=300, diff_react_2d=400, diff_sorp_1d=500)
# Baselines of these tasks train for 1000 epochs. ASG-Hyb of the same tasks trains to 500
# epochs in total.
BASELINE_EPOCHS_OVERRIDE = {"advection_1d": 1000, "cfd_2d": 1000, "diff_react_2d": 1000, "diff_sorp_1d": 1000}
ASG_HYBRID_TARGET = 500
ASG_HYBRID_CONT_TASKS = {"advection_1d", "cfd_2d", "diff_react_2d", "diff_sorp_1d"}
DR_BIG = dict(modes_x=20, modes_y=20, modes=20, width=64, n_layers=4)
CFD1D_FNO_BIG = dict(modes=48, width=128, n_layers=4)
CFD2D_TC_BIG = dict(width=96, n_layers=6)


def dim_short(task):
    """('1d', 'advection') for 'advection_1d'."""
    return task[-2:], task[:-3]


def _extra(cfg):
    return "--extra-cfg '" + json.dumps({k: v for k, v in cfg.items() if k != "state_channels"}, separators=(",", ":")) + "'"


def _sd(root, dim, short, bb, variant, seed):
    d = os.path.join(root, dim, short, bb, variant)
    return os.path.join(d, "seeds", f"seed_{seed}") if seed is not None else d


def recipe(task, bb, method, seed=1):
    """{'cmd': shell command, 'ckpt_dir': folder the command writes its checkpoints to}."""
    dim, short = dim_short(task)
    E = EPOCHS[task]

    def staged(variant, stage, epochs, extra="", init="scratch"):
        cmd = (f"python -m run.train_staged --task {task} --model {bb} --mode fixed --stage {stage} "
               f"--init-ckpt {init} --out-variant {variant} --epochs {epochs} {extra} --seed {seed}")
        return dict(cmd=cmd, ckpt_dir=_sd(STAGED_ROOT, dim, short, bb, variant, seed))

    def generic(variant, epochs=None):
        ex = f" --epochs {epochs}" if epochs is not None else ""
        cmd = f"python -m run.train --task {task} --mode fixed --variant {variant} --models {bb} --seed {seed}{ex}"
        return dict(cmd=cmd, ckpt_dir=_sd(FIXED_ROOT, dim, short, bb, variant, seed))

    BE = BASELINE_EPOCHS_OVERRIDE.get(task)

    if method == "baseline":
        if task == "cfd_1d" and bb == "tc_conv":
            return staged("baseline_ss4", "baseline", E, "--substeps 4")
        if task == "cfd_1d":
            ex = _extra(CFD1D_FNO_BIG) if bb == "fno" else ""
            return staged("baseline_ss1", "baseline", 1000, f"--substeps 1 {ex}")
        if task == "cfd_2d" and bb == "tc_conv":
            return staged("baseline_bigger", "baseline", BE or E, _extra(CFD2D_TC_BIG))
        if task == "diff_react_2d" and bb in ("fno", "rno"):
            return staged("baseline_drbig", "baseline", BE or E, _extra(DR_BIG))
        return generic("baseline", epochs=BE)

    if method == "asg_hybrid":
        if (task, bb) in PHYSICS_HYBRID:
            cell_root = f"{PHYSICS_ROOT}/{task}/{bb}"
            seed_dir = f"/seeds/seed_{seed}" if seed is not None else ""
            scratch = f"python -m run.train_physics --task {task} --backbone {bb} --variant asg --seed {seed}"
            if task == "cfd_2d":
                # 300 epochs from scratch, then continued to 500
                cont = (f"python -m run.train_physics --task {task} --backbone {bb} --variant continue "
                        f"--from-variant asg_pde --out-variant asg_pde_cont --epochs 500 --seed {seed}")
                return dict(cmd=f"{scratch} && {cont}", ckpt_dir=f"{cell_root}/asg_pde_cont{seed_dir}")
            if task == "diff_react_2d":
                # 400 epochs from scratch, then continued to 500 with horizon_M = 30
                cont = (f"python -m run.train_physics --task {task} --backbone {bb} --variant continue "
                        f"--from-variant asg_pde --out-variant asg_pde_hm30 --horizon-M 30 --epochs 500 --seed {seed}")
                return dict(cmd=f"{scratch} && {cont}", ckpt_dir=f"{cell_root}/asg_pde_hm30{seed_dir}")
            return dict(cmd=scratch, ckpt_dir=f"{cell_root}/asg_pde{seed_dir}")
        if task == "cfd_1d":
            ex = _extra(CFD1D_FNO_BIG) if bb == "fno" else ""
            return staged("hybrid_ss1", "asg", 500, f"--substeps 1 {ex}")
        if (task, bb) == ("burgers_1d", "tc_conv"):
            return staged("hybrid_scratch500", "asg", 500)
        if task == "diff_react_2d" and bb in ("fno", "rno"):
            return staged("hybrid_scratch500", "asg", 500, _extra(DR_BIG))
        if (task, bb) == ("cfd_2d", "tc_conv"):
            ep = ASG_HYBRID_TARGET if task in ASG_HYBRID_CONT_TASKS else E
            return staged("asg_bigger", "asg", ep, _extra(CFD2D_TC_BIG))
        if task in ASG_HYBRID_CONT_TASKS:
            # run.train resumes from last_checkpoint.pt, so the same command also continues a
            # run that was started with the registry epoch count.
            return generic("hybrid_cc", epochs=ASG_HYBRID_TARGET)
        return generic("hybrid_cc")

    if method == "asg_finetuned":
        if (task, bb) in (("cfd_1d", "fno"), ("cfd_1d", "rno")):
            base = _sd(STAGED_ROOT, dim, short, bb, "baseline_ss1", seed)
            ex = _extra(CFD1D_FNO_BIG) if bb == "fno" else ""
            return staged("hybrid_ft_ss1", "asg", 100, f"--substeps 1 {ex}", init=os.path.join(base, "best_model.pt"))
        if (task, bb) == ("cfd_1d", "tc_conv"):
            base = _sd(STAGED_ROOT, dim, short, bb, "baseline_ss4", seed)
            return staged("hybrid_ft_ss4", "asg", 100, "--substeps 4", init=os.path.join(base, "best_model.pt"))
        if (task, bb) == ("burgers_1d", "tc_conv"):
            # this cell reports the from-scratch hybrid_cc run of run.train
            return generic("hybrid_cc")
        if (task, bb) == ("cfd_2d", "tc_conv"):
            base = _sd(STAGED_ROOT, dim, short, bb, "baseline_bigger", seed)
            return staged("asg_ft_bigger", "asg", max(100, E // 4), f"--lambda-cc 0.2 --ramp-epochs 50 {_extra(CFD2D_TC_BIG)}",
                      init=os.path.join(base, "best_model.pt"))
        if task == "diff_react_2d" and bb in ("fno", "rno"):
            base = _sd(STAGED_ROOT, dim, short, bb, "baseline_drbig", seed)
            return staged("asg_ft_drbig", "asg", 100, _extra(DR_BIG), init=os.path.join(base, "best_model.pt"))
        base = _sd(FIXED_ROOT, dim, short, bb, "baseline", seed)
        return staged("hybrid_ft100", "asg", 100, init=os.path.join(base, "best_model.pt"))

    raise ValueError(f"no recipe for {task}/{bb}/{method}")
