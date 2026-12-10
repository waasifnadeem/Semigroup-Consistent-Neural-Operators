"""Runs of the single-launch experiment: training commands and checkpoint folders.

MST (multi-step training from a single launch) is the hybrid_cc objective with one launch per
window (--n-starts 1); ASG-Hyb uses four. Arms:

  mst            single launch, same recipe and epoch count as ASG-Hyb
  mst_match      single launch, epoch count that costs the wall-clock of 500 ASG-Hyb epochs
  mst_wall       single launch, a longer budget still
  base_matched   baseline trained for the wall-clock of the ASG-Hyb run
  mst_400, mst_500   diff_react_2d: 400 epochs, then continued to 500 with horizon_M = 30
  asg, base      cfd_1d: four launches and the baseline, both with the registry recipe of
                 run.train (the main table trains cfd_1d with run.train_staged, which has no
                 launch set)

The remaining partners are not trained here. asg, base, asg_400 and asg_500 of the other tasks
are the main-table checkpoints of experiments/fixed_step/recipe.py at the same seed, phys_only
(diff_sorp_1d) is the residual-only arm of experiments/physics_ablation.
"""
import os

from experiments.fixed_step import recipe as fixed
from setup import paths

SEEDS = (0, 1, 2)
MAIN_TASKS = ("advection_1d", "burgers_1d", "diff_sorp_1d")
PAIR_BACKBONES = ("fno", "rno")
# Epoch counts of the longer budgets; None keeps the recipe value.
EPOCHS = {"mst": {"advection_1d": 500, "burgers_1d": None},
          "mst_match": {"advection_1d": 1210, "diff_sorp_1d": 1230},
          "mst_wall": {"advection_1d": 2500, "diff_sorp_1d": 1600},
          "base_matched": {"advection_1d": 8407, "burgers_1d": 25139, "diff_sorp_1d": 19420}}
DEFAULT_ROOT = os.path.join(paths.OUT_ROOT, "single_launch")
DEFAULT_PHYS_ONLY_ROOT = os.path.join(paths.OUT_ROOT, "physics_ablation", "checkpoints")


def _generic(root, arm, task, bb, variant, seed, flags):
    dim, short = fixed.dim_short(task)
    out_root = os.path.join(root, arm)
    cmd = (f"python -m run.train --task {task} --mode fixed --variant {variant} --models {bb} "
           f"--seed {seed} --out-root {out_root} {flags}").rstrip()
    return cmd, os.path.join(out_root, "checkpoints", dim, short, bb, variant, "seeds", f"seed_{seed}")


def _physics(root, task, bb, out_variant, seed, flags):
    out_root = os.path.join(root, "physics")
    cmd = (f"python -m run.train_physics --task {task} --backbone {bb} --out-root {out_root} "
           f"--seed {seed} --n-starts 1 --out-variant {out_variant} {flags}").rstrip()
    return cmd, os.path.join(out_root, task, bb, out_variant, "seeds", f"seed_{seed}")


def runs(root=DEFAULT_ROOT, phys_only_root=DEFAULT_PHYS_ONLY_ROOT, seeds=SEEDS):
    """Yield (arm, task, backbone, seed, checkpoint_dir, command); command is None for the runs
    that belong to another experiment."""
    for task in MAIN_TASKS:
        for s in seeds:
            yield "base", task, "fno", s, fixed.recipe(task, "fno", "baseline", s)["ckpt_dir"], None
            yield "asg", task, "fno", s, fixed.recipe(task, "fno", "asg_hybrid", s)["ckpt_dir"], None
            if task == "diff_sorp_1d":
                cmd, d = _physics(root, task, "fno", "asg_pde_mst", s, "--variant asg")
                yield "mst", task, "fno", s, d, cmd
                yield ("phys_only", task, "fno", s,
                       os.path.join(phys_only_root, task, "fno", "phys_only", "seeds", f"seed_{s}"), None)
            else:
                ep = EPOCHS["mst"][task]
                cmd, d = _generic(root, "mst", task, "fno", "hybrid_cc", s,
                                  (f"--epochs {ep} " if ep else "") + "--n-starts 1")
                yield "mst", task, "fno", s, d, cmd
            cmd, d = _generic(root, "base_matched", task, "fno", "baseline", s,
                              f"--epochs {EPOCHS['base_matched'][task]} --no-resume")
            yield "base_matched", task, "fno", s, d, cmd
    for s in seeds:
        for arm in ("mst_match", "mst_wall"):
            cmd, d = _generic(root, arm, "advection_1d", "fno", "hybrid_cc", s,
                              f"--epochs {EPOCHS[arm]['advection_1d']} --n-starts 1 --no-resume")
            yield arm, "advection_1d", "fno", s, d, cmd
            cmd, d = _physics(root, "diff_sorp_1d", "fno", f"asg_pde_{arm}", s,
                              f"--variant asg --epochs {EPOCHS[arm]['diff_sorp_1d']}")
            yield arm, "diff_sorp_1d", "fno", s, d, cmd
        for bb in PAIR_BACKBONES:
            for arm, n_starts in (("mst", 1), ("asg", 4)):
                cmd, d = _generic(root, "mst" if arm == "mst" else "asg4", "cfd_1d", bb, "hybrid_cc", s,
                                  f"--n-starts {n_starts}")
                yield arm, "cfd_1d", bb, s, d, cmd
            if bb == "fno":
                cmd, d = _generic(root, "base", "cfd_1d", bb, "baseline", s, "")
                yield "base", "cfd_1d", bb, s, d, cmd
            first, d400 = _physics(root, "diff_react_2d", bb, "asg_pde_mst", s, "--variant asg")
            cont, d500 = _physics(root, "diff_react_2d", bb, "asg_pde_mst_hm30", s,
                                  "--variant continue --from-variant asg_pde_mst --horizon-M 30 --epochs 500")
            yield "mst_400", "diff_react_2d", bb, s, d400, f"{first} && {cont}"
            yield "mst_500", "diff_react_2d", bb, s, d500, None
            d = fixed.recipe("diff_react_2d", bb, "asg_hybrid", s)["ckpt_dir"]
            yield "asg_400", "diff_react_2d", bb, s, d.replace("asg_pde_hm30", "asg_pde"), None
            yield "asg_500", "diff_react_2d", bb, s, d, None
            yield "base", "diff_react_2d", bb, s, fixed.recipe("diff_react_2d", bb, "baseline", s)["ckpt_dir"], None
