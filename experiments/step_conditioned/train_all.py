"""Train the step-conditioned cells of the main table at one seed.

  python experiments/step_conditioned/train_all.py --seed 1                        print all commands
  python experiments/step_conditioned/train_all.py --seed 1 --models fno tc_conv   only these backbones
  python experiments/step_conditioned/train_all.py --seed 1 --variants baseline asg
  python experiments/step_conditioned/train_all.py --seed 1 --run --gpus 0 1 2 3   run them

--variants: baseline -> baseline, asg -> asg_hybrid, finetune -> asg_finetuned.

The commands are those of recipe.py. Fine-tuning runs start from a baseline checkpoint and run
in a second wave, after the first wave has finished. With --run the commands are written to job
files and executed by run.gpu_pool; a job whose log ends with the exit-0 marker is skipped on a
restart.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import train_all_main
from experiments.step_conditioned.manifest import cells
from experiments.step_conditioned.recipe import recipe

if __name__ == "__main__":
    train_all_main(__doc__, "step_conditioned", recipe, cells())
