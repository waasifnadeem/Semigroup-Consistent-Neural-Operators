"""Build the step-conditioned result table from summary_200steps.csv of eval_all.py.

Rows are (PDE, backbone), columns Baseline, ASG-Data and ASG-FT; the entries are the GMean of
the per-step relative L2 error over the rollout. Written as table_gmean.tex and table_gmean.md.

  python experiments/step_conditioned/make_tables.py --seed 1
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.common import make_tables_main
from experiments.step_conditioned.manifest import BACKBONES, TASKS
from experiments.step_conditioned.recipe import METHODS

if __name__ == "__main__":
    make_tables_main(__doc__, "step_conditioned", "step-conditioned", TASKS, BACKBONES, METHODS,
                     asg_label="ASG-Data")
