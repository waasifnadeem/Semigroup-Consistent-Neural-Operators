# Semigroup-Consistent Neural Operators for Long-Horizon Prediction

Code for the AAAI paper "Semigroup-Consistent Neural Operators for Long-Horizon Prediction" (ASG).

A neural operator that advances a PDE state by one step is usually trained on one-step pairs and
then composed many times at test time. The exact solution operator is a semigroup: advancing by
`s + t` equals advancing by `s` and then by `t`. ASG adds a training term that ties compositions
of the learned operator to observed states. For fixed-step operators (ASG-Hyb) the model is
rolled out from several launch states of a training trajectory to a shared data endpoint. For
step-conditioned operators (ASG-Data), which take the step size as an input, the endpoint is
reached along several routes of different step sizes.

## Installation

Python 3.11 and a CUDA GPU.

    pip install -r setup/requirements.txt

All commands below are run from the repository root.

## Data

The experiments use six files of PDEBench. Place them under `ASG_DATA_ROOT` (default `./data`)
with these relative paths (`setup/paths.py`):

| Task | File |
|---|---|
| `advection_1d` | `advection/1D_Advection_Sols_beta0.1.hdf5` |
| `burgers_1d` | `burgers/1D_Burgers_Sols_Nu0.001.hdf5` |
| `cfd_1d` | `cfd/1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_periodic_Train.hdf5` |
| `diff_sorp_1d` | `diff_sorp/1D_diff-sorp_NA_NA.h5` |
| `cfd_2d` | `cfd_2d/2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5` |
| `diff_react_2d` | `diff_react/2D_diff-react_NA_NA.h5` |

Three environment variables set the locations:

| Variable | Content | Default |
|---|---|---|
| `ASG_DATA_ROOT` | PDEBench files | `./data` |
| `ASG_OUT_ROOT` | checkpoints, logs, evaluations | `./outputs` |
| `ASG_CACHE_ROOT` | dataset caches, one folder per task | `<ASG_OUT_ROOT>/dataset_cache` |

The first use of a task reads its PDEBench file and writes a cache file; later runs load the
cache.

The PDEBench file of `diff_react_2d` holds 100 steps after the initial state. The 200-step
rollouts of this task in the paper use a separate file of 200-step trajectories of the same
test set, which is not part of PDEBench and is not included here. Scripts that evaluate
`diff_react_2d` take that file through `--dr-h5-200` (or `--h5` of `run.eval_fixed` and
`run.eval_step`); without it they roll out for 100 steps.


## Running the code

### Training and evaluating one cell

Fixed-step, registry architecture (Advection-1D, FNO, seed 1):

    python -m run.train --task advection_1d --mode fixed --variant baseline --models fno --seed 1
    python -m run.train --task advection_1d --mode fixed --variant hybrid_cc --models fno --seed 1 --epochs 500
    python -m run.eval_fixed --task advection_1d --backbone fno --steps 200 --npy-dir outputs/eval \
        --ckpt outputs/fixed/checkpoints/1d/advection/fno/hybrid_cc/seeds/seed_1/best_model.pt

Step-conditioned:

    python -m run.train --task advection_1d --mode step --variant multi_jump_data_cc --models fno --seed 1 --epochs 500
    python -m run.eval_step --task advection_1d --backbone fno --steps 200 --out-dir outputs/eval \
        --ckpt outputs/step/checkpoints/1d/advection/fno/multi_jump_data_cc/seeds/seed_1/best_model.pt

A cell with the Crank-Nicolson residual (Diff-Sorp-1D, FNO):

    python -m run.train_physics --task diff_sorp_1d --backbone fno --variant asg --seed 1 --gpu 0
    python -m run.eval_fixed --task diff_sorp_1d --backbone fno --steps 200 --npy-dir outputs/eval \
        --ckpt outputs/physics/checkpoints/diff_sorp_1d/fno/asg_pde/seeds/seed_1/best_model.pt

Fine-tuning a baseline with the consistency term for 100 epochs:

    python -m run.train_staged --task advection_1d --model fno --mode fixed --stage asg \
        --init-ckpt outputs/fixed/checkpoints/1d/advection/fno/baseline/seeds/seed_1/best_model.pt \
        --out-variant hybrid_ft100 --epochs 100 --seed 1

Output locations: `run.train` writes to `<ASG_OUT_ROOT>/<mode>/checkpoints/<dim>/<task>/<backbone>/<variant>/seeds/seed_<N>/`
and logs to `<ASG_OUT_ROOT>/<mode>/logs/`, `run.train_staged` to `<ASG_OUT_ROOT>/staged_<mode>/checkpoints/...`,
`run.train_physics` to `<ASG_OUT_ROOT>/physics/checkpoints/<task>/<backbone>/<variant>/seeds/seed_<N>/`.
Here `<task>` in the first two is the task name without `_1d` / `_2d`. The trainers
write `best_model.pt` and `final_model.pt`; `run.train` and `run.train_physics` also write
`last_checkpoint.pt` (model, optimiser, scheduler and loss history) after every epoch.
`run.train_physics` selects its GPU with `--gpu`.

The evaluators report the relative L2 error of every rollout step averaged over the test set,
its geometric mean over the finite positive steps (GMean) and the final-step value. Rollout
lengths are 200 steps (`advection_1d`, `burgers_1d`, `diff_sorp_1d`, `diff_react_2d` with the
200-step file), 100 (`cfd_1d`) and 20 (`cfd_2d`). Both evaluators build the registry
architecture; a checkpoint of another size needs `--cfg` with the JSON that was passed to
`run.train_staged --extra-cfg`. `run.eval_fixed` applies the registry number of model calls per
snapshot (4 for `cfd_1d`, 1 elsewhere) unless `--substeps` is given.

### Reproducing the main tables

Fixed-step table (baseline, ASG-Hyb, ASG fine-tuned; FNO, RNO, TC-Conv; six tasks):

    python experiments/fixed_step/train_all.py --seed 1                       # print the 54 commands
    python experiments/fixed_step/train_all.py --seed 1 --run --gpus 0 1 2 3  # run them
    for t in advection_1d burgers_1d cfd_1d cfd_2d diff_react_2d diff_sorp_1d; do
        python experiments/fixed_step/eval_all.py --seed 1 --task $t --device cuda:0
    done
    python experiments/fixed_step/eval_all.py --seed 1 --merge
    python experiments/fixed_step/make_tables.py --seed 1

Step-conditioned table: the same five commands with `experiments/step_conditioned/`.

`train_all.py` runs the fine-tuning cells in a second wave, after the baselines they start
from. `--models` and `--variants` restrict the cells. `eval_all.py` writes
`rollout_perstep.csv`, `summary_100steps.csv` and `summary_200steps.csv` to
`<ASG_OUT_ROOT>/eval/<regime>/seed_<N>/`, and `make_tables.py` writes `table_gmean.tex` and
`table_gmean.md` to the subfolder `tables/`. Add `--dr-h5-200 <file>` to the `diff_react_2d`
evaluation for the 200-step rollout.

Some cells do not use the registry architecture or recipe; `recipe.py` and `manifest.py` of the
two folders state each case.


## Citation

The paper is to appear at AAAI 2027. The entry below will be completed once the proceedings
are published.

    @inproceedings{asg2027,
      title     = {Semigroup-Consistent Neural Operators for Long-Horizon Prediction},
      author    = {Muhammad Waasif Nadeem, Jephte Abijuru, Mayank Nagda, Phil Ostheimer, Yannick Werner, Akashdeep Kamra, Artur Widera, Marius Kloft, Sophie Fellenz},
      booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
      year      = {2027}
    }

## License

Released under the MIT License, see `LICENSE`.
