"""Locations of the PDEBench files, the dataset caches and the training outputs.

Each location is read from an environment variable and falls back to a folder inside the
repository:

  ASG_DATA_ROOT    PDEBench files                  (default: <repo>/data)
  ASG_OUT_ROOT     checkpoints, logs, evaluations  (default: <repo>/outputs)
  ASG_CACHE_ROOT   dataset caches, one folder per task  (default: <ASG_OUT_ROOT>/dataset_cache)

The files are expected under ASG_DATA_ROOT with the relative paths listed in DATA_FILES.
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = os.environ.get("ASG_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
OUT_ROOT = os.environ.get("ASG_OUT_ROOT", os.path.join(REPO_ROOT, "outputs"))
CACHE_ROOT = os.environ.get("ASG_CACHE_ROOT", os.path.join(OUT_ROOT, "dataset_cache"))

DATA_FILES = {
    "advection_1d": "advection/1D_Advection_Sols_beta0.1.hdf5",
    "burgers_1d": "burgers/1D_Burgers_Sols_Nu0.001.hdf5",
    "cfd_1d": "cfd/1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_periodic_Train.hdf5",
    "diff_sorp_1d": "diff_sorp/1D_diff-sorp_NA_NA.h5",
    "cfd_2d": "cfd_2d/2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5",
    "diff_react_2d": "diff_react/2D_diff-react_NA_NA.h5",
}


def data_file(task):
    """Path of the PDEBench file of a task."""
    return os.path.join(DATA_ROOT, DATA_FILES[task])


def cache_dir(task, root=None):
    """Dataset cache folder of a task."""
    return os.path.join(root or CACHE_ROOT, task)
