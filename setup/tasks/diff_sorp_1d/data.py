"""Data loader for the PDEBench 1D diffusion-sorption problem.

Expected file: <ASG_DATA_ROOT>/diff_sorp/1D_diff-sorp_NA_NA.h5 with one group per seed,
'0000' .. '0999', each holding
  'data'  (501, 1024, 1)  concentration u, channels-last

The time step is not stored in the file; the PDEBench configuration (t_max = 500 over 501
snapshots) gives dt = 1. The groups are sorted by name, the first n_train are the training set
and the next n_test the test set. u lies in [0, 1] and is used without normalisation.
Trajectories are returned as (N, T + 1, 1024, 1).
"""
import os

import numpy as np
import torch

from setup.paths import data_file

H5_PATH = data_file("diff_sorp_1d")
DT = 1.0
NX = 1024


def load_diff_sorp_1d(n_train=2000, n_test=400, t_train=50, t_test=100,
                      device="cuda", cache_dir=None):
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f"diffsorp1d_tr{n_train}_te{n_test}_tt{t_train}_te2{t_test}"
        cache = os.path.join(cache_dir, f"{tag}.npz")
        if os.path.isfile(cache):
            d = np.load(cache)
            tr = torch.tensor(d["train"], device=device)
            te = torch.tensor(d["test"], device=device)
            meta = dict(Nx=NX, C=1, dt=DT, fields=["u"])
            print(f"  Loaded 1D diff-sorp from cache: train{tuple(tr.shape)} "
                  f"test{tuple(te.shape)}")
            return tr, te, meta

    import h5py
    t_need = max(t_train, t_test) + 1
    with h5py.File(H5_PATH, "r") as f:
        keys = sorted(f.keys())
        total = len(keys)
        assert n_train + n_test <= total, f"need {n_train+n_test} but only {total} seeds"

        def load_keys(ks):
            arrs = [f[k]["data"][:t_need] for k in ks]
            return np.stack(arrs, axis=0).astype(np.float32)

        train_np = load_keys(keys[:n_train])
        test_np = load_keys(keys[n_train:n_train + n_test])

    if cache_dir:
        np.savez_compressed(cache, train=train_np, test=test_np)

    tr = torch.tensor(train_np, device=device)
    te = torch.tensor(test_np, device=device)
    meta = dict(Nx=NX, C=1, dt=DT, fields=["u"])
    print(f"  Loaded 1D diff-sorp: train{tuple(tr.shape)} test{tuple(te.shape)} "
          f"(u range [{tr.min():.3f}, {tr.max():.3f}])")
    return tr, te, meta
