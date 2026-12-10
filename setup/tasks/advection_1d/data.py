"""Data loader for the PDEBench 1D advection problem (periodic, beta = 0.1).

Expected file: <ASG_DATA_ROOT>/advection/1D_Advection_Sols_beta0.1.hdf5 with
  'tensor'        (10000, 201, 1024)  scalar field u
  't-coordinate'  (202,)              dt = 0.01

The first n_train trajectories are the training set and the next n_test the test set. The
field is used without normalisation. Trajectories are returned channels-last,
(N, T + 1, Nx, 1).
"""
import os

import numpy as np
import torch

from setup.paths import data_file

H5_PATH = data_file("advection_1d")
BETA = 0.1
NX = 1024
L = 1.0


def load_advection_1d(n_train=1000, n_test=1000, t_train=50, t_test=100,
                      device="cuda", cache_dir=None):
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f"adv1d_tr{n_train}_te{n_test}_tt{t_train}_te2{t_test}"
        cache = os.path.join(cache_dir, f"{tag}.npz")
        if os.path.isfile(cache):
            d = np.load(cache)
            tr = torch.tensor(d["train"], device=device)
            te = torch.tensor(d["test"], device=device)
            meta = dict(Nx=NX, C=1, dt=float(d["dt"]), L=L, beta=BETA, fields=["u"])
            print(f"  Loaded 1D Advection from cache: train{tuple(tr.shape)} test{tuple(te.shape)}")
            return tr, te, meta

    import h5py
    t_need = max(t_train, t_test) + 1
    with h5py.File(H5_PATH, "r") as f:
        total = f["tensor"].shape[0]
        assert n_train + n_test <= total, f"need {n_train+n_test} but only {total} seeds"
        tco = f["t-coordinate"][:]
        dt = float(tco[1] - tco[0])
        sl = f["tensor"][0:n_train + n_test, :t_need, :]
        train_np = sl[:n_train, ..., None].astype(np.float32)
        test_np = sl[n_train:, ..., None].astype(np.float32)

    if cache_dir:
        np.savez_compressed(cache, train=train_np, test=test_np, dt=dt)

    tr = torch.tensor(train_np, device=device)
    te = torch.tensor(test_np, device=device)
    meta = dict(Nx=NX, C=1, dt=dt, L=L, beta=BETA, fields=["u"])
    print(f"  Loaded 1D Advection: train{tuple(tr.shape)} test{tuple(te.shape)} "
          f"dt={dt:.4f} beta={BETA} (u range [{tr.min():.3f}, {tr.max():.3f}])")
    return tr, te, meta
