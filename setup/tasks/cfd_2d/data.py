"""Data loader for the PDEBench 2D compressible Navier-Stokes problem (periodic).

Expected file:
<ASG_DATA_ROOT>/cfd_2d/2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5
(random initial condition, Mach 0.1, eta = zeta = 0.01, 128 x 128) with
  'density', 'Vx', 'Vy', 'pressure'  (N, T, 128, 128) each
  't-coordinate'                     (T + 1,)

The state stacks (density, Vx, Vy, pressure) channels-last, (N, T + 1, 128, 128, 4). The first
n_train trajectories are the training set and the next n_test the test set. Each channel is
standardised with the mean and standard deviation of the training split; the network and all
losses operate in the standardised space. meta['mean'] and meta['std'] (shape (4,)) map back
to physical units.
"""
import os

import numpy as np
import torch

from setup.paths import data_file

H5_PATH = data_file("cfd_2d")
FIELDS = ["density", "Vx", "Vy", "pressure"]


def load_cfd_2d(n_train=1000, n_test=200, t_train=10, t_test=20,
                device="cuda", cache_dir=None, normalize=True, h5_path=H5_PATH):
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tag = (f"cfd2d_tr{n_train}_te{n_test}_tt{t_train}_te2{t_test}"
               f"_nrm{int(normalize)}")
        cache = os.path.join(cache_dir, f"{tag}.npz")
        if os.path.isfile(cache):
            d = np.load(cache)
            tr = torch.tensor(d["train"], device=device)
            te = torch.tensor(d["test"], device=device)
            dt = float(d["dt"])
            mean = torch.tensor(d["mean"], device=device)
            std = torch.tensor(d["std"], device=device)
            meta = dict(Nx=int(d["Nx"]), Ny=int(d["Nx"]), C=4, dt=dt, fields=FIELDS,
                        mean=mean, std=std, normalized=bool(d["normalized"]))
            print(f"  Loaded 2D CFD from cache: train{tuple(tr.shape)} "
                  f"test{tuple(te.shape)} normalized={bool(d['normalized'])}")
            return tr, te, meta

    import h5py
    with h5py.File(h5_path, "r") as f:
        total = f["density"].shape[0]
        assert n_train + n_test <= total, f"need {n_train+n_test} but only {total}"
        Nx = f["density"].shape[2]
        t_coord = f["t-coordinate"][:]
        t_need = max(t_train, t_test) + 1

        def load_split(a, b):
            arr = np.stack([f[k][a:b, :t_need] for k in FIELDS], axis=-1)
            return arr.astype(np.float32)

        train_np = load_split(0, n_train)
        test_np = load_split(n_train, n_train + n_test)

    if normalize:
        mean_np = train_np.mean(axis=(0, 1, 2, 3), keepdims=True)
        std_np = np.maximum(train_np.std(axis=(0, 1, 2, 3), keepdims=True), 1e-6)
        train_np = (train_np - mean_np) / std_np
        test_np = (test_np - mean_np) / std_np
        mean_vec = mean_np.reshape(-1).astype(np.float32)
        std_vec = std_np.reshape(-1).astype(np.float32)
    else:
        mean_vec = np.zeros(4, np.float32)
        std_vec = np.ones(4, np.float32)

    dt = float(t_coord[1] - t_coord[0])
    if cache_dir:
        np.savez_compressed(cache, train=train_np, test=test_np, dt=dt, Nx=Nx,
                            mean=mean_vec, std=std_vec, normalized=normalize)

    tr = torch.tensor(train_np, device=device)
    te = torch.tensor(test_np, device=device)
    mean = torch.tensor(mean_vec, device=device)
    std = torch.tensor(std_vec, device=device)
    meta = dict(Nx=Nx, Ny=Nx, C=4, dt=dt, fields=FIELDS,
                mean=mean, std=std, normalized=normalize)
    print(f"  Loaded 2D CFD: train{tuple(tr.shape)} test{tuple(te.shape)} "
          f"normalized={normalize}")
    if normalize:
        print(f"    per-channel mean={mean_vec.round(3)} std={std_vec.round(3)}")
    return tr, te, meta
