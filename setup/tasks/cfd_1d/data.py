"""Data loader for the PDEBench 1D compressible Navier-Stokes problem (periodic).

Expected file:
<ASG_DATA_ROOT>/cfd/1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_periodic_Train.hdf5 with
  'density', 'Vx', 'pressure'  (10000, 101, 1024) each
  't-coordinate'               (102,)  dt = 0.01

The state stacks (density, Vx, pressure) channels-last, (N, T + 1, 1024, 3). The first n_train
trajectories are the training set and the next n_test the test set. Each channel is
standardised with the mean and standard deviation of the training split; the network and all
losses operate in the standardised space. meta['mean'] and meta['std'] (shape (3,)) map back
to physical units.
"""
import os

import numpy as np
import torch

from setup.paths import data_file

H5_PATH = data_file("cfd_1d")


def load_cfd_1d(n_train=2000, n_test=400, t_train=50, t_test=100,
                device="cuda", cache_dir=None, normalize=True, h5_path=None):
    mean = std = None

    # With h5_path the test trajectories are read from that file, while the normalisation
    # statistics still come from the training split of the standard file.
    if h5_path is not None:
        import h5py
        t_need = t_test + 1
        with h5py.File(H5_PATH, "r") as f:
            trn = np.stack([f["density"][:n_train, :51, :], f["Vx"][:n_train, :51, :],
                            f["pressure"][:n_train, :51, :]], axis=-1).astype(np.float32)
        with h5py.File(h5_path, "r") as f:
            te_np = np.stack([f["density"][:n_test, :t_need, :], f["Vx"][:n_test, :t_need, :],
                              f["pressure"][:n_test, :t_need, :]], axis=-1).astype(np.float32)
            t_coord = f["t-coordinate"][:]
        if normalize:
            mean_np = trn.mean(axis=(0, 1, 2), keepdims=True)
            std_np = np.maximum(trn.std(axis=(0, 1, 2), keepdims=True), 1e-6)
            te_np = (te_np - mean_np) / std_np
            mean_vec = mean_np.reshape(-1).astype(np.float32)
            std_vec = std_np.reshape(-1).astype(np.float32)
        else:
            mean_vec, std_vec = np.zeros(3, np.float32), np.ones(3, np.float32)
        te = torch.tensor(te_np, device=device)
        tr = te[:1].clone()
        dt = float(t_coord[1] - t_coord[0])
        mean = torch.tensor(mean_vec, device=device)
        std = torch.tensor(std_vec, device=device)
        meta = dict(Nx=1024, C=3, dt=dt, fields=["density", "Vx", "pressure"],
                    mean=mean, std=std, normalized=normalize)
        print(f"  Loaded 1D CFD extended test from {os.path.basename(h5_path)}: test{tuple(te.shape)}")
        return tr, te, meta

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f"cfd1d_v2_tr{n_train}_te{n_test}_tt{t_train}_te2{t_test}_nrm{int(normalize)}"
        cache = os.path.join(cache_dir, f"{tag}.npz")
        if os.path.isfile(cache):
            d = np.load(cache)
            tr = torch.tensor(d["train"], device=device)
            te = torch.tensor(d["test"], device=device)
            t_coord = d["t_coord"]
            dt = float(t_coord[1] - t_coord[0])
            mean = torch.tensor(d["mean"], device=device)
            std = torch.tensor(d["std"], device=device)
            meta = dict(Nx=1024, C=3, dt=dt, fields=["density", "Vx", "pressure"],
                        mean=mean, std=std, normalized=bool(d["normalized"]))
            print(f"  Loaded 1D CFD from cache: train{tuple(tr.shape)} test{tuple(te.shape)} "
                  f"normalized={bool(d['normalized'])}")
            return tr, te, meta

    import h5py
    with h5py.File(H5_PATH, "r") as f:
        total = f["density"].shape[0]
        assert n_train + n_test <= total, f"need {n_train+n_test} but only {total}"
        t_need = max(t_train, t_test) + 1
        t_coord = f["t-coordinate"][:]

        def load_split(idx_start, idx_end):
            rho = f["density"][idx_start:idx_end, :t_need, :]
            vx = f["Vx"][idx_start:idx_end, :t_need, :]
            p = f["pressure"][idx_start:idx_end, :t_need, :]
            return np.stack([rho, vx, p], axis=-1).astype(np.float32)

        train_np = load_split(0, n_train)
        test_np = load_split(n_train, n_train + n_test)

    if normalize:
        mean_np = train_np.mean(axis=(0, 1, 2), keepdims=True)
        std_np = train_np.std(axis=(0, 1, 2), keepdims=True)
        std_np = np.maximum(std_np, 1e-6)
        train_np = (train_np - mean_np) / std_np
        test_np = (test_np - mean_np) / std_np
        mean_vec = mean_np.reshape(-1).astype(np.float32)
        std_vec = std_np.reshape(-1).astype(np.float32)
    else:
        mean_vec = np.zeros(3, dtype=np.float32)
        std_vec = np.ones(3, dtype=np.float32)

    if cache_dir:
        np.savez_compressed(cache, train=train_np, test=test_np, t_coord=t_coord,
                            mean=mean_vec, std=std_vec, normalized=normalize)

    tr = torch.tensor(train_np, device=device)
    te = torch.tensor(test_np, device=device)
    dt = float(t_coord[1] - t_coord[0])
    mean = torch.tensor(mean_vec, device=device)
    std = torch.tensor(std_vec, device=device)
    meta = dict(Nx=1024, C=3, dt=dt, fields=["density", "Vx", "pressure"],
                mean=mean, std=std, normalized=normalize)
    print(f"  Loaded 1D CFD: train{tuple(tr.shape)} test{tuple(te.shape)} "
          f"normalized={normalize}")
    if normalize:
        print(f"    per-channel mean={mean_vec.round(3)} std={std_vec.round(3)}")
    return tr, te, meta
