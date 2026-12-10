"""Data loader for the PDEBench 2D diffusion-reaction problem (FitzHugh-Nagumo).

Expected file: <ASG_DATA_ROOT>/diff_react/2D_diff-react_NA_NA.h5 with one group per seed,
each holding
  'data'         (101, 128, 128, 2)  activator u and inhibitor v, stored as (T, Ny, Nx, C)
  'grid/x', 'grid/y'

The groups are sorted by name, the first n_train are the training set and the next n_test the
test set. The fields are used without normalisation. Trajectories are returned channels-last
with the spatial axes ordered (Nx, Ny): train (n_train, t_train + 1, Nx, Ny, 2) and test
(n_test, t_test + 1, Nx, Ny, 2).

A cache file that cannot be read is deleted and written again.
"""
import os

import numpy as np
import torch

from setup.paths import data_file

H5_PATH = data_file("diff_react_2d")


def load_diff_react_2d(
    n_train: int = 200,
    n_test: int = 40,
    t_train: int = 50,
    t_test: int = 100,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    cache_dir: str = None,
    h5_path: str = H5_PATH,
):
    assert t_test >= t_train, "t_test must be >= t_train"
    n_total = n_train + n_test

    cache_path = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir,
            f"dr2d_ntr{n_train}_nte{n_test}_ttr{t_train}_tte{t_test}.npz",
        )
        if os.path.isfile(cache_path):
            try:
                d = np.load(cache_path)
                train_trajs = torch.from_numpy(d['train']).to(device, dtype)
                test_trajs = torch.from_numpy(d['test']).to(device, dtype)
                meta = dict(x=d['x'], y=d['y'], mean=float(d['mean']), std=float(d['std']))
                print(f"  Loaded 2D diff-react from cache: train{d['train'].shape} test{d['test'].shape}")
                return train_trajs, test_trajs, meta
            except Exception as ex:
                print(f"  [warn] cache {os.path.basename(cache_path)} unreadable ({type(ex).__name__}); regenerating")
                try:
                    os.remove(cache_path)
                except OSError:
                    pass

    import h5py
    print(f"  Reading {h5_path} ...")
    with h5py.File(h5_path, 'r') as f:
        keys = sorted(f.keys())
        if len(keys) < n_total:
            raise ValueError(f"h5 has {len(keys)} seeds, need {n_total}")
        sel = keys[:n_total]

        def _read(k, t_keep):
            arr = f[k]['data'][:t_keep + 1]
            arr = np.transpose(arr, (0, 2, 1, 3))
            return arr.astype(np.float32)

        train_np = np.stack([_read(sel[i], t_train) for i in range(n_train)])
        test_np = np.stack([_read(sel[n_train + i], t_test) for i in range(n_test)])

        g = f[sel[0]]['grid']
        x = g['x'][:].astype(np.float32)
        y = g['y'][:].astype(np.float32)

    if cache_path is not None:
        np.savez(cache_path, train=train_np, test=test_np, x=x, y=y,
                 mean=float(train_np.mean()), std=float(train_np.std()))
        print(f"  Cached -> {cache_path}")

    meta = dict(x=x, y=y, mean=float(train_np.mean()), std=float(train_np.std()))
    print(f"  train {train_np.shape}  test {test_np.shape}  "
          f"(u/v range [{train_np.min():.3f}, {train_np.max():.3f}])")
    train_trajs = torch.from_numpy(train_np).to(device, dtype)
    test_trajs = torch.from_numpy(test_np).to(device, dtype)
    return train_trajs, test_trajs, meta
