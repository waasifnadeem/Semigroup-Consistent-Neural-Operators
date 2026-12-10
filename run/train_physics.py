"""Fixed-step hybrid_cc training with the Crank-Nicolson residual (NS-2D, DR-2D, DS-1D).

Variants:
  asg       from scratch
  asg_ft    100-epoch fine-tuning of a baseline checkpoint (--baseline-ckpt)
  continue  copy last_checkpoint.pt of --from-variant into --out-variant and resume it to
            --epochs total epochs, optionally with another --horizon-M

Checkpoints are written to <out-root>/<task>/<backbone>/<variant dir>/seeds/seed_<seed>/, where
the variant dir is asg_pde (asg), asg_ft_pde (asg_ft) or --out-variant.

The weight of the consistency term follows the schedule of run.trainer: by default the
'decay' schedule of hybrid_cc (warm-up to 10, cosine decay to 0.5 at epoch 50, constant
afterwards). --lambda-cc and --ramp-epochs take effect with --cc-schedule ramp or with
--data-only > 0 only.

  python -m run.train_physics --task diff_sorp_1d --backbone fno --variant asg --gpu 0
  python -m run.train_physics --task cfd_2d --backbone fno --variant continue \
      --from-variant asg_pde --out-variant asg_pde_cont --epochs 500 --gpu 0
"""
import argparse
import os
import shutil

import torch

from setup import paths

# FNO architecture per task.
CELL_CFG = {
    "cfd_2d":        dict(modes_x=20, modes_y=20, modes=20, width=32, n_layers=4),
    "diff_react_2d": dict(modes_x=20, modes_y=20, modes=20, width=64, n_layers=4),
    "diff_sorp_1d":  dict(modes=32, width=64, n_layers=4, use_grid=True),
}
# Architecture of the other backbones per (task, backbone).
ARCH = {
    ("cfd_2d", "rno"):        dict(modes_x=20, modes_y=20, modes=20, width=32, n_layers=4),
    ("cfd_2d", "tc_conv"):    dict(modes_x=20, modes_y=20, modes=20, width=96, n_layers=6),
    ("diff_sorp_1d", "rno"):  dict(modes=32, width=64, n_layers=4, use_grid=True),
    ("diff_sorp_1d", "tc_conv"): dict(modes=32, width=64, n_layers=4, use_grid=True),
    ("diff_react_2d", "rno"): dict(modes_x=20, modes_y=20, modes=20, width=64, n_layers=4),
    ("diff_react_2d", "tc_conv"): dict(modes_x=12, modes_y=12, modes=12, width=32, n_layers=4),
}
# Training hyperparameters per task (same values as train_cfg in setup/registry.py).
TRAIN = {
    "cfd_2d":        dict(epochs=300, batch=8, bpe=50, horizon_M=8,  n_starts=4, ramp=30),
    "diff_react_2d": dict(epochs=400, batch=8, bpe=50, horizon_M=20, n_starts=4, ramp=30),
    "diff_sorp_1d":  dict(epochs=500, batch=8, bpe=50, horizon_M=8,  n_starts=4, ramp=30),
}


def build_residual(task, meta, modes, Nx):
    dt = meta.get("dt")
    if task == "cfd_2d":
        from setup.tasks.cfd_2d.pde import make_cfd2d_cn_residual_normspace
        return make_cfd2d_cn_residual_normspace(
            Nx=Nx, dt=dt, mean=meta["mean"], std=meta["std"],
            lowpass_modes=16, normalize=True)
    if task == "diff_react_2d":
        from setup.tasks.diff_react_2d.pde import make_fhn_cn_residual
        return make_fhn_cn_residual(Nx=Nx, dt=dt, lowpass_modes=modes)
    if task == "diff_sorp_1d":
        from setup.tasks.diff_sorp_1d.pde import make_diff_sorp_cn_residual
        return make_diff_sorp_cn_residual(Nx=Nx, dt=dt)
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(CELL_CFG))
    ap.add_argument("--backbone", default="fno", choices=["fno", "rno", "tc_conv"])
    ap.add_argument("--variant", required=True, choices=["asg", "asg_ft", "continue"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--lambda-pde", type=float, default=0.25)
    ap.add_argument("--lambda-phys", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="total epoch count")
    ap.add_argument("--baseline-ckpt", default=None, help="asg_ft: baseline state_dict to start from")
    ap.add_argument("--from-variant", default=None, help="continue: variant dir holding last_checkpoint.pt")
    ap.add_argument("--out-variant", default=None, help="output variant dir")
    ap.add_argument("--horizon-M", type=int, default=None, help="override horizon_M")
    ap.add_argument("--n-starts", dest="n_starts", type=int, default=None,
                    help="launches per window; 1 = single launch")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    ap.add_argument("--lowpass", type=int, default=None, help="low-pass band of the residual (diff_react_2d only)")
    ap.add_argument("--data-only", type=int, default=0, help="initial epochs without the consistency term")
    ap.add_argument("--cc-schedule", default=None, help="schedule of the consistency weight, 'ramp' or 'decay' (default decay)")
    ap.add_argument("--lambda-cc", type=float, default=None, help="final weight of the ramp schedule (default 0.5; asg_ft 0.2)")
    ap.add_argument("--ramp-epochs", type=int, default=None, help="length of the ramp schedule (default 30; asg_ft 50)")
    ap.add_argument("--out-root", default=os.path.join(paths.OUT_ROOT, "physics", "checkpoints"),
                    help="checkpoints are written to <out-root>/<task>/<backbone>/<variant>/seeds/seed_<seed>")
    ap.add_argument("--cache-root", default=paths.CACHE_ROOT,
                    help="dataset cache root (one sub-directory per task)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dev = "cuda:0"

    from models import build_fixed_model
    from run.trainer import train
    from setup.registry import get_task
    spec = get_task(a.task)
    tp = TRAIN[a.task]
    cfg_cell = ARCH.get((a.task, a.backbone)) or CELL_CFG[a.task]

    dcache = os.path.join(a.cache_root, a.task)
    os.makedirs(dcache, exist_ok=True)
    train_trajs, _, meta = spec.data_loader(
        **spec.data_cfg, device=dev, cache_dir=dcache)

    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    cfg = dict(**cfg_cell, state_channels=train_trajs.shape[-1])
    model = build_fixed_model(spec.dim, a.backbone, cfg, dev)

    modes = a.lowpass or cfg_cell.get("modes", cfg_cell.get("modes_x", 16))
    Nx = train_trajs.shape[2]
    res_fn = build_residual(a.task, meta, modes, Nx)
    hm = a.horizon_M or tp["horizon_M"]
    ns = a.n_starts if a.n_starts is not None else tp["n_starts"]

    default_dir = {"asg": "asg_pde", "asg_ft": "asg_ft_pde"}.get(a.variant)
    out = os.path.join(a.out_root, a.task, a.backbone, a.out_variant or default_dir,
                       "seeds", f"seed_{a.seed}")
    os.makedirs(out, exist_ok=True)
    resume = False

    if a.variant == "asg":
        n_epochs, lambda_cc, ramp = a.epochs or tp["epochs"], 0.5, tp["ramp"]
    elif a.variant == "asg_ft":
        assert a.baseline_ckpt, "asg_ft needs --baseline-ckpt"
        sd = torch.load(a.baseline_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(sd, strict=True)
        n_epochs, lambda_cc, ramp = a.epochs or 100, 0.2, 50
        print(f"[{a.task}/{a.variant}] warm-started from {a.baseline_ckpt}", flush=True)
    else:
        assert a.from_variant and a.epochs, "continue needs --from-variant and --epochs (total)"
        src_ck = os.path.join(a.out_root, a.task, a.backbone, a.from_variant,
                              "seeds", f"seed_{a.seed}", "last_checkpoint.pt")
        shutil.copy2(src_ck, os.path.join(out, "last_checkpoint.pt"))
        n_epochs, lambda_cc, ramp, resume = a.epochs, 0.5, tp["ramp"], True
        print(f"[{a.task}/continue] resuming {src_ck} -> total {n_epochs} ep, horizon_M={hm}", flush=True)

    if a.lambda_cc is not None:
        lambda_cc = a.lambda_cc
    if a.ramp_epochs is not None:
        ramp = a.ramp_epochs

    print(f"[{a.task}/{a.variant}] epochs={n_epochs} lambda_cc={lambda_cc} ramp={ramp} "
          f"lambda_pde={a.lambda_pde} lambda_phys={a.lambda_phys} horizon_M={hm} "
          f"n_starts={ns} data={tuple(train_trajs.shape)} -> {out}", flush=True)
    print(f"    lr={a.lr} lowpass={modes} data_only={a.data_only} "
          f"cc_schedule={a.cc_schedule or 'decay(default)'}", flush=True)
    train(model, a.backbone, "hybrid_cc", train_trajs, out,
          n_epochs=n_epochs, lr=a.lr, batch_size=tp["batch"], batches_per_epoch=tp["bpe"],
          horizon_M=hm, n_starts=ns,
          lambda_cc=lambda_cc, lambda_data=1.0, ramp_epochs=ramp,
          lambda_pde=a.lambda_pde, lambda_phys=a.lambda_phys,
          pde_residual_fn=res_fn, substeps=1, bench_label=spec.label,
          cc_schedule=a.cc_schedule, data_only_epochs=a.data_only,
          device=dev, resume=resume)
    print(f"[{a.task}/{a.variant}] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
