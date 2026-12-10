"""Staged trainer with a held-out rollout check for selecting the best checkpoint.

Used for the cells that need another architecture than the registry default (--extra-cfg,
--modes, --width), another number of substeps, or a second stage started from an existing
checkpoint (--init-ckpt).

Stages:
  baseline  one-step data loss
  asg       one-step data loss + endpoint anchor: n_starts states drawn at random positions
            are rolled out horizon_M snapshots and compared with the data
  sg        one-step data loss + unanchored semigroup penalty
            ||G(u, s + t) - G(G(u, s), t)||^2 (step-conditioned models only)

The last --n-val training trajectories are held out. Every --val-every epochs the model is
rolled out on them for --val-horizon steps; best_model.pt is the state with the lowest mean
relative L2 error of that rollout, final_model.pt the state after the last epoch.

Checkpoints are written to
  <out_root>/checkpoints/<dim>/<task_short>/<model>/<out_variant>/[seeds/seed_<N>/]
with <out_root> = --out-root (default <ASG_OUT_ROOT>/staged_<mode>).

  python -m run.train_staged --task cfd_1d --model fno --mode fixed --stage baseline \
      --init-ckpt scratch --out-variant baseline_ss1 --epochs 1000 --substeps 1 --seed 1
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch

from models import build_fixed_model, build_step_model
from run.train import task_short
from setup import paths
from setup.registry import get_task


def default_out_root(mode):
    return os.path.join(paths.OUT_ROOT, f"staged_{mode}")


@torch.no_grad()
def rollout_val_error(model, val_trajs, n_steps, mode, substeps=1):
    n_steps = min(n_steps, val_trajs.shape[1] - 1)
    s = val_trajs[:, 0]
    errs = []
    for k in range(1, n_steps + 1):
        for _ in range(substeps):
            if mode == "step":
                s = model(s, delta_steps=1.0, forcing=None)
            else:
                s = model(s, forcing=None, delta_steps=None)
        true_k = val_trajs[:, k]
        num = (s - true_k).pow(2).flatten(1).sum(1)
        den = true_k.pow(2).flatten(1).sum(1).clamp(min=1e-12)
        errs.append(torch.sqrt(num / den).mean().item())
    return (sum(errs) / len(errs), n_steps) if errs else (float("nan"), 0)


def make_cc_step(model, mode, forcing=None):
    def step(state):
        if mode == "step":
            return model(state, delta_steps=1.0, forcing=forcing)
        return model(state, forcing=forcing, delta_steps=None)
    return step


def train_loop_baseline(model, fit_trajs, val_trajs, n_epochs, lr, batch_size, bpe,
                        val_every, val_horizon, substeps, mode, save_dir, log_prefix):
    device = fit_trajs.device
    N, T1 = fit_trajs.shape[:2]
    T = T1 - 1
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, n_epochs // 4), gamma=0.5)
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())

    for epoch in range(n_epochs):
        t0 = time.time()
        model.train()
        ep_loss, nb = 0.0, 0
        for _ in range(bpe):
            idx = torch.randint(0, N, (batch_size,), device=device)
            tidx = torch.randint(0, T, (batch_size,), device=device)
            u_t, u_tp1 = fit_trajs[idx, tidx], fit_trajs[idx, tidx + 1]
            pred = u_t
            for _ in range(substeps):
                pred = model(pred, forcing=None, delta_steps=(1.0 if mode == "step" else None))
            loss = (pred - u_tp1).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            nb += 1
        sched.step()
        ep_loss /= nb
        msg = (f"[{log_prefix} {epoch+1:4d}/{n_epochs}] data={ep_loss:.4e} "
               f"lr={opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.1f}s)")
        if (epoch + 1) % val_every == 0 or epoch == n_epochs - 1:
            model.eval()
            val_err, used = rollout_val_error(model, val_trajs, val_horizon, mode, substeps)
            msg += f"  val_rollout{used}={val_err:.4e}"
            if val_err == val_err and val_err < best_val:
                best_val, best_state = val_err, copy.deepcopy(model.state_dict())
                msg += "  *best*"
        print(msg, flush=True)

    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pt"))
    torch.save(best_state, os.path.join(save_dir, "best_model.pt"))
    print(f"[{log_prefix}] best_val_rollout_error={best_val:.4e}", flush=True)


def train_loop_asg(model, fit_trajs, val_trajs, n_epochs, lr, batch_size, bpe,
                   horizon_M, n_starts, lambda_cc, ramp_epochs,
                   val_every, val_horizon, substeps, mode, save_dir, log_prefix):
    """Data loss plus an endpoint anchor over horizon_M snapshots from n_starts random states.

    An epoch with a non-finite loss restores the best state so far.
    """
    device = fit_trajs.device
    N, T1 = fit_trajs.shape[:2]
    T = T1 - 1
    horizon_M = min(horizon_M, T)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, n_epochs // 4), gamma=0.5)
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())
    step_fn = make_cc_step(model, mode)

    def snapshot_advance(state):
        for _ in range(substeps):
            state = step_fn(state)
        return state

    for epoch in range(n_epochs):
        t0 = time.time()
        model.train()
        lam = lambda_cc * min(1.0, (epoch + 1) / max(1, ramp_epochs))
        ep_data, ep_cc, nb = 0.0, 0.0, 0
        for _ in range(bpe):
            idx = torch.randint(0, N, (batch_size,), device=device)
            tidx = torch.randint(0, T, (batch_size,), device=device)
            u_t, u_tp1 = fit_trajs[idx, tidx], fit_trajs[idx, tidx + 1]
            pred1 = snapshot_advance(u_t)
            data_loss = (pred1 - u_tp1).pow(2).mean()

            cidx = torch.randint(0, N, (n_starts,), device=device)
            max_start = max(1, T - horizon_M)
            sidx = torch.randint(0, max_start, (n_starts,), device=device)
            s = fit_trajs[cidx, sidx]
            for _ in range(horizon_M):
                s = snapshot_advance(s)
            tgt_idx = (sidx + horizon_M).clamp(max=T)
            tgt = fit_trajs[cidx, tgt_idx]
            cc_loss = (s - tgt).pow(2).mean()

            loss = data_loss + lam * cc_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_data += data_loss.item()
            ep_cc += cc_loss.item()
            nb += 1
        sched.step()
        ep_data /= nb
        ep_cc /= nb
        msg = (f"[{log_prefix} {epoch+1:4d}/{n_epochs}] data={ep_data:.4e} cc={ep_cc:.4e} "
               f"lcc={lam:.2f} lr={opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.1f}s)")
        finite = torch.isfinite(torch.tensor([ep_data, ep_cc])).all().item()
        if not finite:
            print(msg + "  NON-FINITE -- reverting to last good state", flush=True)
            model.load_state_dict(best_state)
            continue
        if (epoch + 1) % val_every == 0 or epoch == n_epochs - 1:
            model.eval()
            val_err, used = rollout_val_error(model, val_trajs, val_horizon, mode, substeps)
            msg += f"  val_rollout{used}={val_err:.4e}"
            if val_err == val_err and val_err < best_val:
                best_val, best_state = val_err, copy.deepcopy(model.state_dict())
                msg += "  *best*"
        print(msg, flush=True)

    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pt"))
    torch.save(best_state, os.path.join(save_dir, "best_model.pt"))
    print(f"[{log_prefix}] best_val_rollout_error={best_val:.4e}", flush=True)


def train_loop_sg(model, fit_trajs, val_trajs, n_epochs, lr, batch_size, bpe,
                  horizon_M, lambda_sg, ramp_epochs, val_every, val_horizon,
                  substeps, mode, save_dir, log_prefix):
    """Data loss plus the unanchored semigroup penalty.

    L_sg = ||G(u, s + t) - G(G(u, s), t)||^2 with random step sizes s and t; the composed and
    the direct prediction are compared with each other, not with data.
    """
    assert mode == "step", "the unanchored semigroup penalty needs a step-conditioned model"
    device = fit_trajs.device
    N, T1 = fit_trajs.shape[:2]
    T = T1 - 1
    H = min(horizon_M, T)
    step_fn = make_cc_step(model, mode)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, n_epochs // 4), gamma=0.5)
    best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())

    def snapshot_advance(state):
        for _ in range(substeps):
            state = step_fn(state)
        return state

    for epoch in range(n_epochs):
        t0 = time.time()
        model.train()
        lam = lambda_sg * min(1.0, (epoch + 1) / max(1, ramp_epochs))
        ep_data, ep_sg, nb = 0.0, 0.0, 0
        for _ in range(bpe):
            idx = torch.randint(0, N, (batch_size,), device=device)
            tidx = torch.randint(0, T, (batch_size,), device=device)
            u_t, u_tp1 = fit_trajs[idx, tidx], fit_trajs[idx, tidx + 1]
            data_loss = (snapshot_advance(u_t) - u_tp1).pow(2).mean()

            cidx = torch.randint(0, N, (batch_size,), device=device)
            sidx = torch.randint(0, T, (batch_size,), device=device)
            u0 = fit_trajs[cidx, sidx]
            s = int(torch.randint(1, max(2, H // 2 + 1), (1,)).item())
            t = int(torch.randint(1, max(2, H - s + 1), (1,)).item())
            direct = model(u0, delta_steps=float(s + t), forcing=None)
            comp = model(model(u0, delta_steps=float(s), forcing=None),
                         delta_steps=float(t), forcing=None)
            sg_loss = (direct - comp).pow(2).mean()
            loss = data_loss + lam * sg_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_data += data_loss.item()
            ep_sg += sg_loss.item()
            nb += 1
        sched.step()
        ep_data /= nb
        ep_sg /= nb
        msg = (f"[{log_prefix} {epoch+1:4d}/{n_epochs}] data={ep_data:.4e} sg={ep_sg:.4e} "
               f"lsg={lam:.3f} lr={opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.1f}s)")
        if not np.isfinite(ep_data + ep_sg):
            print(msg + "  NON-FINITE -- reverting", flush=True)
            model.load_state_dict(best_state)
            continue
        if (epoch + 1) % val_every == 0 or epoch == n_epochs - 1:
            model.eval()
            val_err, used = rollout_val_error(model, val_trajs, val_horizon, mode, substeps)
            msg += f"  val_rollout{used}={val_err:.4e}"
            if val_err == val_err and val_err < best_val:
                best_val, best_state = val_err, copy.deepcopy(model.state_dict())
                msg += "  *best*"
        print(msg, flush=True)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pt"))
    torch.save(best_state, os.path.join(save_dir, "best_model.pt"))
    print(f"[{log_prefix}] best_val_rollout_error={best_val:.4e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["fixed", "step"], required=True)
    ap.add_argument("--stage", choices=["baseline", "asg", "sg"], required=True)
    ap.add_argument("--lambda-sg", type=float, default=0.01, help="sg stage: weight of the semigroup penalty")
    ap.add_argument("--init-ckpt", required=True, help="checkpoint to start from, or 'scratch' for random init")
    ap.add_argument("--out-variant", required=True, help="output sub-directory name")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-horizon", type=int, default=50)
    ap.add_argument("--ramp-epochs", type=int, default=None,
                    help="ramp length of the consistency weight (default: min(20, epochs // 3))")
    ap.add_argument("--freeze-except", default=None,
                    help="comma-separated substrings; only parameters whose name contains one of them "
                         "stay trainable")
    ap.add_argument("--horizon-M", type=int, default=None, help="override registry horizon_M")
    ap.add_argument("--lambda-cc", type=float, default=None, help="override registry lambda_cc")
    ap.add_argument("--n-starts", type=int, default=None, help="override registry n_starts")
    ap.add_argument("--substeps", type=int, default=None, help="override registry substeps")
    ap.add_argument("--modes", type=int, default=None, help="override model_cfg modes")
    ap.add_argument("--width", type=int, default=None, help="override model_cfg width")
    ap.add_argument("--extra-cfg", default=None,
                    help="JSON dict merged into model_cfg, e.g. '{\"modes_x\":20,\"modes_y\":20,\"width\":64}'")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=None,
                    help="RNG seed; if set, outputs go to <out_variant>/seeds/seed_<N>/")
    ap.add_argument("--out-root", default=None, help="output root (default: <ASG_OUT_ROOT>/staged_<mode>)")
    ap.add_argument("--cache-dir", default=None, help="dataset cache folder (default: <ASG_CACHE_ROOT>/<task>)")
    a = ap.parse_args()

    if a.seed is not None:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        print(f"[seed] all RNG seeded to {a.seed}", flush=True)

    spec = get_task(a.task)
    tshort = task_short(spec.name)
    save_dir = os.path.join(a.out_root or default_out_root(a.mode), "checkpoints",
                            spec.dim, tshort, a.model, a.out_variant)
    if a.seed is not None:
        save_dir = os.path.join(save_dir, "seeds", f"seed_{a.seed}")

    cache = a.cache_dir or paths.cache_dir(a.task)
    train_trajs, _, _ = spec.data_loader(
        n_train=spec.data_cfg["n_train"], n_test=spec.data_cfg["n_test"],
        t_train=spec.data_cfg["t_train"], t_test=spec.data_cfg["t_test"],
        device=a.device, cache_dir=cache)
    val_trajs = train_trajs[-a.n_val:]
    fit_trajs = train_trajs[:-a.n_val]
    log_prefix = f"{a.task}/{a.model}/{a.mode}/{a.stage}"
    print(f"[{log_prefix}] train_trajs {tuple(train_trajs.shape)} -> "
          f"fit {tuple(fit_trajs.shape)} + val {tuple(val_trajs.shape)}", flush=True)

    cfg = dict(**spec.model_cfg, state_channels=train_trajs.shape[-1])
    if a.modes is not None:
        cfg["modes"] = a.modes
    if a.width is not None:
        cfg["width"] = a.width
    if a.extra_cfg:
        cfg.update(json.loads(a.extra_cfg))
    build = build_step_model if a.mode == "step" else build_fixed_model
    model = build(spec.dim, a.model, cfg, a.device)
    print(f"[{log_prefix}] model_cfg={cfg}  "
          f"n_params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    if a.init_ckpt == "scratch":
        print(f"[{log_prefix}] init random (from scratch)", flush=True)
    else:
        sd = torch.load(a.init_ckpt, map_location=a.device, weights_only=False)
        if isinstance(sd, dict) and "model_state" in sd:
            sd = sd["model_state"]
        model.load_state_dict(sd, strict=False)
        print(f"[{log_prefix}] init from {a.init_ckpt}", flush=True)

    if a.freeze_except:
        keep = [s.strip() for s in a.freeze_except.split(",") if s.strip()]
        n_trainable, n_total = 0, 0
        for name, p in model.named_parameters():
            n_total += p.numel()
            p.requires_grad = any(s in name for s in keep)
            if p.requires_grad:
                n_trainable += p.numel()
        print(f"[{log_prefix}] freeze-except={keep} -> "
              f"{n_trainable:,}/{n_total:,} params trainable ({100*n_trainable/n_total:.1f}%)", flush=True)

    tc = spec.train_cfg
    substeps = a.substeps if a.substeps is not None else tc.get("substeps", 1)
    print(f"[{log_prefix}] substeps={substeps} epochs={a.epochs}", flush=True)
    if a.stage == "baseline":
        train_loop_baseline(model, fit_trajs, val_trajs, a.epochs, tc.get("lr", 1e-3) * 0.5,
                            tc.get("batch_size", 8), tc.get("bpe", 50),
                            a.val_every, a.val_horizon, substeps, a.mode,
                            save_dir, log_prefix)
    elif a.stage == "sg":
        horizon_M = a.horizon_M if a.horizon_M is not None else tc.get("horizon_M", 20)
        print(f"[{log_prefix}] unanchored semigroup penalty  lambda_sg={a.lambda_sg} horizon_M={horizon_M}", flush=True)
        train_loop_sg(model, fit_trajs, val_trajs, a.epochs, tc.get("lr", 1e-3) * 0.5,
                      tc.get("batch_size", 8), tc.get("bpe", 50),
                      horizon_M=horizon_M, lambda_sg=a.lambda_sg,
                      ramp_epochs=(a.ramp_epochs if a.ramp_epochs is not None else min(20, a.epochs // 3)),
                      val_every=a.val_every, val_horizon=a.val_horizon,
                      substeps=substeps, mode=a.mode, save_dir=save_dir, log_prefix=log_prefix)
    else:
        horizon_M = a.horizon_M if a.horizon_M is not None else tc.get("horizon_M", 20)
        n_starts = a.n_starts if a.n_starts is not None else tc.get("n_starts", 4)
        lambda_cc = a.lambda_cc if a.lambda_cc is not None else tc.get("lambda_cc", 0.5)
        print(f"[{log_prefix}] horizon_M={horizon_M} n_starts={n_starts} lambda_cc={lambda_cc}", flush=True)
        train_loop_asg(model, fit_trajs, val_trajs, a.epochs, tc.get("lr", 1e-3) * 0.5,
                       tc.get("batch_size", 8), tc.get("bpe", 50),
                       horizon_M=horizon_M, n_starts=n_starts,
                       lambda_cc=lambda_cc,
                       ramp_epochs=(a.ramp_epochs if a.ramp_epochs is not None else min(20, a.epochs // 3)),
                       val_every=a.val_every, val_horizon=a.val_horizon,
                       substeps=substeps, mode=a.mode,
                       save_dir=save_dir, log_prefix=log_prefix)
    print(f"[{log_prefix}] DONE -> {save_dir}", flush=True)


if __name__ == "__main__":
    main()
