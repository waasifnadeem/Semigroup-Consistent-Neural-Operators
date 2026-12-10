"""Shared training loop for fixed-step and step-conditioned operators.

Variants:
  baseline             one-step data loss
  hybrid_cc            one-step data loss + multi-launch endpoint anchor (hybrid_anchor_loss),
                       optionally with a Crank-Nicolson residual supplied by the caller
  multi_jump_data_cc   one-step data loss + multi-jump data anchor (multi_jump_data_cc_loss)

The losses average over all dimensions of the state, so 1D and 2D fields use the same code.
The residual is used only if the caller passes pde_residual_fn and a positive lambda_pde or
lambda_phys.

Each epoch writes last_checkpoint.pt (model, optimiser, scheduler, history) and, when the
epoch total is the lowest so far, best_model.pt. final_model.pt is written at the end.
"""
import math
import os
import time

import torch
import torch.nn as nn

from run.losses import (apply_operator, apply_operator_checkpointed, hybrid_anchor_loss,
                        multi_jump_data_cc_loss)


def _make_step_fn(model):
    def step(state, forcing):
        return apply_operator_checkpointed(model, state, 1.0, forcing=forcing)
    return step


def _lambda_cc_at(epoch, lambda_cc, ramp_epochs, cc_schedule, lambda_cc_start,
                  lambda_cc_end, warmup_epochs, cc_decay_epochs=50):
    """Weight of the consistency term at an epoch.

    'ramp'   zero during warmup_epochs, then linear from 0 to lambda_cc over ramp_epochs.
    'decay'  linear warmup to lambda_cc_start, cosine decay to lambda_cc_end until epoch
             cc_decay_epochs, constant afterwards.
    """
    if cc_schedule == "decay":
        if epoch < warmup_epochs:
            return lambda_cc_start * (epoch + 1) / max(1, warmup_epochs)
        prog = (epoch - warmup_epochs) / max(1, cc_decay_epochs - warmup_epochs)
        prog = min(1.0, max(0.0, prog))
        return lambda_cc_end + 0.5 * (lambda_cc_start - lambda_cc_end) * (
            1.0 + math.cos(math.pi * prog))
    if epoch < warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return lambda_cc
    return lambda_cc * min(1.0, (epoch - warmup_epochs + 1) / ramp_epochs)


def train(model, model_name, variant, train_trajs, save_dir,
          n_epochs=300, lr=1e-3, batch_size=8, batches_per_epoch=50,
          horizon_M=30, n_starts=4, J=4, lambda_cc=1.0, lambda_data=1.0,
          lambda_spread=0.1, lambda_endpoint=1.0, lambda_phys=0.5,
          lambda_pde=0.0, pde_only_epochs=0,
          pde_residual_fn=None,
          cc_batch_size=None,
          warmup_epochs=0, ramp_epochs=30,
          cc_schedule=None, lambda_cc_start=10.0, lambda_cc_end=0.5,
          cc_decay_epochs=50,
          data_only_epochs=0, cc_short_epochs=0, horizon_short=None,
          substeps=1, bench_label="2D diff-react",
          forcing_bank=None,
          pde_skip_t0=False, cc_min_start=0,
          grad_clip=1.0, device="cuda", log_every=1,
          resume=True):
    """Train one (model, variant). train_trajs: (N, T + 1, ..., C).

    cc_schedule is 'ramp' or 'decay'; None selects 'decay' for hybrid_cc and 'ramp'
    otherwise. With data_only_epochs or cc_short_epochs set, a curriculum replaces the
    schedule: data only, then the consistency term at horizon_short, then at horizon_M, with
    the weight ramped from the end of the data-only phase.

    lambda_spread applies to multi_jump_data_cc; hybrid_cc runs without a spread term.
    """
    if cc_schedule is None:
        cc_schedule = "decay" if variant == "hybrid_cc" else "ramp"
    if cc_schedule == "decay":
        warmup_epochs = max(warmup_epochs, 3)
    os.makedirs(save_dir, exist_ok=True)

    N = train_trajs.shape[0]
    T = train_trajs.shape[1] - 1
    dtype = train_trajs.dtype
    # The forcing enters the residual and the consistency rollout only; the one-step data
    # term calls the model without it.
    if forcing_bank is not None:
        forcing_bank = forcing_bank.to(device)
    horizon_M = min(horizon_M, T)
    cc_bs = cc_batch_size if cc_batch_size is not None else max(2, batch_size // 4)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, n_epochs // 4),
                                            gamma=0.5)

    history = {"data": [], "cc": [], "pde": [], "total": []}
    start_epoch = 0
    best = float("inf")

    last_ckpt = os.path.join(save_dir, "last_checkpoint.pt")
    if resume and os.path.isfile(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        if ck.get("optimizer_state") is not None:
            opt.load_state_dict(ck["optimizer_state"])
        if ck.get("scheduler_state") is not None:
            sched.load_state_dict(ck["scheduler_state"])
        history = ck.get("history", history)
        for key in ["data", "cc", "pde", "total"]:
            history.setdefault(key, [])
        start_epoch = int(ck.get("epoch", 0))
        best = ck.get("best", best)
        print(f"  Resumed {model_name}/{variant} from epoch {start_epoch}")

    step_fn = _make_step_fn(model)
    params = [p for p in model.parameters() if p.requires_grad]

    use_curriculum = (data_only_epochs > 0 or cc_short_epochs > 0)
    h_short = horizon_short if horizon_short is not None else max(2, horizon_M // 4)

    print("=" * 64)
    print(f"TRAIN {bench_label} - {model_name} / {variant}")
    print(f"  N={N} T={T} horizon_M={horizon_M} n_starts={n_starts} J={J}")
    if cc_schedule == "decay" and not use_curriculum:
        cc_str = (f"lambda_cc decay {lambda_cc_start}->{lambda_cc_end} over "
                  f"{cc_decay_epochs}ep (warmup {warmup_epochs}, cosine) lr={lr}")
    else:
        cc_str = f"lambda_cc ramp 0->{lambda_cc} ({ramp_epochs}ep)"
    print(f"  epochs={n_epochs} bs={batch_size} bpe={batches_per_epoch} "
          f"lambda_data={lambda_data}  {cc_str}")
    if substeps > 1:
        print(f"  substeps={substeps} (model step dt/{substeps}; residual at every "
              f"sub-step, lambda_pde={lambda_pde} lambda_phys={lambda_phys})")
    if use_curriculum:
        p1 = data_only_epochs
        p2 = data_only_epochs + cc_short_epochs
        print(f"  curriculum: [0,{p1}) data-only | [{p1},{p2}) data+cc(M={h_short}) "
              f"| [{p2},{n_epochs}) data+cc(M={horizon_M})  "
              f"lambda_cc ramp->{lambda_cc} ({ramp_epochs}ep)")
    print("=" * 64, flush=True)

    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()
        model.train()
        active_horizon = horizon_M
        if use_curriculum:
            lam_data = lambda_data
            if epoch < data_only_epochs:
                lam = 0.0
            else:
                e_rel = epoch - data_only_epochs
                lam = (lambda_cc * min(1.0, (e_rel + 1) / ramp_epochs)
                       if ramp_epochs > 0 else lambda_cc)
                if cc_short_epochs > 0 and e_rel < cc_short_epochs:
                    active_horizon = h_short
        else:
            lam = _lambda_cc_at(epoch, lambda_cc, ramp_epochs, cc_schedule,
                                lambda_cc_start, lambda_cc_end, warmup_epochs,
                                cc_decay_epochs)
            # The data term is switched off during the first pde_only_epochs epochs.
            lam_data = 0.0 if epoch < pde_only_epochs else lambda_data

        ep_data = ep_cc = ep_pde = 0.0
        nb = 0
        for _ in range(batches_per_epoch):
            idx = torch.randint(0, N, (batch_size,), device=device)
            tidx = torch.randint(0, max(1, T), (batch_size,), device=device)
            u_t = train_trajs[idx, tidx]
            u_tp1 = train_trajs[idx, tidx + 1]
            f_batch = forcing_bank[idx] if forcing_bank is not None else None

            if substeps > 1:
                # The model step is dt/substeps: compose `substeps` calls to reach the next
                # data snapshot. The data loss is taken at the snapshot, the residual at
                # every call.
                u_cur = u_t
                pde_accum = torch.zeros((), device=device, dtype=dtype)
                keep = (tidx > 0) if pde_skip_t0 else None
                for _ in range(substeps):
                    u_nxt = apply_operator(model, u_cur, 1.0, forcing=None)
                    if lambda_pde > 0.0:
                        R = pde_residual_fn(u_cur.detach(), u_nxt, forcing=f_batch)
                        if keep is not None:
                            r2 = (R[keep].pow(2).mean() if keep.any()
                                  else torch.zeros((), device=device, dtype=dtype))
                        else:
                            r2 = R.pow(2).mean()
                        pde_accum = pde_accum + r2 / substeps
                    u_cur = u_nxt
                pred = u_cur
                data_loss = (pred - u_tp1).pow(2).mean()
                pde_loss = pde_accum
            else:
                pred = apply_operator(model, u_t, 1.0, forcing=None)
                data_loss = (pred - u_tp1).pow(2).mean()

                # One-step residual between the data state and the prediction; separate
                # from the residual on the rollout steps inside hybrid_anchor_loss.
                if lambda_pde > 0.0:
                    R = pde_residual_fn(u_t, pred, forcing=f_batch)
                    if pde_skip_t0:
                        # Skip pairs that start at the first frame.
                        keep = tidx > 0
                        pde_loss = (R[keep].pow(2).mean() if keep.any()
                                    else torch.zeros((), device=device, dtype=dtype))
                    else:
                        pde_loss = R.pow(2).mean()
                else:
                    pde_loss = torch.zeros((), device=device, dtype=dtype)

            if variant == "baseline" or lam == 0.0:
                cc_loss = torch.zeros((), device=device, dtype=dtype)
            elif variant == "hybrid_cc":
                cc_loss = hybrid_anchor_loss(
                    step_fn=step_fn, pde_residual_fn=pde_residual_fn,
                    train_trajs=train_trajs, horizon_M=active_horizon,
                    batch_size=cc_bs, n_starts=n_starts,
                    lambda_endpoint=lambda_endpoint, lambda_phys=lambda_phys,
                    lambda_spread=0.0, forcing_bank=forcing_bank, detach_seam=True,
                    substeps=substeps, min_start=cc_min_start,
                )
            elif variant == "multi_jump_data_cc":
                jidx = torch.randint(0, N, (batch_size,), device=device)
                u0 = train_trajs[jidx, 0]
                u_tgt = train_trajs[jidx, horizon_M]
                cc_loss = multi_jump_data_cc_loss(
                    model, u0, u_tgt, horizon_M=horizon_M, J=J, forcing=None,
                    step_conditioned=True,
                    lambda_spread=lambda_spread, spread_mode="mean_pairwise",
                )
            else:
                raise ValueError(variant)

            loss = lam_data * data_loss + lambda_pde * pde_loss + lam * cc_loss
            opt.zero_grad()
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            ep_data += data_loss.item()
            ep_cc += float(cc_loss.detach())
            ep_pde += float(pde_loss.detach())
            nb += 1

        sched.step()
        ep_data /= nb
        ep_cc /= nb
        ep_pde /= nb
        ep_total = lam_data * ep_data + lambda_pde * ep_pde + lam * ep_cc
        history["data"].append(ep_data)
        history["cc"].append(ep_cc)
        history["pde"].append(ep_pde)
        history["total"].append(ep_total)

        if (epoch + 1) % log_every == 0:
            cc_str = f" cc={ep_cc:.3e}" if variant != "baseline" else ""
            pde_str = f" pde={ep_pde:.3e}" if lambda_pde > 0 else ""
            print(f"[{epoch+1:4d}/{n_epochs}] data={ep_data:.3e}{pde_str}{cc_str} "
                  f"total={ep_total:.3e} lambda_data={lam_data:.2f} lambda_cc={lam:.2f} "
                  f"lr={opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.1f}s)",
                  flush=True)

        ckpt = dict(epoch=epoch + 1, model_state=model.state_dict(),
                    optimizer_state=opt.state_dict(),
                    scheduler_state=sched.state_dict(),
                    history=history, best=best)
        torch.save(ckpt, last_ckpt)
        if ep_total < best:
            best = ep_total
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pt"))
    print(f"  Saved {save_dir}/final_model.pt", flush=True)
    return model, history
