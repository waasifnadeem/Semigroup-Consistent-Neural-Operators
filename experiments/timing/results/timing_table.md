Seconds per training epoch (FNO, seed 1, NVIDIA A100-SXM4-40GB, median over epochs 2..10 of a 10-epoch run; the ratio in parentheses is relative to the fixed-step baseline of the same row, except for ASG-Data, where it is relative to the step-conditioned baseline).

| Task | Baseline | MST | ASG-Hyb | Step-cond. baseline | ASG-Data |
|---|---:|---:|---:|---:|---:|
| Adv-1D | 0.27 (1.0x) | 1.42 (5.3x) | 3.42 (12.6x) | 0.28 (1.0x) | 5.28 (18.7x) |
| Burgers-1D | 0.27 (1.0x) | 1.45 (5.3x) | 3.51 (12.9x) | 0.29 (1.1x) | 5.42 (18.9x) |
| CFD-1D | 0.26 (1.0x) | n/a [a] | 4.73 (18.0x) | 0.89 (3.4x) [b] | 19.10 (21.4x) [b,c] |
| DS-1D | 0.29 (1.0x) | 3.69 (12.9x) | 8.83 (30.8x) | 0.27 (1.0x) | 5.29 (19.3x) |
| NS-2D | 0.40 (1.0x) | 7.42 (18.7x) [d] | 17.75 (44.6x) [d] | 0.38 (1.0x) | 7.64 (19.9x) |
| DR-2D | 0.70 (1.0x) | 12.83 (18.4x) [d] | 31.20 (44.8x) [d] | 0.70 (1.0x) | 7.82 (11.2x) [c] |

[a] Not applicable: the trainer of this row (run.train_staged) samples independent single-launch windows and has no launch set to reduce. With one window per batch instead of four it takes 4.34 s per epoch.
[b] Trained with 4 model calls per data snapshot; the fixed-step columns of the row use 1, so a ratio to the fixed-step baseline mixes the two settings.
[c] Step-conditioned consistency loss of run.train_staged (endpoint-anchored composed rollouts), not the multi_jump_data_cc loss of the other rows.
[d] First of 2 phases of the recipe; the continuation that follows it is not timed.
