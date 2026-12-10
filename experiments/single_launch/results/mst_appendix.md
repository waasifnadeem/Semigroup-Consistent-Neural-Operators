# Single-launch multi-step training (MST) against ASG-Hyb

GMean of the per-step relative L2 error of an autoregressive rollout, over the finite positive steps (200 steps; 100 for CFD-1D). MST is the ASG-Hyb objective with one launch point (n_starts=1); ASG-Hyb uses four. Mean is the arithmetic mean over the seeds shown. best = best_model.pt (lowest training loss, no validation data), final = final_model.pt (last epoch). Epochs is the count read from the training record of the run, the most common one over the seeds.

## Main block: FNO, MST and ASG-Hyb at the same epoch count

| Experiment | Method | Checkpoint | Epochs | Mean | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| Adv-1D FNO | Base | best | 1000 | 0.7138 | 0.7138 (c) | 0.7138 | 0.7138 (ce) |
| Adv-1D FNO | Base | final | 1000 | 0.7138 | 0.7138 (c) | 0.7138 | 0.7138 (ce) |
| Adv-1D FNO | MST | best | 500 | 0.0317 | 0.0211 | 0.0316 | 0.0426 (f) |
| Adv-1D FNO | MST | final | 500 | 0.0298 | 0.0281 | 0.0329 | 0.0285 (f) |
| Adv-1D FNO | ASG-Hyb | best | 500 | 0.0186 | 0.0212 (ce) | 0.0198 | 0.0147 (f) |
| Adv-1D FNO | ASG-Hyb | final | 500 | 0.0294 | 0.0342 (ce) | 0.0396 | 0.0145 (f) |
| Burgers-1D FNO | Base | best | 2000 | 4.52e+03 | 2.3501 (c) | 3.4706 | 1.35e+04 |
| Burgers-1D FNO | Base | final | 2000 | 6.66e+03 | 1.91e+02 (c) | 3.1785 | 1.98e+04 |
| Burgers-1D FNO | MST | best | 2000 | 0.6441 | 0.7378 | 0.5475 | 0.6471 |
| Burgers-1D FNO | MST | final | 2000 | 0.6221 | 0.7324 | 0.5479 | 0.5861 |
| Burgers-1D FNO | ASG-Hyb | best | 2000 | 0.6139 | 0.7875 (ce) | 0.5154 | 0.5388 (b) |
| Burgers-1D FNO | ASG-Hyb | final | 2000 | 0.6718 (n=2) | 0.7983 (ce) | 0.5454 | n/a |
| DS-1D FNO | Base | best | 1000 | 0.7696 | 0.8225 (c) | 0.7405 | 0.7457 |
| DS-1D FNO | Base | final | 1000 | 0.7422 | 0.7424 (c) | 0.7403 | 0.7438 |
| DS-1D FNO | MST | best | 500 | 0.2426 | 0.3099 | 0.2095 | 0.2085 |
| DS-1D FNO | MST | final | 500 | 0.2350 | 0.3063 | 0.1993 | 0.1993 |
| DS-1D FNO | ASG-Hyb | best | 500 | 0.1015 | 0.0785 (c) | 0.1302 | 0.0957 |
| DS-1D FNO | ASG-Hyb | final | 500 | 0.1196 | 0.1263 (c) | 0.1532 | 0.0794 |

- (b) trained for a different number of epochs than the Epochs column says.
- (c) no readable training record next to the checkpoint, epochs and schedule not verified.
- (e) final_model.pt is older than best_model.pt, so the two files cannot be attributed to one run.
- (f) step learning-rate period differs from the paired run of the other launch setting (one of the two was resumed from a shorter schedule).
- Base uses its own epoch budget (Epochs column), not that of MST and ASG-Hyb.
- Seed 0 of Base and ASG-Hyb are the main-table checkpoints, for which no training record was kept (mark c); seeds 1 and 2 are separate runs of the same recipe. All MST runs were trained for this comparison as single runs without resume.
- Adv-1D: the paper recipe trains ASG-Hyb for 300 epochs and then resumes to 500, which keeps the step learning-rate schedule of the 300-epoch launch. MST was trained as one 500-epoch run (period 125 epochs, last rate 6.3e-05). ASG-Hyb seed(s) 2 carry the resumed schedule (period 75 epochs, last rate 1.6e-05; mark f), seed 1 is a single 500-epoch run (period 125 epochs, last rate 6.3e-05) and the schedule of seed 0 is not recorded. Seed 1 is the only Adv-1D pair verified to differ in the number of launch points alone.
- Adv-1D and Burgers-1D, ASG-Hyb seed 0: the final checkpoint is older than its best checkpoint (mark e), so the final value may belong to an earlier run. It is shown but left out of the matched pairs below.
- Burgers-1D seed 2: the ASG-Hyb run was stopped after 147 of 2000 epochs (mark b) and has no final checkpoint, so that pair is not budget matched.
- Adv-1D Base seed 2: the training record is unreadable; the training log of that run ends at epoch 510 of a 300-epoch run resumed toward 1000 epochs. The Adv-1D baseline GMean is the same for every seed and budget evaluated here.

### MST against ASG-Hyb per pair set (main block)

| Experiment | Checkpoint | Pairs | Seeds | MST | ASG-Hyb | MST / ASG-Hyb | MST at or below |
|---|---|---|---|---|---|---|---|
| Adv-1D FNO | best | all | 0, 1, 2 | 0.0317 | 0.0186 | 1.71 | 1 of 3 |
| Adv-1D FNO | best | no known mismatch | 0, 1 | 0.0263 | 0.0205 | 1.28 | 1 of 2 |
| Adv-1D FNO | best | record-verified | 1 | 0.0316 | 0.0198 | 1.59 | 0 of 1 |
| Adv-1D FNO | final | all | 0, 1, 2 | 0.0298 | 0.0294 | 1.01 | 2 of 3 |
| Adv-1D FNO | final | no known mismatch | 1 | 0.0329 | 0.0396 | 0.83 | 1 of 1 |
| Adv-1D FNO | final | record-verified | 1 | 0.0329 | 0.0396 | 0.83 | 1 of 1 |
| Burgers-1D FNO | best | all | 0, 1, 2 | 0.6441 | 0.6139 | 1.05 | 1 of 3 |
| Burgers-1D FNO | best | no known mismatch | 0, 1 | 0.6427 | 0.6514 | 0.99 | 1 of 2 |
| Burgers-1D FNO | best | record-verified | 1 | 0.5475 | 0.5154 | 1.06 | 0 of 1 |
| Burgers-1D FNO | final | all | 0, 1 | 0.6401 | 0.6718 | 0.95 | 1 of 2 |
| Burgers-1D FNO | final | no known mismatch | 1 | 0.5479 | 0.5454 | 1.00 | 0 of 1 |
| Burgers-1D FNO | final | record-verified | 1 | 0.5479 | 0.5454 | 1.00 | 0 of 1 |
| DS-1D FNO | best | all | 0, 1, 2 | 0.2426 | 0.1015 | 2.39 | 0 of 3 |
| DS-1D FNO | best | no known mismatch | 0, 1, 2 | 0.2426 | 0.1015 | 2.39 | 0 of 3 |
| DS-1D FNO | best | record-verified | 1, 2 | 0.2090 | 0.1130 | 1.85 | 0 of 2 |
| DS-1D FNO | final | all | 0, 1, 2 | 0.2350 | 0.1196 | 1.96 | 0 of 3 |
| DS-1D FNO | final | no known mismatch | 0, 1, 2 | 0.2350 | 0.1196 | 1.96 | 0 of 3 |
| DS-1D FNO | final | record-verified | 1, 2 | 0.1993 | 0.1163 | 1.71 | 0 of 2 |

- all: every seed for which both checkpoints exist. no known mismatch: equal epochs, equal step learning-rate period, and for final checkpoints no final file older than the best file of its run. record-verified: in addition, both training records are readable (this drops seed 0, whose ASG-Hyb checkpoint has no training record).
- MST at or below: number of pairs in which the MST GMean is at most the ASG-Hyb GMean.
- Adv-1D best, seed 0: left out of "record-verified" (no readable training record for ASG-Hyb).
- Adv-1D best, seed 2: left out of "no known mismatch" and the narrower sets (step learning-rate period 125 against 75 epochs).
- Adv-1D final, seed 0: left out of "no known mismatch" and the narrower sets (ASG-Hyb final checkpoint older than its best checkpoint).
- Adv-1D final, seed 2: left out of "no known mismatch" and the narrower sets (step learning-rate period 125 against 75 epochs).
- Burgers-1D best, seed 0: left out of "record-verified" (no readable training record for ASG-Hyb).
- Burgers-1D best, seed 2: left out of "no known mismatch" and the narrower sets (2000 against 147 epochs).
- Burgers-1D final, seed 0: left out of "no known mismatch" and the narrower sets (ASG-Hyb final checkpoint older than its best checkpoint).
- Burgers-1D final, seed 2: left out of "all" and the narrower sets (no ASG-Hyb checkpoint).
- DS-1D best, seed 0: left out of "record-verified" (no readable training record for ASG-Hyb).
- DS-1D final, seed 0: left out of "record-verified" (no readable training record for ASG-Hyb).

## Secondary block

### CFD-1D, 100-step rollout, registry recipe (not the paper recipe)

| Experiment | Method | Checkpoint | Epochs | Mean | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| CFD-1D FNO | Base | best | 500 | 9.0206 | 8.8614 | 2.1851 | 16.0152 |
| CFD-1D FNO | Base | final | 500 | 4.51e+04 | 5.40e+02 | 3.3423 | 1.35e+05 |
| CFD-1D FNO | MST | best | 500 | 2.62e+03 | 1.5725 (a) | 2.17e+02 (a) | 7.65e+03 (a) |
| CFD-1D FNO | MST | final | 500 | 0.6065 | 0.6687 | 0.5678 | 0.5829 |
| CFD-1D FNO | ASG-Hyb | best | 500 | 2.62e+03 | 1.5725 (a) | 2.17e+02 (a) | 7.65e+03 (a) |
| CFD-1D FNO | ASG-Hyb | final | 500 | 0.5711 | 0.5940 | 0.5843 | 0.5349 |
| CFD-1D RNO | MST | best | 500 | 87.5851 | 1.1809 (a) | 2.13e+02 (a) | 48.1041 (a) |
| CFD-1D RNO | MST | final | 500 | 0.5348 | 0.5062 | 0.5796 | 0.5186 |
| CFD-1D RNO | ASG-Hyb | best | 500 | 87.5851 | 1.1809 (a) | 2.13e+02 (a) | 48.1041 (a) |
| CFD-1D RNO | ASG-Hyb | final | 500 | 0.5641 | 0.5494 | 0.6181 | 0.5248 |

- (a) checkpoint file is byte-identical to the one of the other launch setting (MST against ASG-Hyb), same seed.
- Both launch settings were trained with the generic trainer at registry settings (4 substeps, width 64, 32 modes). The paper's CFD-1D ASG-Hyb uses a different recipe (1 substep, larger FNO), so these rows compare one launch against four under a common recipe and do not reproduce the paper cell.
- best_model.pt is selected inside the data-only curriculum phase, before the semigroup term is switched on, where the two launch settings are the same run (mark a). Only the final rows compare them.

### DR-2D, paper recipe in two stages (400 epochs, then 100 more at horizon 30)

| Experiment | Method | Checkpoint | Epochs | Mean | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| DR-2D FNO | Base | best | n/a | 0.4293 | 0.4754 (c) | 0.4141 (c) | 0.3984 (c) |
| DR-2D FNO | Base | final | n/a | 0.9457 | 1.8423 (c) | 0.5447 (c) | 0.4499 (c) |
| DR-2D FNO | MST, 400 ep. | best | 400 | 0.3526 | 0.3299 | 0.3129 | 0.4152 |
| DR-2D FNO | MST, 400 ep. | final | 400 | 0.3961 | 0.4365 | 0.3419 | 0.4098 |
| DR-2D FNO | ASG-Hyb, 400 ep. | best | 400 | 0.3215 (n=2) | n/a | 0.3243 | 0.3187 |
| DR-2D FNO | ASG-Hyb, 400 ep. | final | 400 | 0.3388 (n=2) | n/a | 0.3325 | 0.3451 |
| DR-2D FNO | MST, 400 + 100 ep. | best | 500 | 0.3330 (n=1) | n/a | n/a | 0.3330 |
| DR-2D FNO | MST, 400 + 100 ep. | final | 500 | 0.3195 | 0.3091 | 0.3100 | 0.3393 |
| DR-2D FNO | MST, 400 + 100 ep. | best, else final | 500 | 0.3174 | 0.3091 | 0.3100 | 0.3330 |
| DR-2D FNO | ASG-Hyb, 400 + 100 ep. | best | n/a | 0.3104 (n=1) | 0.3104 (cd) | n/a | n/a |
| DR-2D FNO | ASG-Hyb, 400 + 100 ep. | final | 500 | 0.3152 | 0.3104 (cd) | 0.3221 | 0.3131 |
| DR-2D FNO | ASG-Hyb, 400 + 100 ep. | best, else final | 500 | 0.3152 | 0.3104 (cd) | 0.3221 | 0.3131 |
| DR-2D RNO | Base | best | n/a | 0.5115 | 0.4333 (c) | 0.6227 (c) | 0.4785 (c) |
| DR-2D RNO | Base | final | n/a | 1.9921 | 0.4989 (c) | 0.4614 (c) | 5.0161 (c) |
| DR-2D RNO | MST, 400 ep. | best | 400 | 0.3418 | 0.3475 | 0.3573 | 0.3207 |
| DR-2D RNO | MST, 400 ep. | final | 400 | 0.4268 | 0.5811 | 0.3946 | 0.3048 |
| DR-2D RNO | ASG-Hyb, 400 ep. | best | 400 | 0.4425 (n=2) | n/a | 0.4748 | 0.4103 |
| DR-2D RNO | ASG-Hyb, 400 ep. | final | 400 | 0.4761 (n=2) | n/a | 0.4403 | 0.5118 |
| DR-2D RNO | MST, 400 + 100 ep. | final | 500 | 0.3341 | 0.3545 | 0.3583 | 0.2895 |
| DR-2D RNO | MST, 400 + 100 ep. | best, else final | 500 | 0.3341 | 0.3545 | 0.3583 | 0.2895 |
| DR-2D RNO | ASG-Hyb, 400 + 100 ep. | best | n/a | 0.3527 (n=1) | 0.3527 (cd) | n/a | n/a |
| DR-2D RNO | ASG-Hyb, 400 + 100 ep. | final | 500 | 0.4065 | 0.3527 (cd) | 0.4231 | 0.4438 |
| DR-2D RNO | ASG-Hyb, 400 + 100 ep. | best, else final | 500 | 0.4065 | 0.3527 (cd) | 0.4231 | 0.4438 |

- (c) no readable training record next to the checkpoint, epochs and schedule not verified.
- (d) best_model.pt and final_model.pt of this run are the same file content.
- Most continuation runs kept only final_model.pt. Seed 0 of Base and ASG-Hyb are the main-table checkpoints (no separate 400-epoch stage, no training record).
- Rows "best, else final" follow the checkpoint selection of the paper pipeline: best_model.pt when the run kept one, otherwise final_model.pt.
- The seed-0 best-checkpoint values of Base and ASG-Hyb equal the main-table values.
- Arrays: 0 rolled out by eval_arms.py against the 200-step reference file, 47 imported from an earlier evaluation of the same checkpoints (0 of them older than their checkpoint).

### Longer single-launch budgets (FNO)

| Experiment | Method | Checkpoint | Epochs | Mean | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| Adv-1D FNO | MST | best | 500 | 0.0317 | 0.0211 | 0.0316 | 0.0426 |
| Adv-1D FNO | MST | final | 500 | 0.0298 | 0.0281 | 0.0329 | 0.0285 |
| Adv-1D FNO | MST, matched wall-clock | best | 1210 | 0.1155 | 0.0503 | 0.0292 | 0.2669 |
| Adv-1D FNO | MST, matched wall-clock | final | 1210 | 0.1102 | 0.0612 | 0.0146 | 0.2547 |
| Adv-1D FNO | MST, longer | best | 2500 | 28.9378 | 0.0316 | 0.0816 | 86.7003 |
| Adv-1D FNO | MST, longer | final | 2500 | 79.2184 | 0.0523 | 0.0761 | 2.38e+02 |
| Adv-1D FNO | ASG-Hyb | best | 500 | 0.0186 | 0.0212 (ce) | 0.0198 | 0.0147 |
| Adv-1D FNO | ASG-Hyb | final | 500 | 0.0294 | 0.0342 (ce) | 0.0396 | 0.0145 |
| Adv-1D FNO | Base, matched wall-clock | best | 8407 | 0.7138 (n=2) | n/a | 0.7138 | 0.7138 (b) |
| Adv-1D FNO | Base, matched wall-clock | final | 8407 | 0.7138 (n=2) | n/a | 0.7138 | 0.7138 (b) |
| Burgers-1D FNO | Base, matched wall-clock | best | 25139 | 8.29e+05 (n=1) | n/a | 8.29e+05 | n/a |
| Burgers-1D FNO | Base, matched wall-clock | final | 25139 | 7.92e+04 (n=1) | n/a | 7.92e+04 | n/a |
| DS-1D FNO | MST | best | 500 | 0.2426 | 0.3099 | 0.2095 | 0.2085 |
| DS-1D FNO | MST | final | 500 | 0.2350 | 0.3063 | 0.1993 | 0.1993 |
| DS-1D FNO | MST, matched wall-clock | best | 1230 | 0.2285 | 0.0979 | 0.2519 | 0.3357 |
| DS-1D FNO | MST, matched wall-clock | final | 1230 | 0.1107 | 0.0762 | 0.1396 | 0.1164 |
| DS-1D FNO | MST, longer | best | 1600 | 0.1900 | 0.1040 | 0.1305 | 0.3355 |
| DS-1D FNO | MST, longer | final | 1600 | 0.1071 | 0.0920 | 0.1149 | 0.1143 |
| DS-1D FNO | ASG-Hyb | best | 500 | 0.1015 | 0.0785 (c) | 0.1302 | 0.0957 |
| DS-1D FNO | ASG-Hyb | final | 500 | 0.1196 | 0.1263 (c) | 0.1532 | 0.0794 |
| DS-1D FNO | Physics only | best | 500 | 0.4919 | 0.5026 | 0.4873 | 0.4856 |
| DS-1D FNO | Physics only | final | 500 | 0.4778 | 0.4873 | 0.4778 | 0.4682 |
| DS-1D FNO | Base, matched wall-clock | best | 19420 | 0.7400 (n=2) | n/a | 0.7400 | 0.7400 (b) |
| DS-1D FNO | Base, matched wall-clock | final | 19420 | 0.7440 (n=2) | n/a | 0.7435 | 0.7445 (b) |

- (b) trained for a different number of epochs than the Epochs column says.
- (c) no readable training record next to the checkpoint, epochs and schedule not verified.
- (e) final_model.pt is older than best_model.pt, so the two files cannot be attributed to one run.
- Matched wall-clock: MST trained for the number of epochs that costs the same time as 500 ASG-Hyb epochs on the same GPU; longer: a larger budget still. Each is a fresh run, not a continuation, because the step learning-rate schedule scales with the epoch count.
- Adv-1D: single-launch training is unstable at the longer budgets on one seed (matched wall-clock: seed 2 final 0.2547; longer: seed 2 final 2.38e+02).
- Physics only: data loss plus one-step PDE residual, semigroup term off.
- Base, matched wall-clock: the baseline trained for the wall-clock of the ASG-Hyb run of that seed.
- The MST and ASG-Hyb rows at 500 epochs repeat the main block; its footnotes on seed 0 and on the Adv-1D schedule apply.
