### final_model.pt (comparison of the two spread weights)

| Cell | GMean, $\lambda_{\mathrm{spr}}=0.1$ | GMean, $\lambda_{\mathrm{spr}}=0$ | Route dis., t=0, $\lambda_{\mathrm{spr}}=0.1$ | Route dis., t=0, $\lambda_{\mathrm{spr}}=0$ | Route dis., all windows, $\lambda_{\mathrm{spr}}=0.1$ | Route dis., all windows, $\lambda_{\mathrm{spr}}=0$ |
|---|---|---|---|---|---|---|
| Adv-1D / FNO | 0.664 (0.666, 0.661) | 0.665 (0.667, 0.663) | 0.0016 (0.0015, 0.0017) | 0.0016 (0.0016, 0.0016) | 0.0016 (0.0015, 0.0016) | 0.0016 (0.0016, 0.0016) |
| Burgers-1D / FNO | 11.122 (8.206, 14.038) | 0.908 (0.965, 0.852) | 0.1377 (0.1339, 0.1415) | 0.1498 (0.1454, 0.1542) | 0.0827 (0.0866, 0.0787) | 0.0766 (0.0679, 0.0852) |
| CFD-1D / RNO | 0.674 (0.646, 0.702) | 0.675 (0.690, 0.660) | 0.1690 (0.1657, 0.1723) | 0.1768 (0.1739, 0.1796) | 0.1915 (0.1860, 0.1970) | 0.2044 (0.2003, 0.2085) |
| NS-2D / FNO | 0.560 (0.551, 0.568) | 0.603 (0.629, 0.576) | 0.1709 (0.1924, 0.1494) | 0.1860 (0.2106, 0.1615) | 0.1256 (0.1430, 0.1081) | 0.1350 (0.1533, 0.1168) |
| DR-2D / TC-Conv | 0.131 (0.152, 0.111) | 0.177 (0.219, 0.136) | 0.0424 (0.0457, 0.0392) | 0.0466 (0.0503, 0.0429) | 0.0305 (0.0282, 0.0328) | 0.0328 (0.0327, 0.0329) |
| DS-1D / FNO | 0.274 (0.321, 0.228) | 0.265 (0.302, 0.228) | 0.0159 (0.0162, 0.0156) | 0.0179 (0.0183, 0.0174) | 0.0232 (0.0245, 0.0219) | 0.0202 (0.0180, 0.0224) |

### best_model.pt (main-table checkpoint, minimum of the total training loss)

| Cell | GMean, $\lambda_{\mathrm{spr}}=0.1$ | GMean, $\lambda_{\mathrm{spr}}=0$ | Route dis., t=0, $\lambda_{\mathrm{spr}}=0.1$ | Route dis., t=0, $\lambda_{\mathrm{spr}}=0$ | Route dis., all windows, $\lambda_{\mathrm{spr}}=0.1$ | Route dis., all windows, $\lambda_{\mathrm{spr}}=0$ | Best epoch, $\lambda_{\mathrm{spr}}=0.1$ | Best epoch, $\lambda_{\mathrm{spr}}=0$ |
|---|---|---|---|---|---|---|---|---|
| Adv-1D / FNO | 0.703 (0.695, 0.710) | 0.703 (0.695, 0.712) | 0.0022 (0.0015, 0.0030) | 0.0027 (0.0016, 0.0038) | 0.0021 (0.0013, 0.0030) | 0.0022 (0.0013, 0.0032) | 2 (w=0.03)<sup>b</sup>, 1 (w=0.02)<sup>b</sup> | 2 (w=0.03)<sup>b</sup>, 1 (w=0.02)<sup>b</sup> |
| Burgers-1D / FNO | 0.759 (0.874, 0.644) | 1.122 (1.535, 0.709) | 0.0999 (0.1340, 0.0658) | 0.0653 (0.0613, 0.0693) | 0.0632 (0.0856, 0.0408) | 0.0434 (0.0469, 0.0398) | 1903, 1 (w=0.02)<sup>b</sup> | 2 (w=0.03)<sup>b</sup>, 1 (w=0.02)<sup>b</sup> |
| CFD-1D / RNO | 0.709 (0.671, 0.747) | 0.709 (0.671, 0.747) | 1.2304 (1.7128, 0.7480) | 1.2304 (1.7128, 0.7480) | 2.0009 (2.7977, 1.2040) | 2.0009 (2.7977, 1.2040) | 100 (w=0)<sup>b</sup>, 100 (w=0)<sup>b</sup> | 100 (w=0)<sup>b</sup>, 100 (w=0)<sup>b</sup> |
| NS-2D / FNO | 0.576 (0.572, 0.581) | 0.617 (0.655, 0.579) | 0.1742 (0.2008, 0.1476) | 0.1885 (0.2178, 0.1591) | 0.1274 (0.1472, 0.1077) | 0.1362 (0.1563, 0.1160) | 463, 402 | 463, 402 |
| DR-2D / TC-Conv | 0.191 (0.220, 0.162) | 0.150 (0.135, 0.164) | 0.0400 (0.0405, 0.0395) | 0.0430 (0.0435, 0.0424) | 0.0297 (0.0269, 0.0324) | 0.0302 (0.0285, 0.0320) | 496, 475 | 476, 475 |
| DS-1D / FNO | 0.292 (0.355, 0.228) | 0.261 (0.298, 0.224) | 0.0158 (0.0162, 0.0153) | 0.0180 (0.0189, 0.0171) | 0.0230 (0.0238, 0.0223) | 0.0191 (0.0154, 0.0228) | 483, 499 | 383, 499 |

Entries are the arithmetic mean over seeds with the per-seed values in parentheses. Route disagreement: mean pairwise relative L2 distance between endpoints of routes of equal total length M, for the window launched at t=0 (the launch state of the training term) and averaged over all test windows [t, t+M].

b: best_model.pt was written before the consistency weight reached its full value (weight 0 means the data-only phase, where both arms are the same computation).

Runs trained in resumed stages (each ablation run repeats the stages of its partner; the step learning-rate schedule differs from a single-stage run):
- Adv-1D / FNO seed 2 (ablation): stages to epoch 300, 500, final learning rate 1.6e-05
- Adv-1D / FNO seed 2 (partner): stages to epoch 300, 500, final learning rate 1.6e-05
- NS-2D / FNO seed 2 (ablation): stages to epoch 300, 500, final learning rate 1.6e-05
- NS-2D / FNO seed 2 (partner): stages to epoch 300, 500, final learning rate 1.6e-05
- DR-2D / TC-Conv seed 2 (ablation): stages to epoch 400, 500, final learning rate 3.1e-05
- DR-2D / TC-Conv seed 2 (partner): stages to epoch 400, 500, final learning rate 3.1e-05

### Reproducibility of the stored checkpoint

- Adv-1D / FNO seed 1 best_model.pt: GMean 0.6950 (stored) vs 0.6950 (rerun); route disagreement at t=0 0.00148 vs 0.00148
- Adv-1D / FNO seed 1 final_model.pt: GMean 0.6659 (stored) vs 0.6659 (rerun); route disagreement at t=0 0.00155 vs 0.00155

