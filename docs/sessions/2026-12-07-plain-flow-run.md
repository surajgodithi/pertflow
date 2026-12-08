# 2026-12-07 (evening) — Main run stopped: plain flow does not learn the knockdown

## What happened

- Started the main run (`configs/d2000.yaml`, compiled, 420 cells/s) at 14:13 PT on the L40S
  after restarting the stopped instance took 6 attempts (no capacity in its zone).
- Watched it hourly. Validation never reached mean shift and drifted toward "no change", so it was
  **stopped by hand at step 39,700 of 150,000** (17:45 PT, about 3.5 h, roughly $6.5).
- The run is kept as the **plain-flow result**, renamed `runs/d2000_plain` so a new
  `runs/d2000` does not `--resume` from it. Copies: laptop `runs/d2000_plain/` (no `last.pt`),
  `s3://pertflow-645111675470/runs/d2000_plain/`, and the instance's disk (with `last.pt`).
  `best.pt` is from step 5,000 (the best `val_pearson_delta`, 0.029).
- Instance `i-037c99370340e16d4` stopped. Hourly check cancelled.

## Results

Validation, 32 knockdowns x 64 cells (`train.py`'s own validation). The baseline rows were scored
on exactly the same knockdowns and cells, on the laptop, with `pertflow.evaluation.evaluate`
(`np.random.default_rng(0).permutation(data.perts_in("val"))[:32]`, `max_cells=64`):

| step | pearson_delta | pearson_delta_de | mse_de | energy_distance |
|---|---|---|---|---|
| 5,000 | 0.029 | 0.104 | 0.101 | 0.795 |
| 10,000 | 0.027 | 0.090 | 0.101 | 0.795 |
| 15,000 | 0.012 | 0.070 | 0.104 | 0.808 |
| 20,000 | 0.014 | 0.077 | 0.104 | 0.809 |
| 25,000 | 0.014 | 0.068 | 0.105 | 0.824 |
| 30,000 | 0.019 | 0.074 | 0.105 | 0.825 |
| 35,000 | 0.015 | 0.062 | 0.104 | 0.850 |
| *no change* | *-0.012* | *0.007* | *0.110* | *0.846* |
| *mean shift* | *0.072* | *0.165* | *0.100* | *0.790* |
| *ridge* | *0.114* | *0.237* | *0.090* | *0.724* |

Ridge is slightly optimistic here: its alpha is chosen on these validation knockdowns. Training
loss went 0.255 (step 100) → 0.157 (2,400) → 0.146 (14,000) → 0.144 (39,700): flat after ~14k.
For reference, Tuhin's test-set baselines (366 knockdowns, 200 cells): ridge 0.193 / 0.388
`pearson_delta` (all / strongest quarter), mean shift 0.140 / 0.273.

## Diagnosis

The CFM target `x1 - x0` for a control/knockdown pair is dominated by cell-to-cell variation. A
typical knockdown moves mean expression by about 0.05 per gene (median effect norm 2.3 over 2,000
genes); single cells differ by about 0.5 per gene. The knockdown-specific part is roughly 2% of
the loss, so the network fits the noise and largely ignores the perturbation conditioning. Ridge
fits per-knockdown means directly and never faces that noise. Energy distance getting worse than
"no change" says the predicted populations are also drifting to the wrong shape. Not verified:
whether the latent (`n_latent_tokens: 1`) model behaves the same; no diagnostic run was done.

## Decision and plan (agreed with Suraj, not yet implemented)

1. **Ridge drift.** Add ridge's predicted mean change as a fixed term in the velocity:
   `v(x, t | p) = d(p) + f_theta(x, t, p)`, with `d` a per-knockdown table (n_perts x n_genes),
   stored as a persistent buffer so checkpoints and `evaluate.py` carry it. For **training**
   knockdowns `d` must be **cross-fitted** (5-fold ridge over the training knockdowns, each fold
   predicted by a model that did not see it); for val/test knockdowns, ridge fit on all training
   knockdowns. Without cross-fitting, `d` is near-perfect in training, the network learns that no
   correction is needed, and cannot correct ridge's real errors on test knockdowns.
2. **Batch shape** `perts_per_batch: 4`, `cells_per_pert: 32` (same 128 cells, less noise in each
   knockdown's batch mean).
3. **Shorter run**: `steps: 60000` (~5 h, ~$10); extend only if validation is still rising.
4. Verify on synthetic data first: the drift model should at least match ridge on means and
   improve `energy_distance`.

The story for the write-up becomes "ridge" vs "ridge + a generative model of the cells", with
`runs/d2000_plain` as the plain-flow ablation that motivates the drift.

## Next

- Implement the plan above in `baselines.py`, `model.py`, `train.py`, `configs/d2000.yaml`,
  synthetic check, then `scripts/aws/ec2.sh start` / `push` / train in tmux as `runs/d2000`.
- Tuhin: #10 waits on the new run's `eval_test/`. The plain run can already be evaluated
  (`evaluate.py runs/d2000_plain`) if the notebook wants its numbers.
