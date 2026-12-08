# 2026-12-07 (night) — Ridge drift: built, checked, run, and stopped below ridge

## What happened

- Implemented the plan from [2026-12-07-plain-flow-run.md](2026-12-07-plain-flow-run.md):
  the velocity is now `v(x, t | p) = d(p) + f_theta(x, t, p)`, with `d` a fixed per-knockdown table
  of ridge-predicted mean changes (commit `6a562df`).
  - `baselines.cross_fitted_ridge`: 5 folds over the training knockdowns, each fold's rows predicted
    by a ridge fit on the other four; val/test rows from a fit on all training knockdowns. Alpha is
    chosen on the out-of-fold predictions, so no validation knockdown is touched.
  - `VelocityField(drift="ridge")` stores the table as the persistent buffer `drift`, so
    checkpoints and `evaluate.py` carry it (evaluate builds a zero placeholder that
    `load_state_dict` fills). The head is zero-initialised, so at step 0 the model *is* ridge.
  - `model.drift: ridge | none`, default `none`: old configs and `runs/d2000_plain` load unchanged.
  - `configs/d2000.yaml`: drift on, `perts_per_batch: 4`, `cells_per_pert: 32`, `steps: 60000`.
    `configs/smoke.yaml` also uses the drift, so the smoke test covers it.
- Ran it as `runs/d2000` on the L40S (#4), 20:56–22:52 PT; **stopped by hand at step 22,000 of
  60,000** (about 2 h, roughly $3.70) because validation sat below ridge and mean shift from step
  5,000 on.

## Decisions and why

- **Alpha by inner cross-validation, not on validation knockdowns.** On real data it lands on the
  same value (10,000) that `RidgeOnEmbedding` picks on validation, so the drift for val/test equals
  the ridge baseline exactly and the run starts at ridge's 0.114.
- **Drift table recomputed at start (and on `--resume`)**, about a minute on real data; the
  checkpoint's copy then overwrites it, so a resume is exact.

## Results

Leak check (scratch script, not committed): with pure-noise targets and more features than
knockdowns, out-of-fold rows correlate 0.006 with their targets vs 1.000 for an in-sample fit.

Synthetic, 3,000 steps (`runs/smoke_long/config.yaml` with `model.drift` set), `evaluate.py
--ode-steps 10` on test knockdowns with `best.pt`; `pearson_delta` / `mse_de` / `energy_distance`:

| data | plain flow | drift flow | ridge |
|---|---|---|---|
| `data/synthetic` (60 knockdowns, 42 train) | 0.719 / 1.61 / 9.76 | 0.788 / 1.33 / 9.29 | 0.789 / 1.63 / 9.17 |
| `data/synthetic300` (300 knockdowns, 210 train) | 0.856 / 0.72 / 6.66 | **0.905 / 0.69 / 5.52** | 0.891 / 0.85 / 6.78 |

`data/synthetic300` = `make_synthetic.py data/synthetic300 --genes 400 --perts 300`, then
`preprocess.py ... --n-genes 300 --n-pcs 20`. On the small set the drift model matches ridge on
means but not on energy distance, and validation peaks at step 1,000 then falls: 42 training
knockdowns are too few, and the network memorises their corrections. With 210 it beats ridge on
every metric, both on test and on val.

Real data, laptop CPU (20 steps, `--resume` to 30, `evaluate.py --split val --max-perts 3`):
runs end to end; flow 0.0833 vs ridge 0.0828 `pearson_delta`, i.e. the drift buffer was restored.

New run (`runs/d2000`): 422 cells/s compiled, 22.8 GB GPU memory, loss 0.253 (step 100) →
0.150 (5,200) → 0.146 (22,000), the same floor as the plain flow. Validation on train.py's 32 knockdowns, against the plain-flow report's table:

| step | pearson_delta | pearson_delta_de | mse_de | energy_distance |
|---|---|---|---|---|
| 0 (= ridge, by construction) | 0.114 | 0.237 | 0.090 | 0.724 |
| 5,000 | 0.057 | 0.158 | 0.096 | 0.774 |
| 10,000 | 0.050 | 0.167 | 0.096 | 0.766 |
| 15,000 | 0.045 | 0.149 | 0.097 | 0.779 |
| 20,000 | 0.048 | 0.150 | 0.096 | 0.776 |
| *mean shift* | *0.072* | *0.165* | *0.100* | *0.790* |
| *plain flow, best (5,000)* | *0.029* | *0.104* | *0.101* | *0.795* |

**The learned correction makes ridge's means worse on unseen knockdowns**: the same pattern as the
60-knockdown synthetic set, not the 300-knockdown one. Better than the plain flow on every metric,
but below its own starting point. Likely cause (not verified): the per-knockdown correction is fit
to training means estimated from ~150 noisy cells each, and unlike ridge (alpha 10,000) nothing
regularises it, so it memorises noise that does not transfer through ESM2.

## What broke

- `self.drift = None` followed by `register_buffer("drift", ...)` raises "attribute already
  exists"; use `register_buffer("drift", None)` for the no-drift case.
- Instance start hit InsufficientInstanceCapacity 15 times (20:17–20:53 PT) before succeeding.
- A background watcher meant to report at step 10,000 never fired, so the run went ~45 min past
  the agreed recheck. Check validation by hand (command below) rather than trusting a loop.

## State

- Committed and pushed: code, configs, README row for `model.drift`, this report.
- `runs/d2000` stopped at step 22,000. `best.pt` is from step 5,000 (0.057). Copies: laptop
  `runs/d2000/` (no `last.pt`, plus `train_stdout.log`), `s3://pertflow-645111675470/runs/d2000/`
  (same), and the instance's disk (with `last.pt`, so `--resume` works). Not evaluated on test.
- Instance `i-037c99370340e16d4` stopped.
- Local only (gitignored): `data/synthetic300`, `runs/synth_*`, `runs/synth300_*`, `runs/real_check`.

## Next

- **Decide the next design with Suraj.** Neither flow run beats mean shift on validation means; on
  real data the network's knockdown-specific output does not transfer through ESM2. Options:
  - drop the knockdown conditioning from `f` (ridge supplies the means, `f` models only the
    shared spread of cells): means equal ridge by construction, so the question becomes
    whether energy distance beats ridge's 0.724;
  - condition `f` on `d(p)` instead of ESM2, so the correction inherits ridge's smoothness;
  - regularise the correction (dropout on the knockdown conditioning, lower lr).
  The cheapest test of each is a short run: validation at 5,000 steps has been decisive both times.
- For the write-up (#10), the current honest result is: ridge > mean shift > ridge+flow > plain
  flow on means, with both flow runs as ablations.
