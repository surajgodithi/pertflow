# 2026-12-07 — Baseline results on real data (#7)

## What happened

- Added `--baselines-only` and `--config` to [scripts/evaluate.py](../../scripts/evaluate.py):
  scores ridge, mean shift and no change without loading a model, and writes the same
  `eval_<split>/` files (`per_pert.csv`, `summary.csv`, `deltas.npz`, `cells.npz`). Without
  the flag nothing changes.
- Regenerated `data/processed/replogle_k562` on Tuhin's laptop (Zenodo download + preprocessing).
  **Byte-identical to the S3 copy** (all files compared; `X.npy` by multipart ETag), so the
  pipeline is reproducible across machines. `esm2.npz` taken from S3, the same file the model uses.
- Ran the baselines on the 366 test knockdowns.

## Results

```bash
python scripts/evaluate.py runs/baselines --baselines-only --config configs/d2000.yaml
```

Default settings (200 cells per knockdown, top 20 DE genes). Ridge alpha chosen on validation
knockdowns: 10,000. All 366 test knockdowns have an ESM2 embedding. Runs in about 7 s on CPU.

| subset | method | pearson_delta | pearson_delta_de | mse_de | direction_de | energy_distance |
|---|---|---|---|---|---|---|
| all | ridge | **0.193** | **0.344** | **0.106** | **0.679** | **0.684** |
| all | mean_shift | 0.140 | 0.264 | 0.118 | 0.645 | 0.747 |
| all | no_change | 0.003 | -0.005 | 0.133 | 0.499 | 0.818 |
| strongest quarter | ridge | **0.388** | **0.613** | **0.266** | **0.827** | **1.632** |
| strongest quarter | mean_shift | 0.273 | 0.497 | 0.302 | 0.761 | 1.831 |
| strongest quarter | no_change | -0.001 | -0.016 | 0.342 | 0.497 | 2.139 |

- Ridge beats mean shift on every metric, and on `pearson_delta_de` for 68.6% of test
  knockdowns. So ESM2 carries real information about the response: this is the bar for `flow`.
- Absolute correlations over all genes are low because most knockdowns barely change the
  transcriptome, so their observed mean change is mostly sampling noise. The strongest quarter
  is the more telling comparison.
- `evaluate()` seeds control and observed cells per knockdown, so these baseline rows match the
  ones a later full `evaluate.py` run on `runs/d2000` will produce.

## Decisions and why

- Baselines write to their own run directory, `runs/baselines`, with the config passed by
  `--config`, so they do not depend on a training run existing.

## State

- `runs/baselines/eval_test/` exists on Tuhin's laptop only (`runs/` is gitignored); not yet in S3.
- Verified: baselines-only and the normal model path both run on synthetic data (synthetic ridge
  reproduces the 0.79 / 0.87 from the last session).

## Next

- Possible addition: a noise ceiling (correlation between two halves of each knockdown's cells),
  to show how much of the gap to 1.0 is reachable at all.
- Tuhin: #8 (notebook sections 1–3).
