# Figures

Drawn by `python scripts/make_figures.py` from evaluation outputs that already exist; nothing is
rescored. The test figures need `runs/small_10k/eval_test_7500/` and `runs/baselines/eval_test/`,
both in S3:

```bash
aws s3 sync s3://pertflow-645111675470/runs/small_10k runs/small_10k --profile her2
aws s3 sync s3://pertflow-645111675470/runs/baselines runs/baselines --profile her2
```

They also read `data/processed/replogle_k562/meta.json` and the CORUM file at
`data/raw/corum/corum_human.txt`. The validation figure needs the three validation runs named in the
script, which are on Suraj's laptop only; without them it is skipped.

## Test split: the final model, scored once (366 knockdowns)

![Absolute test scores](test_scores.png)

**Absolute scores.** The flow (`runs/small_10k/step_7500.pt`) is best on both metrics, overall and on
the strongest quarter. Most of its lead over ridge on ESM2 comes from the STRING embedding, which ridge
on STRING shares.

![Flow minus ridge on STRING](test_vs_ridge.png)

**The headline comparison, planned before scoring.** Flow minus ridge on STRING, per knockdown, with
95% bootstrap intervals. The flow is better on `pearson_delta`, `mse_de` and `energy_distance`, and
tied on `pearson_delta_de`. The orange rows are secondary, a rule found on validation: the gain sits
mostly on knockdowns with a CORUM complex partner in training. The hybrid (flow where there is a
partner, ridge elsewhere) is no better than the flow alone.

![Scores by knockdown strength](test_by_strength.png)

**By knockdown strength.** Accuracy rises steeply with the size of the response. In the weakest half,
every method is further from the observed cells than predicting no change at all. Those knockdowns
barely move the cells, so any predicted shift is mostly noise.

![Predicted against observed mean change](test_mean_change.png)

**Mean expression change, four knockdowns.** The four were chosen by rank of effect (strongest,
75th percentile, median, 25th percentile), not picked by eye. For strong knockdowns the direction is
right (r 0.63 to 0.76), but the predicted changes are shrunk toward zero: for AQR, the regression
slope of predicted on observed is 0.18. At the median strength and below there is nothing to predict
(r about 0).

![Predicted cells](test_cells.png)

**Cells, the four strongest test knockdowns.** Both methods start from the same control cells. The
flow moves them further toward the observed cells than ridge does (lower energy distance in all four
panels), but neither gets there: the strongest responses are under-predicted. This is the main
limitation to report.

## Validation: how the final model was chosen

![Training length](val_training_length.png)

**Training length.** Left: the large network keeps improving on training knockdowns while validation
gets worse after 10k steps; it memorises the training knockdowns. Right: the small network stays
ahead of ridge, and its 10k-step schedule at step 7,500 became the final model. Test played no part
in this choice.
