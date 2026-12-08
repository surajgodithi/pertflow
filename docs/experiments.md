# Experiment ledger

Every model, embedding and training variant tried so far, one line each, so nobody runs the same test
twice. **Check here before starting a run; add a line when it is scored.** Details live in the linked
session report.

All scores are on **validation** knockdowns (183, ≤200 cells, `evaluate.py --split val`) unless
marked. Δ = method − ridge, paired over knockdowns, 95% bootstrap interval; ed = `energy_distance`
(lower is better), pd = `pearson_delta` (higher is better). Since 2026-12-08 the reference is **ridge on
STRING 256** (pd 0.234, ed 0.507); before that, ridge on ESM2 (pd 0.169, ed 0.563). The test split has
never been scored by a model.

## Embeddings (ridge only)

| what | result | verdict | report |
|---|---|---|---|
| ESM2 (1280) | pd 0.169, ed 0.563 | original yardstick | [cpu-screen](sessions/2026-12-07-cpu-screen.md) |
| STRING v12 ≥400, 64 / 128 / **256** / 512 dims | pd 0.212 / 0.219 / **0.234** / 0.241 | 256 is the default; 512 within noise | [string-embedding](sessions/2026-12-08-string-embedding.md) |
| ESM2 + STRING 128 concatenated | pd 0.197 | worse than STRING alone | same |
| STRING v11 (2019, before the screen) | Δpd vs ESM2 +0.052 (v12: +0.065) | not leakage | [string-section-6](sessions/2026-12-08-string-section-6.md) |
| STRING v12 / v11 without text mining | +0.046 / +0.039 | not leakage; needs `--largest-component` | same |
| STRING experimental + database only | +0.047 | — | [string-embedding](sessions/2026-12-08-string-embedding.md) |

Not tried yet: the genome-wide K562 screen as training data; RPE1 responses, DepMap co-essentiality, GO/Reactome, GenePT.

## Flow architecture and conditioning

| what | result | verdict | report |
|---|---|---|---|
| design D (gene tokens), plain flow, GPU, 40k steps | pd 0.03 (32×64 cells), below mean shift | knockdown signal is ~2% of the CFM loss | [plain-flow-run](sessions/2026-12-07-plain-flow-run.md) |
| design D + ridge drift, GPU, 22k steps | below ridge from 5k on | gene tokens overfit the cells | [ridge-drift](sessions/2026-12-07-ridge-drift.md) |
| design D + drift + cond dropout 0.5, GPU, 3.8k steps | ed +0.15 to +0.37 vs ridge | stopped; gene tokenizer fails at this data size | [cpu-screen](sessions/2026-12-07-cpu-screen.md) |
| latent-1 + drift, ESM2 (CPU screen control), 10k | ed −0.013 at 2.5k, +0.024 at 10k | wins early, decays | same |
| screen A: no knockdown conditioning (`pert_encoding: none`) | ed −0.009 at 5k, decays least | the shared field also decays | same |
| screen B: conditioned on ridge's own prediction (`drift`, `drift_ln`) | ed −0.017 at 2.5k, +0.015 at 10k | decays like the control | same |
| screen C: cond dropout 0.5 | ed −0.015 at 2.5k, the only win (ESM2) | merged | same |
| cond dropout 0.5 + lr 1e-4 | ed −0.017 at 5k | holds slightly longer | same |
| cond dropout 0.5 + weight decay 0.1 | identical to C to 3 decimals | weight decay does nothing | same |
| latent-1 + drift + dropout 0.5 on STRING 256, 10k | ed −0.024 at 7.5k, pd +0.006 | beats ridge on STRING | [string-embedding](sessions/2026-12-08-string-embedding.md) |
| same, 30k steps | ed −0.016 at 10k → +0.051 at 30k | overfits: train ed 0.587→0.406, val 0.490→0.557 | same |
| same, 30k, 50 ODE steps instead of 20 | val ed 0.5573 vs 0.5574 | not the solver | same |

## Overfitting fixes (STRING 256, latent-1, drift, 30k steps unless noted)

| what | ed vs ridge at 10k / 20k / 30k | verdict | report |
|---|---|---|---|
| none (`latent1_string_30k`) | −0.016 / +0.011 / +0.051 | overfits | [string-embedding](sessions/2026-12-08-string-embedding.md) |
| embedding noise sd 0.5 (`overfit_noise05`) | −0.014 / +0.000 / — | delays it a little | same |
| cond dropout 0.8 (`overfit_drop80`) | −0.004 / +0.018 / +0.057 | no help, loses on means | same |
| **width 128, depth 3 (`overfit_small`)** | −0.025 / −0.025 / −0.013 | only fix that works; pd 0.243 | same |
| 100k-step run (double descent) | stopped at 2k | not tested | same |
| width 128, depth 3, **seed 1** (`small_seed1`) | −0.022 / −0.024 / −0.011 | reproduces seed 0, partner split too | [overfitting](sessions/2026-12-08-string-embedding.md) |
| width 64, depth 2 (`small_tiny`) | −0.026 / −0.025 / −0.020 | slower decay; no-partner ed still +0.041 at 30k | same |
| width 128, depth 3, **10k-step schedule** (`small_10k`), ed at 5k / 7.5k / 10k | −0.019 / **−0.028** / −0.024 | 7.5k: every interval clear of ridge's; no-partner ed tied (+0.004) | same |
| width 128, depth 3, embedding noise sd 1.0 (`small_noise1`) | −0.016 / −0.029 / −0.030 | slows memorisation: no-partner ed +0.005 / +0.009 / +0.022; means learned more slowly (pd −0.003 at 10k) | same |
| width 128, depth 3, embedding noise sd 2.0 (`small_noise2`) | −0.014 / −0.016 / −0.017 | no decay at all, but loses on means (pd −0.005 / −0.007 / −0.003) | same |
| width 128, depth 3, conditioned on STRING 64, drift on 256 (`small_cond64`, new `cond_embeddings` key) | −0.012 / −0.001 / +0.002 | worse: loses on means (pd −0.006 to −0.009), still degrades on no-partner | same |
| width 128, depth 3, network also sees predicted strength log‖drift‖ (`small_strength`, new `drift_cond: norm`) | −0.018 / −0.019 / not scored | no help: its null field still hurts no-partner (+0.017 at 10k vs +0.019 without) | same |
| **final config on STRING v11** (`small_10k_v11`), ed at 5k / 7.5k / 10k vs ridge on v11 | −0.021 / −0.033 / −0.036 | win holds on the 2019 network; pd +0.006 at 7.5k, intervals clear | same |
| width 128, depth 3, no cond dropout (`small_nodrop`) | −0.032 / −0.018 / +0.005 | best pd (+0.017 at 30k) but memorises fastest: no-partner ed +0.027 / +0.074 / +0.103 | same |

**Final model: `runs/small_10k/step_7500.pt`** (pd 0.240, ed 0.479; vs ridge on STRING pd +0.006, ed −0.028,
both intervals clear).

**Test plan (fixed before scoring):** headline = this model vs ridge on STRING and ESM2; secondary =
partner split and partner hybrid from the same rows. Not scored yet (AWS had no capacity on 2026-12-08).

## Diagnostics (no training)

| what | result | verdict |
|---|---|---|
| `overfit_small` split by CORUM partner in training (91 / 92 val knockdowns) | ed vs ridge, partner: −0.038 / −0.107 / −0.100 at 5k / 20k / 30k; no partner: +0.001 / +0.056 / +0.073 | the whole gain is on partner knockdowns; the loss grows on the rest |
| same, by similarity to the nearest training knockdown (STRING, quarters) | farthest quarter (cos 0.67): ed +0.046 at 10k, +0.127 at 30k; other quarters −0.05 to −0.08 | the flow adds a full-size correction where it has no relevant neighbour |
| out-of-fold drift (train) vs full-fit drift (val) | similar norm and shrinkage (best gain 1.06 vs 0.88) | not a cause |
| raw ridge mean vs ridge applied to 200 control cells | pd 0.328 vs 0.234 | every predictor pays the control-sample noise; not a bug |
| `overfit_small` by true effect quarter, 30k | ed vs ridge: weakest +0.100, strongest −0.204 | the flow helps strong knockdowns and hurts weak ones |

## Inference-time variants (no retraining; `evaluate.py --cond-scale`)

| what (`overfit_small`) | ed vs ridge at 10k / 20k / 30k | verdict |
|---|---|---|
| null conditioning only (`--cond-scale 0`): drift + shared field | +0.003 / +0.013 / +0.020; no-partner +0.019 / +0.028 / +0.037 | the shared field also hurts weak knockdowns (weakest three quarters +0.03 to +0.06); pd −0.005 to −0.007 |
| conditioning halved (`--cond-scale 0.5`) | −0.017 / −0.028 / −0.024 | slightly better than 1.0 at 30k, still loses on the no-partner half |
| gate: flow if CORUM partner in training, else null flow | −0.025 / −0.039 / −0.032 | — |
| gate: flow if nearest training knockdown has STRING cos ≥ 0.8 (0.9), else null | −0.033 / −0.047 / −0.039 | thresholds seen on val |
| **gate: flow if CORUM partner in training, else ridge** | −0.035 / **−0.053** / −0.050 | every interval clear at all three steps; no tuned parameter, but the rule was found on val |
