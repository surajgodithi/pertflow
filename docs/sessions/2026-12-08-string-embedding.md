# 2026-12-08 — STRING beats ESM2; the flow beats ridge on it, but only where a related knockdown was trained on

## What happened

- Confirmed the GPU instance `i-037c99370340e16d4` is **stopped** (user-initiated stop at 08:54 GMT;
  it is the only instance in the account).
- Tested whether the knockdown embedding, not the model, is what limits prediction on unseen genes.
  Built a STRING protein-network embedding and scored ridge on it against ridge on ESM2, on all 183
  val knockdowns.
- New scripts:
  - [embed_string.py](../../scripts/embed_string.py) builds the embedding from the STRING v12
    human network: combined score ≥ 400, the leading eigenvectors of the normalised adjacency. It
    writes the same `.npz` format as `embed_genes.py`, so any config can point `embeddings:` at it.
  - [compare_embeddings.py](../../scripts/compare_embeddings.py) scores ridge on several
    embeddings, paired against ESM2. It refuses the test split unless `--allow-test` is passed.
- Trained the CPU-screen winner on STRING. It beats ridge on STRING, but it overfits with longer
  training.
- Checked STRING for leakage (none worth worrying about). Diagnosed the overfitting as memorisation
  of the training knockdowns, and tried three fixes. Only a smaller network works.
- New option `model.cond_noise`: Gaussian noise on the knockdown embedding in training (it did not
  help).
- Tuhin ran the same leakage check in parallel and pushed it first (`9a26590`). His version of
  `embed_string.py` (`--version 11.0`, `--drop-channels`, `--largest-component`) is the one kept. My
  duplicate `--channels` version was dropped in the rebase.
- Tried to move a 100k-step run to AWS. There was no capacity for `g6e`, `g6` or `g5` in our zone,
  so the instance is back to `g6e.xlarge` and stopped. The run was then dropped (see below).
- Tuhin's `5b502c9` added the STRING-vs-ESM2 comparison to notebook section 6. He found that the
  STRING gain sits on val knockdowns with a CORUM complex partner in training (+0.113 against
  +0.016 without one); see [his report](2026-12-08-string-section-6.md).
- **Afternoon (overfitting):** ran the small-model variants (seed 1, tiny, 10k schedule, no dropout)
  and five new fixes, split every run by Tuhin's complex-partner rule, and checked the final model on
  STRING v11. Every test is now listed in the new ledger [docs/experiments.md](../experiments.md).
- New switches: `evaluate.py --cond-scale` (blend the knockdown conditioning toward the learned null),
  a `cond_embeddings` config key (condition on a different embedding from the drift), and
  `model.drift_cond: norm` (give the network log‖drift‖). New script
  [partner_split.py](../../scripts/partner_split.py).
- **Evening: scored the final model on test, once.** It beats ridge on STRING (see "Test" under
  Results). AWS still had no `g6e.xlarge` capacity at 14:20, so Suraj chose to score it on the laptop.
- **Figures:** new script [make_figures.py](../../scripts/make_figures.py) draws six PNGs into
  [docs/figures/](../figures/README.md) from the evaluation outputs: five test figures and one
  validation figure. Nothing is rescored. The captions are in that folder's README.

## Decisions and why

- **Test plan, fixed by Suraj before any test score was seen:** the headline is the standalone flow
  `runs/small_10k/step_7500.pt` against ridge on STRING (and ESM2). The partner split and the partner
  hybrid are secondary, computed from the same test rows and labelled as a rule found on val. Test is
  scored once.
- **Test was scored on the laptop CPU, not AWS** (Suraj's call, after about 2.5 hours without
  capacity). The model is small, so scoring takes about a minute. Every val score was also computed
  on the laptop CPU, so val and test come from the same device.

- **The ridge penalty is chosen by 5-fold CV on training knockdowns only**, for every embedding, so
  val picks nothing but the embedding itself. ESM2 lands on the same alpha (10,000) and the same
  numbers as before, so the yardstick is unchanged.
- **256 dimensions is the default.** 512 is about the same: `pearson_delta` is a little higher and
  `energy_distance` a little worse, both within noise. Choosing between them on val would only be
  tuning to val.
- **Use STRING alone, not concatenated with ESM2.** The concatenation is worse than STRING alone,
  because ESM2's 1,280 dimensions force alpha up to 10,000.
- Why STRING helps: the CORUM session found that knockdowns in the same complex respond alike, and
  that ESM2 only partly knows complex membership. STRING encodes it directly.

## Results

### Test: the final model, scored once

`runs/small_10k/step_7500.pt` on the 366 test knockdowns, ≤200 cells, on the laptop CPU, from:

```
PYTHONPATH=src python scripts/evaluate.py runs/small_10k --split test --checkpoint step_7500.pt --out runs/small_10k/eval_test_7500
PYTHONPATH=src python scripts/evaluate.py runs/baselines --baselines-only --config configs/d2000.yaml --split test --out runs/baselines/eval_test
python scripts/partner_split.py runs/small_10k --split test --steps 7500
```

The second command is ridge on ESM2. It reproduces Tuhin's test baselines from
[2026-12-07-baselines](2026-12-07-baselines.md) exactly. Its mean-shift and no-change rows match
the first run's exactly, so both runs scored the same cells.

| method | pd | pd_de | mse_de | ed | pd, strongest ¼ | ed, strongest ¼ |
|---|---|---|---|---|---|---|
| **flow** | **0.280** | **0.451** | **0.0803** | **0.548** | **0.560** | **1.144** |
| ridge on STRING (alpha 1e3) | 0.271 | 0.445 | 0.0859 | 0.593 | 0.544 | 1.308 |
| ridge on ESM2 (alpha 1e4) | 0.193 | 0.344 | 0.1061 | 0.684 | 0.388 | 1.632 |
| mean shift | 0.140 | 0.264 | 0.1183 | 0.747 | 0.273 | 1.831 |
| no change | 0.003 | −0.005 | 0.1329 | 0.818 | −0.001 | 2.139 |

**Headline, as planned before scoring:** flow − ridge on STRING, 95% bootstrap intervals over
knockdowns (`runs/small_10k/eval_test_7500/paired.csv`):

| metric | all 366 | strongest quarter (92) |
|---|---|---|
| `pearson_delta` | +0.009 [+0.005, +0.013] | +0.016 [+0.004, +0.029] |
| `pearson_delta_de` | +0.006 [−0.002, +0.015] | +0.001 [−0.016, +0.017] |
| `mse_de` | −0.0055 [−0.0075, −0.0037] | −0.019 [−0.026, −0.013] |
| `energy_distance` | −0.045 [−0.059, −0.032] | −0.164 [−0.208, −0.123] |

Against ridge on ESM2, the flow gains +0.087 [+0.072, +0.102] in pd, −0.026 in `mse_de` and −0.136
[−0.171, −0.102] in ed. Ridge on STRING alone accounts for +0.078 of the pd gain and −0.091 of the ed
gain.

- **The win rule is met on test.** The flow beats ridge on STRING on `energy_distance` and `mse_de`
  with intervals clear of zero, and does not lose on means: pd is better and `pearson_delta_de` is
  tied.
- **The gain did not shrink from val to test:** Δed −0.045 against −0.028 on val, and Δpd +0.009
  against +0.006. Every method scores higher on test than on val (ridge on STRING: pd 0.271 vs
  0.234), so the test knockdowns are easier on average. The paired differences are the comparable
  numbers.

**Secondary, a rule found on val:** the partner split, from `runs/small_10k/eval_test_7500_partner.txt`.
199 test knockdowns have a CORUM partner in training; 167 do not.

| metric | partner (199) | no partner (167) | hybrid (all 366) |
|---|---|---|---|
| `pearson_delta` | +0.016 [+0.009, +0.022] | +0.001 [−0.005, +0.007] | +0.008 [+0.005, +0.012] |
| `pearson_delta_de` | +0.016 [+0.005, +0.028] | −0.006 [−0.019, +0.008] | +0.009 [+0.003, +0.015] |
| `mse_de` | −0.0090 [−0.0125, −0.0059] | −0.0013 [−0.0025, −0.0001] | −0.0049 [−0.0069, −0.0032] |
| `energy_distance` | −0.074 [−0.099, −0.052] | −0.010 [−0.020, −0.001] | −0.040 [−0.054, −0.028] |

- **The partner finding replicates:** most of the gain sits on knockdowns with a partner in training
  (ed −0.074 against −0.010).
- **On test, the no-partner half gains a little.** On val it tied: +0.004 [−0.012, +0.022]. On test it
  gains −0.010 in ed and −0.0013 in `mse_de`, both clear of zero, with pd tied.
- **So the hybrid is no better than the standalone flow on test:** ed −0.040 against −0.045, pd
  +0.008 against +0.009. Only `pearson_delta_de` is a little higher (+0.009 against +0.006), within
  noise. Falling back to ridge on the no-partner half gives up that small gain. The standalone
  headline, fixed before scoring, was the right choice.

**Size of the predicted change.** Both models get the direction of strong responses right but shrink
their size. Regress each knockdown's predicted mean change on its observed change, over 2,000 genes:
- for the four strongest test knockdowns the slope is 0.11–0.21 for the flow and 0.10–0.16 for
  ridge;
- across the strongest quarter the median slope is 0.30 for the flow and 0.28 for ridge.

Tuhin's [write-up](2026-12-08-write-up.md) finds the same along the change direction (observed cells
move about 10 units, predictions 1–2). See [test_cells.png](../figures/test_cells.png).

### Ridge on STRING vs ESM2 (val)

Val, 183 knockdowns, ≤200 cells, from these commands (where `D=data/processed/replogle_k562`):

```
python scripts/embed_string.py data/processed/replogle_k562 --dim 256
python scripts/compare_embeddings.py runs/embeddings esm2=$D/esm2.npz string256=$D/string_400_256.npz ...
```

| ridge on | alpha | pearson_delta | pd_de | mse_de | energy_distance | pd, strongest ¼ |
|---|---|---|---|---|---|---|
| ESM2 (1280) | 1e4 | 0.169 | 0.338 | 0.0855 | 0.563 | 0.354 |
| STRING 64 | 1e2 | 0.212 | 0.374 | 0.0776 | 0.566 | 0.457 |
| STRING 128 | 1e3 | 0.219 | 0.391 | 0.0735 | 0.512 | 0.476 |
| **STRING 256** | 1e3 | **0.234** | **0.402** | **0.0701** | **0.507** | **0.507** |
| STRING 512 | 1e3 | 0.241 | 0.403 | 0.0687 | 0.514 | 0.525 |
| ESM2 + STRING 128 | 1e4 | 0.197 | 0.376 | 0.0796 | 0.527 | 0.423 |
| mean shift | — | 0.125 | 0.263 | 0.0946 | 0.609 | 0.255 |

Paired differences, STRING 256 minus ESM2, with 95% bootstrap intervals over knockdowns:

| metric | all knockdowns | strongest quarter |
|---|---|---|
| `pearson_delta` | +0.065 [+0.047, +0.082] | +0.153 [+0.110, +0.195] |
| `mse_de` | −0.015 [−0.021, −0.010] | −0.053 [−0.070, −0.038] |
| `energy_distance` | −0.056 [−0.086, −0.028] | −0.239 [−0.324, −0.160] |

Every metric improves, and none of the intervals crosses zero.

For scale:
- The matched noise ceiling is 0.47, so ridge moves from about a third of the ceiling to about half.
- The energy-distance gain is more than three times what the flow model's correction to ridge
  achieved in the CPU screen (−0.015).

### The flow on STRING

Screen winner (latent-1, conditioning dropout 0.5) with STRING feeding both the ridge drift and the
conditioning, [screen_C_p50_string.yaml](../../configs/screen_C_p50_string.yaml), 10k steps on
CPU (about 10 min). Scored with `scripts/evaluate.py <run> --split val --checkpoint step_<n>.pt`;
the reference is ridge on STRING. Values are flow − ridge, with 95% bootstrap intervals:

| step | pearson_delta | mse_de | energy_distance | ed, strongest ¼ |
|---|---|---|---|---|
| 2,500 | −0.005 [−0.008, −0.002] | −0.000 | −0.006 [−0.015, +0.003] | −0.062 |
| 5,000 | +0.001 [−0.004, +0.005] | −0.002 [−0.003, −0.000] | −0.017 [−0.030, −0.006] | −0.080 |
| **7,500** | **+0.006 [−0.001, +0.012]** | **−0.004 [−0.007, −0.001]** | **−0.024 [−0.048, −0.001]** | **−0.121** |
| 10,000 | +0.005 [−0.003, +0.014] | −0.004 [−0.008, −0.000] | −0.017 [−0.053, +0.016] | −0.151 |

- **Step 7,500 is the best model so far.** It meets the win rule against ridge on STRING: means
  tied, `mse_de` and `energy_distance` better. Its absolute `pearson_delta` is 0.240, against 0.169
  for the original ridge on ESM2. `pearson_delta_de` is slightly lower than ridge's (−0.007), but
  within noise.
- **With ESM2, the flow's advantage peaked at step 2,500 and then decayed. With STRING it grows
  through step 7,500.**
- **Training longer does not help.** [latent1_string_30k.yaml](../../configs/latent1_string_30k.yaml)
  is the same model with a 30k-step schedule (about 15 min on CPU). Overall `energy_distance` vs
  ridge was −0.017 at 5k, −0.016 at 10k, +0.011 at 20k and +0.051 at 30k, so the advantage is gone
  by 20k. The strongest quarter keeps its gain (−0.12) and `mse_de` stays better, but intervals
  widen. The 10k run's late gains came from the learning rate decaying, not from more steps; with
  about 1,600 training knockdowns, the useful budget is roughly 5–10k steps.
- **A long GPU run of this model is not worth the credits.** It trains in minutes on CPU.

### Leakage check

**Tuhin's [leakage check](2026-12-08-string-section-6.md) is the reference: not a leak.** STRING v11
(January 2019, before the screen) keeps about 80% of the `pearson_delta` gain:
+0.052 [+0.035, +0.068] against v12's +0.065.

My parallel run, without `--largest-component` and so not committed as a script, agrees:
- v11 gave +0.052 [+0.036, +0.069];
- v12 without text mining gave +0.051;
- v12 with only experiments and curated databases gave +0.047.

That run's no-text-mining `energy_distance` blew up (0.996). Tuhin traced this to the network
splitting into dozens of pieces once text mining is removed, and fixed it with `--largest-component`.

### Overfitting: diagnosis

The 30k run ([latent1_string_30k.yaml](../../configs/latent1_string_30k.yaml)) scored on 183 random
*training* knockdowns as well as on val:

| step | train ed | val ed | train pd | val pd |
|---|---|---|---|---|
| 5k | 0.587 | **0.490** | 0.262 | 0.234 |
| 10k | 0.513 | 0.491 | 0.285 | 0.233 |
| 20k | 0.452 | 0.518 | 0.338 | 0.238 |
| 30k | **0.406** | 0.557 | 0.369 | 0.238 |

- **Classic overfitting.** Train keeps improving; by 30k it is past ridge's in-sample fit (pd 0.317).
  Val `energy_distance` gets worse. The model memorises each training knockdown's cell pattern,
  keyed to its exact embedding, and those patterns do not transfer.
- **Not the ODE solver:** at 30k, 50 steps instead of 20 gives val ed 0.5573 against 0.5574.
- **Not drift leakage:** training knockdowns get out-of-fold ridge rows by construction.
- **Late recovery (double descent) is unlikely.** Val gets steadily worse with no plateau. A
  100k-step run was started to test it, then stopped at 2k steps in favour of the small-model
  variants.

### Overfitting: fixes

All are 30k steps on STRING 256, scored on val against ridge on STRING, values flow − ridge:

| run (config) | ed at 10k | ed at 20k | ed at 30k | pd at 30k | ed, strongest ¼, 30k |
|---|---|---|---|---|---|
| none ([latent1_string_30k](../../configs/latent1_string_30k.yaml)) | −0.016 | +0.011 | +0.051 [−0.008, +0.104] | 0.238 | −0.120 |
| noise sd 0.5 on the embedding ([overfit_noise05](../../configs/overfit_noise05.yaml)) | −0.014 | +0.000 | — | 0.230 (20k) | −0.099 (20k) |
| dropout 0.8 ([overfit_drop80](../../configs/overfit_drop80.yaml)) | −0.004 | +0.018 | **+0.057 [+0.005, +0.108]** | 0.230 | −0.067 |
| **width 128, depth 3** ([overfit_small](../../configs/overfit_small.yaml)) | **−0.025** | **−0.025** | −0.013 [−0.070, +0.035] | **0.243** | **−0.204 [−0.400, −0.068]** |

- **Only cutting capacity works.** The small network has about 1/8 of the parameters. Its val
  `energy_distance` stays at 0.48–0.49 from 5k to 30k. Its strongest-quarter gain keeps growing.
  `pearson_delta` reaches 0.243 (ESM2 ridge: 0.169) and ties ridge on STRING (+0.009
  [−0.004, +0.022]).
- **Hiding or blurring the knockdown does not stop memorisation.** Dropout 0.8 overfits as badly as
  the original and also loses mean accuracy. Noise of sd 0.5 delays the overfitting a little.
- The 30k-step intervals are wide: knockdowns differ a lot in how much the flow helps.

### Small-model variants and the final model

Every test so far, with its verdict, is in the ledger [docs/experiments.md](../experiments.md). Check it
before starting a run. Configs `configs/small_*.yaml`; each scored with
`evaluate.py runs/small_<name> --split val --checkpoint step_<n>.pt --out runs/small_<name>/eval_val_<n>`.
Values are flow − ridge on STRING, all 183 val knockdowns, 95% intervals:

| run | step | pd | Δ pd | Δ mse_de | Δ ed | Δ ed, no-partner half |
|---|---|---|---|---|---|---|
| `overfit_small` (width 128, depth 3, seed 0) | 20k | 0.239 | +0.005 [−0.005, +0.017] | −0.005 [−0.012, +0.001] | −0.025 [−0.079, +0.019] | +0.056 [+0.017, +0.104] |
| `small_seed1` (seed 1) | 20k | 0.241 | +0.007 [−0.005, +0.019] | −0.006 [−0.012, −0.000] | −0.024 [−0.073, +0.020] | +0.049 [+0.008, +0.103] |
| `small_tiny` (width 64, depth 2) | 30k | 0.241 | +0.007 [−0.003, +0.017] | −0.005 [−0.012, +0.000] | −0.020 [−0.076, +0.027] | +0.041 [+0.000, +0.098] |
| `small_nodrop` (no cond dropout) | 10k | 0.240 | +0.007 [−0.002, +0.015] | −0.005 [−0.010, −0.001] | −0.032 [−0.072, +0.001] | +0.027 [−0.000, +0.064] |
| `small_noise1` (embedding noise sd 1.0) | 30k | 0.240 | +0.006 [−0.003, +0.015] | −0.005 [−0.009, −0.001] | −0.030 [−0.069, +0.000] | +0.022 [+0.002, +0.047] |
| **`small_10k` (10k-step schedule)** | **7.5k** | **0.240** | **+0.006 [+0.001, +0.011]** | **−0.0035 [−0.006, −0.001]** | **−0.028 [−0.053, −0.008]** | **+0.004 [−0.012, +0.022]** |

- **Seed 1 reproduces seed 0**: ed −0.022 / −0.024 / −0.011 at 10k / 20k / 30k, against −0.025 / −0.025 /
  −0.013, and the same partner split.
- **Final model: `runs/small_10k/step_7500.pt`** ([small_10k.yaml](../../configs/small_10k.yaml): latent-1,
  width 128, depth 3, ridge drift and conditioning on STRING 256, cond dropout 0.5, 10k-step cosine
  schedule). It is the only standalone checkpoint whose intervals all clear ridge on STRING: better
  `pearson_delta`, `mse_de` and `energy_distance`, with `pearson_delta_de` tied (−0.006 [−0.018, +0.006]).
  The strongest quarter gains −0.127 [−0.215, −0.067] in ed. Against ridge on ESM2 it is +0.071 in pd.
  Picking the step on val is optimistic, so the test score will be lower.

### The complex-partner split

Tuhin's `partner_in_train` rule from section 6 (a CORUM complex partner among the training knockdowns)
splits val into 91 knockdowns with a partner and 92 without.
`python scripts/partner_split.py runs/<run> --steps <n> ...` reproduces every number here.

| run, step | Δ ed, partner | Δ ed, no partner | Δ pd, partner | Δ pd, no partner |
|---|---|---|---|---|
| `overfit_small`, 5k | −0.038 [−0.060, −0.021] | +0.001 [−0.009, +0.011] | +0.002 | −0.004 |
| `overfit_small`, 20k | −0.107 [−0.204, −0.039] | +0.056 [+0.017, +0.104] | +0.021 [+0.004, +0.038] | −0.010 |
| `overfit_small`, 30k | −0.100 [−0.201, −0.025] | +0.073 [+0.029, +0.127] | +0.027 [+0.008, +0.046] | −0.009 |
| **`small_10k`, 7.5k** | **−0.060 [−0.107, −0.026]** | **+0.004 [−0.012, +0.022]** | **+0.014 [+0.008, +0.021]** | **−0.002 [−0.010, +0.007]** |

**The flow's gain over ridge does not hold on the no-partner half.** All of it sits on knockdowns with a
partner in training. On the rest the final model ties ridge, and longer-trained models lose to it, by
more with every step. That is the overfitting: the network memorises each training knockdown's residual
and hands it to whichever val knockdown sits nearest in STRING space. With a complex partner, the
nearest one is relevant; without one, it is noise.

Other views of the same thing (details in the ledger):
- **By similarity to the nearest training knockdown** (STRING, train-standardised): the farthest quarter
  (cosine 0.67) loses +0.046 in ed at 10k and +0.127 at 30k; the other three gain 0.05–0.08. The
  flow's correction is as large for far knockdowns as for near ones, and doubles from 10k to 30k.
- **By true strength:** the weakest quarter loses +0.100 at 30k and the strongest gains −0.204.
- **The shared field is part of it.** With the conditioning switched off at inference
  (`evaluate.py --cond-scale 0`: ridge drift plus the unconditioned field), the no-partner half still
  loses (+0.019 at 10k, +0.037 at 30k). One cell-level change is applied to every knockdown, sized for
  the typical, stronger training knockdown.

**A hybrid that uses the partner rule:** the flow for knockdowns with a partner, ridge for the rest. It
beats ridge on pd, `mse_de` and ed with intervals clear of zero in every run and at every step from 10k
on, including both seeds:
- `overfit_small` at 20k: pd +0.010 [+0.002, +0.019], ed −0.053 [−0.103, −0.019];
- `small_nodrop` at 20k: pd +0.016 [+0.007, +0.026], ed −0.055 [−0.104, −0.018].

It has no tuned parameter, but the rule was found by looking at val, so only test can confirm it.

### Fixes tried today that did not work

- **Embedding noise sd 2.0:** no decay at all (ed −0.014 to −0.017 at every step), but it loses on
  means (pd −0.005 to −0.007). Sd 1.0 is the better trade; neither beats the 10k schedule.
- **Conditioning on STRING 64 while the drift keeps 256** (new `cond_embeddings` config key): loses on
  means (pd −0.006 to −0.009) and still degrades on the no-partner half.
- **Telling the network the predicted strength**, log‖ridge drift‖ (new `model.drift_cond: norm`):
  no change. Its null field still hurts the no-partner half (+0.017 at 10k).
- **Shrinking the conditioning at inference** (`--cond-scale 0.5`): ed −0.024 at 30k against −0.013, but
  the no-partner half still loses.
- **Not causes:** out-of-fold drift for training knockdowns has the same norm and shrinkage as the
  full-fit drift val knockdowns get (best gain 1.06 vs 0.88), so the correction is not mis-calibrated.

### STRING v11 check

Tuhin's suggestion: the final configuration with STRING v11 (January 2019, before the screen) for
both the drift and the conditioning, [small_10k_v11.yaml](../../configs/small_10k_v11.yaml), scored
against ridge on v11 (pd 0.221, ed 0.523):

| step | pd | Δ pd | Δ mse_de | Δ ed |
|---|---|---|---|---|
| 7,500 | 0.227 | +0.006 [+0.001, +0.011] | −0.004 [−0.007, −0.002] | −0.033 [−0.060, −0.011] |
| 10,000 | 0.229 | +0.008 [+0.001, +0.015] | −0.006 [−0.010, −0.002] | −0.036 [−0.070, −0.009] |

**The flow's win over ridge holds on the pre-screen network.** The partner split is the same: ed
−0.073 with a partner, +0.007 [−0.011, +0.026] without. The v11 file is my
`string_v11.0_400_256.npz` (built without `--largest-component`, which hardly matters with text mining
in).

## What broke

- `RidgeOnEmbedding` cannot take an empty validation set. With a single alpha there is nothing to
  select, so the script passes the training knockdowns there instead.
- **Parallel CPU runs thrash.** This Mac has 4 performance cores. With four runs at 2 threads each,
  every run dropped from about 3,200 to about 220 cells/s; two at 3 threads also collapsed. Run one
  at a time, at `OMP_NUM_THREADS=3`.
- **Closing the lid sleeps the Mac** and stalls training (it ran at 100 cells/s while closed). On
  battery with the lid open it runs at full speed.
- **zsh does not word-split `$var`.** A loop passing `"--version v11.0"` as one variable sent a single
  argument. Use `${=var}` or separate arguments.
- **STRING v11 files:** `version-11-0.string-db.org` returns 403; `stringdb-static.org` serves them.
- **Duplicate work:** Tuhin and I both built the leakage check at the same time. We should pull
  before starting a new thread of work, and say on the issue who is taking it.
- **Editing `src/` while a queue runs changes the queued runs.** Each new `train.py` or `evaluate.py`
  imports the code as it is when it starts. One half-applied edit left `forward` using an attribute
  that did not exist yet; it was fixed within seconds and no run picked it up. Apply each change in
  one edit, and keep old configs working.
- **AWS had no `g6e.xlarge` capacity** in us-east-1c all afternoon (11:50 to 14:20). Changing the
  instance type is an account change; the permission check blocked it without Suraj's explicit OK.
  Test was scored on the laptop instead.
- **Battery at 20% halved the speed** (about 5,000 cells/s, and scoring went from 20 s to 4 min per
  checkpoint). Plug in for long queues.
- **AWS `InsufficientInstanceCapacity`** for `g6e.xlarge`, `g6.xlarge` and `g5.xlarge` in our
  us-east-1 zone (11:50). Changing the instance type while it is stopped works
  (`aws ec2 modify-instance-attribute`); it was set back to `g6e.xlarge`.

## State

- **Uncommitted, local only (gitignored):**
  - STRING raw files in `data/raw/string/`, about 100 MB.
  - Embeddings `data/processed/replogle_k562/string_400_{64,128,256,512}.npz`.
  - Outputs in `runs/embeddings/` and `runs/embeddings512/`.
  - Flow runs `runs/screen_C_p50_string/` and `runs/latent1_string_30k/`, plus
    `runs/overfit_{small,noise05,drop80}/` and `runs/small_*/`, each with `eval_val_<n>/` for every
    scored checkpoint. `runs/latent1_string_30k/` also has `eval_train_<n>/`;
    `runs/overfit_small/` and `runs/small_strength/` also have `eval_val_<n>_cs0/` (and `_cs05/`) from
    `--cond-scale`.
  - **The final checkpoint is `runs/small_10k/step_7500.pt`.** It is gitignored like every run;
    `configs/small_10k.yaml` retrains it in about 3 min on the laptop.
  - CORUM in `data/raw/corum/corum_human.txt`, downloaded as the notebook does.
  - My leakage-check embeddings (built with the dropped `--channels` script) and
    `runs/embeddings_leak/`. They are superseded by Tuhin's `_lcc` files.
  - Tuhin can regenerate all of these with the two commands above, plus the download URLs in the
    `embed_string.py` docstring.
- **Unmapped genes:** 10 of the 1,832 knockdowns are old gene symbols that STRING lacks (GARS,
  MARS, QARS, H3F3A and some histone genes). They get a zero row.
- **Committed:** `cond_scale` and `drift_cond` in [model.py](../../src/pertflow/model.py),
  `--cond-scale` in `evaluate.py`, `cond_embeddings` in `train.py` and `evaluate.py`,
  [partner_split.py](../../scripts/partner_split.py), the `small_*` configs and
  [docs/experiments.md](../experiments.md). Old configs and checkpoints load unchanged.
- **Not scored:** `small_strength` at 30k (stopped on low battery; 10k and 20k showed no gain).
- **Test split: scored once, on 2026-12-08 at about 14:20, on the laptop CPU. Do not rescore it.**
  The outputs are gitignored. They are in S3 under `s3://pertflow-645111675470/runs/`:
  - `runs/small_10k/eval_test_7500/` (`per_pert.csv`, `summary.csv`, `paired.csv`, `deltas.npz`,
    `cells.npz`), with `runs/small_10k/eval_test_7500.log`, `runs/small_10k/eval_test_7500_partner.txt`
    and `runs/small_10k/config.yaml`; uploaded on 2026-12-08;
  - `runs/baselines/eval_test/`: ridge on ESM2, mean shift and no change. Tuhin's upload of 2026-12-07
    is identical, row for row, to the local re-run.
  - Earlier attempts: one on the laptop was stopped before it wrote anything (Suraj needed to restart
    the Mac). On AWS, `g6e.xlarge` had no capacity in us-east-1c from 11:50 to 14:20, with more than
    40 retries. The retry job (`aws_test.sh` in the cpu-screen session's notes folder) was stopped
    when Suraj chose the laptop; it is no longer needed.
- **Figures:** six PNGs in [docs/figures/](../figures/README.md), committed, with
  `scripts/make_figures.py`. They are not in the notebook or the repository README yet.
- **GPU instance:** stopped, type `g6e.xlarge`. No GPU time used today.

## Next

- **Test is done:** scored once, with the numbers in Results, in the ledger and on #5 and #10.
  - The outputs are in S3 (see State):
    `aws s3 sync s3://pertflow-645111675470/runs/small_10k runs/small_10k --profile her2`.
  - The notebook reads `RUN_DIR / "eval_test"`, so either point it at `eval_test_7500` or copy the
    folder to `runs/small_10k/eval_test/`.
- **Write-up (#10):** the headline is the standalone flow against ridge on STRING and on ESM2, overall
  and on the strongest quarter. The partner split goes beside it, labelled as a rule found on val. On
  test the hybrid does not beat the standalone flow.
- **Figures (Tuhin):** add a results section to the repository [README](../../README.md) with
  `test_scores.png`, `test_vs_ridge.png` and `test_cells.png`. The README still describes design D on
  ESM2; it should describe the final model instead. Drop into the notebook any figure that its own plots
  do not already cover.
- **Open for Suraj:**
  - Should the write-up switch the main conditioning to STRING, keeping ESM2 as the comparison? Every
    result today says yes, and the v11 check removes the leakage worry.
  - Whether to try the genome-wide K562 screen (Replogle 2022, ~9,800 knockdowns, same scPerturb
    record). More training knockdowns means more held-out genes with a relative in training, which
    is the limit found today. It needs its own controls per screen and the split kept by gene. It is
    hours of download and preprocessing (~2M cells), with eight days to the deadline.
- **Notebook (Tuhin):** section 6 can show the flow beside ridge on the partner split; per-knockdown
  scores are in `runs/small_10k/eval_test_7500/per_pert.csv` (val: `eval_val_7500/`). The leakage table and the v11 flow check
  belong beside it.
- **Overfitting ideas not yet tried** (check [docs/experiments.md](../experiments.md) first):
  - embedding noise sd 1.0 with the 10k schedule;
  - an ensemble of seeds;
  - conditioning only on knockdowns' CORUM or STRING neighbourhood (a kNN residual) instead of the raw
    embedding.
- **Other gene descriptions** for `compare_embeddings.py`: RPE1 responses, DepMap co-essentiality,
  GO/Reactome, GenePT.
- **Optional:** Apple GPU (`mps`) support in `train.py`.
