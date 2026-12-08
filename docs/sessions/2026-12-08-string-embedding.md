# 2026-12-08 — STRING beats ESM2; the flow beats ridge on it once it is small enough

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
- New options:
  - `embed_string.py --version v11.0` and `--channels ...`, for the leakage check;
  - `model.cond_noise`, Gaussian noise on the knockdown embedding in training (did not help).
- Tried to move a 100k-step run to AWS. There was no capacity for `g6e`, `g6` or `g5` in our zone,
  so the instance is back to `g6e.xlarge` and stopped. The run was then dropped (see below).
- Tuhin's `5b502c9` added the STRING-vs-ESM2 comparison to notebook section 6. He found that the
  STRING gain sits on val knockdowns with a CORUM complex partner in training (+0.113 against
  +0.016 without one); see [his report](2026-12-08-string-section-6.md).

## Decisions and why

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

Text mining in STRING v12 (2023) postdates Replogle 2022, so the test is whether the gain survives
without it. Ridge, val, 256 dims, from `embed_string.py --version v11.0` or `--channels ...` and
`compare_embeddings.py runs/embeddings_leak ...`:

| embedding | knockdowns found | pearson_delta | vs ESM2 |
|---|---|---|---|
| v12, published combined score | 1,822 | 0.234 | +0.065 [+0.047, +0.082] |
| v12, all 7 channels recombined by us | 1,822 | 0.234 | +0.064 (check: the recombination reproduces STRING's network, 931,676 vs 929,472 edges) |
| **v11 (January 2019, predates the screen)** | 1,827 | **0.221** | **+0.052 [+0.036, +0.069]** |
| v12 without text mining | 1,790 | 0.220 | +0.051 [+0.034, +0.069] |
| v12, experiments + curated databases only | 1,760 | 0.216 | +0.047 [+0.029, +0.065] |

- **At most about 0.013 of the 0.065 gain can be leakage.** About 80% survives in a network built
  three years before the screen.
- The no-text-mining variant's `energy_distance` blows up (0.996). Its CV picked alpha 100, so a
  few knockdowns get extreme predictions. `pearson_delta` is scale-free and unaffected.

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

### In progress

Small-model variants, run one at a time on CPU (about 7 min each) with configs `configs/small_*.yaml`:
- `seed1`: the same small model, seed 1, to check the result is not luck;
- `tiny`: width 64, depth 2;
- `10k`: a 10k-step schedule;
- `nodrop`: no conditioning dropout.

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
    scored checkpoint. `runs/latent1_string_30k/` also has `eval_train_<n>/`.
  - Leakage-check embeddings `string_v11.0_400_256.npz` and `string_<channels>_400_256.npz`, with
    `runs/embeddings_leak/`.
  - Tuhin can regenerate all of these with the two commands above, plus the download URLs in the
    `embed_string.py` docstring.
- **Unmapped genes:** 10 of the 1,832 knockdowns are old gene symbols that STRING lacks (GARS,
  MARS, QARS, H3F3A and some histone genes). They get a zero row.
- **Test split:** not touched.
- **GPU instance:** stopped, type `g6e.xlarge`. No GPU time used today.

## Next

- **Finish the small-model variants** and pick the final model by val. The current best is
  `runs/overfit_small/step_20000.pt` or `step_30000.pt` (width 128, depth 3).
- **Split the val results by "complex partner in training"**, as in Tuhin's analysis. A memorising
  model can look fine on knockdowns with a partner and fail on those without.
- **Baselines:** the headline baseline is ridge on STRING (0.234). ESM2 ridge stays as the original
  yardstick.
- **Other gene descriptions** to try with `compare_embeddings.py`, in order:
  - RPE1 knockdown responses (Replogle 2022, same lab);
  - DepMap co-essentiality;
  - GO or Reactome;
  - GenePT.
- **Notebook:**
  - Section 6 (Tuhin) can add the final flow model to the STRING comparison.
  - The leakage table belongs beside it.
  - The test split is scored once, at the end (#10).
- **Optional:** add Apple GPU (`mps`) support to `train.py`; today everything ran on the CPU cores.
- **Open for Suraj:** should the write-up switch the main conditioning to STRING, keeping ESM2 as
  the comparison?
