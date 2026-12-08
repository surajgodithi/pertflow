# 2026-12-08 — STRING embedding beats ESM2; the flow beats ridge on it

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

## What broke

- `RidgeOnEmbedding` cannot take an empty validation set. With a single alpha there is nothing to
  select, so the script passes the training knockdowns there instead.

## State

- **Uncommitted, local only (gitignored):**
  - STRING raw files in `data/raw/string/`, about 100 MB.
  - Embeddings `data/processed/replogle_k562/string_400_{64,128,256,512}.npz`.
  - Outputs in `runs/embeddings/` and `runs/embeddings512/`.
  - Flow runs `runs/screen_C_p50_string/` (best: `step_7500.pt`) and `runs/latent1_string_30k/`,
    with `eval_val_<n>/` for each scored checkpoint.
  - Tuhin can regenerate all of these with the two commands above, plus the download URLs in the
    `embed_string.py` docstring.
- **Unmapped genes:** 10 of the 1,832 knockdowns are old gene symbols that STRING lacks (GARS,
  MARS, QARS, H3F3A and some histone genes). They get a zero row.
- **Test split:** not touched.

## Next

- **The headline baseline is now ridge on STRING** (0.234), not ridge on ESM2. The flow is scored
  against it.
- **Leakage check, before the write-up relies on STRING:**
  - STRING v12 (2023) text-mines papers published after Replogle 2022.
  - Rerun `compare_embeddings.py` with an embedding built from STRING v11 (2019), or from v12
    without the text-mining channel. If the gain holds, say so in the notebook.
- **Optional capacity test:** latent-64 with STRING at 10k steps. Overfitting is already the limit
  at latent-1, so expect little.
- **Other gene descriptions** to try with `compare_embeddings.py`, in order:
  - RPE1 knockdown responses (Replogle 2022, same lab);
  - DepMap co-essentiality;
  - GO or Reactome;
  - GenePT.
- **Notebook:**
  - The model is `runs/screen_C_p50_string/step_7500.pt`.
  - The ESM2-vs-STRING comparison goes in the interpretation section, linked to the CORUM finding.
  - The test split is scored once, at the end.
- **Open for Suraj:** the project's framing is "ESM2 makes held-out knockdowns possible". Should the
  write-up switch the main conditioning to STRING, keeping ESM2 as the comparison?
