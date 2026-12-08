# 2026-12-08 — STRING vs ESM2 in notebook section 6, and the leakage check

## What happened

- Added the STRING-vs-ESM2 comparison to section 6 of [project.ipynb](../../notebooks/project.ipynb),
  after the CORUM partner table: an intro cell, one code cell, and a findings cell. Question 2 in the
  section intro and three bullets in section 7 now mention STRING.
- The code cell does two things:
  - repeats the CORUM tests on STRING beside ESM2, on the 1,818 knockdowns both embeddings cover;
  - loads the ridge comparison from `runs/embeddings/` (written by `compare_embeddings.py`) and plots
    per-knockdown `pearson_delta` (ESM2 vs STRING, coloured by complex partner in training) and the
    paired differences with 95% intervals.
- Regenerated Suraj's STRING files locally, from the URLs in the `embed_string.py` docstring.

## Decisions and why

- **Validation knockdowns, not test.** Choosing the embedding is a modelling decision, so test stays
  untouched until the final model is fixed. The notebook says so.
- **The notebook reads script outputs; it does not fit ridge.** This follows the scripts-do-the-work
  convention, and only the CORUM similarity checks are computed in the notebook, as in the cell above it.
- **Only ESM2 vs STRING 256** in the notebook. Suraj's other dimensions and the concatenation stay in
  his session report.

## Results

```
python scripts/embed_string.py data/processed/replogle_k562 --dim 256
python scripts/compare_embeddings.py runs/embeddings --split val \
    esm2=data/processed/replogle_k562/esm2.npz string256=data/processed/replogle_k562/string_400_256.npz
```

Ridge numbers match [Suraj's report](2026-12-08-string-embedding.md) exactly (`pearson_delta` 0.169 vs
0.234, paired +0.065 [+0.047, +0.082]). New in this session:

| | ESM2 | STRING |
|---|---|---|
| CORUM AUC, same complex vs other pairs | 0.63 | 0.87 |
| nearest neighbour is a complex partner | 31% | 70% |
| Spearman ρ with response similarity, all pairs | 0.02 | 0.02 |

STRING's gain in `pearson_delta` is **+0.113 for the 91 val knockdowns with a complex partner in
training and +0.016 for the 92 without** (Mann-Whitney p = 1e-8). So STRING helps by pointing ridge
at a related knockdown it has already seen.

## What broke

- `python` on the PATH is miniconda, which lacks `pertflow`; use `.venv/bin/python`.

## State

- Notebook edited, committed without outputs. Checked by running cells 1, 15, 24, 33, 35 and 37 with
  `PERTFLOW_RUN=runs/baselines` (there is no flow eval yet).
- Local only (gitignored): `data/raw/string/`, `data/processed/replogle_k562/string_400_256.npz`,
  `runs/embeddings/`.

## Leakage check (later the same day)

Suraj's open question: STRING v12 (2023) text-mines papers published after Replogle 2022, so its
gain might be partly the answer leaking in.

- [embed_string.py](../../scripts/embed_string.py) gained three options:
  - `--version 11.0`, the January 2019 release;
  - `--drop-channels textmining`, which rebuilds the combined score from `protein.links.detailed`
    with STRING's own formula (prior 0.041 removed per channel, combined, prior added back; this
    reproduces STRING's combined score to within 2 points in 1,000);
  - `--largest-component`.
- **Why `--largest-component`.** Without text mining the network at ≥400 falls into 58 (v12) or 69
  (v11) pieces, against 1–2 with it. Each piece takes an eigenvalue-1 eigenvector, and a few genes get
  extreme coordinates. Ridge then blew up on a handful of val knockdowns (TRIM49C, HSD17B12, OPA1),
  giving an `energy_distance` of 0.89. Keeping the largest piece fixes it and leaves full v12
  unchanged (+0.0645 vs +0.0646).
- Section 6 has a new markdown cell, a table cell reading `runs/embeddings_leak_lcc/`, and a findings
  bullet.

Ridge on STRING minus ridge on ESM2, val, 183 knockdowns:

| STRING | `pearson_delta` | `mse_de` | `energy_distance` |
|---|---|---|---|
| v12 (2023) | +0.065 [+0.048, +0.082] | −0.015 | −0.056 [−0.087, −0.028] |
| v12, no text mining | +0.046 [+0.029, +0.063] | −0.010 | −0.026 [−0.059, +0.008] |
| **v11 (2019)** | **+0.052 [+0.035, +0.068]** | **−0.012** | **−0.040 [−0.070, −0.010]** |
| v11, no text mining | +0.039 [+0.023, +0.056] | −0.008 | +0.020 [−0.051, +0.135] |

**Verdict: not a leak.** v11, frozen before the screen, keeps about 80% of the `pearson_delta` gain
and improves every metric. The most conservative variant (v11 without text mining) keeps about 60%
on means; its `energy_distance` interval is wide and crosses zero.

```
D=data/processed/replogle_k562
python scripts/embed_string.py $D --dim 256 --version 11.0 --largest-component   # likewise the others
python scripts/compare_embeddings.py runs/embeddings_leak_lcc --split val esm2=$D/esm2.npz \
    string_v12=$D/string_400_256.npz v12_lcc=$D/string_400_256_lcc.npz \
    v12_no_tm=$D/string_400_256_no-textmining_lcc.npz v11=$D/string_400_256_v11_lcc.npz \
    v11_no_tm=$D/string_400_256_v11_no-textmining_lcc.npz
```

- Also broke: the v11 alias file's header is space-separated while its rows are tab-separated; the
  script now skips the header and names the columns itself. Rebuilding v12 after that fix gave the same
  genes and the same pairwise similarities (to 1e-9), only rotated eigenvectors, so I kept the original
  `string_400_256.npz`.
- Local only (gitignored): the v11 and v12 detailed files in `data/raw/string/` (about 250 MB),
  the new `string_400_256_*.npz`, `runs/embeddings_leak/` (before the fix) and `runs/embeddings_leak_lcc/`.
- **For Suraj:** the flow on STRING could be rerun on v11 to confirm its win over ridge holds there too.

## Next

- If Suraj trains a flow model on STRING, section 6 can add the flow to the same comparison.
- #10 still waits on the final model and its test evaluation.
