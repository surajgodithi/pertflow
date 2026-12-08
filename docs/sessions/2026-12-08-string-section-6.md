# 2026-12-08 — STRING vs ESM2 in notebook section 6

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

## Next

- If Suraj trains a flow model on STRING, section 6 can add the flow to the same comparison.
- #10 still waits on the final model and its test evaluation.
