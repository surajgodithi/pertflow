# 2026-12-10 — README for the final model, report figures in the notebook

## What happened

- **[README.md](../../README.md) rewritten for the final model.** It now covers:
  - the STRING embedding, the ridge drift + learned correction, and `small_10k` at step 7,500;
  - a results section with `test_scores.png`, `test_vs_ridge.png` and `test_cells.png`, and a table of
    the test scores;
  - the pipeline, including `embed_string.py`, the final training and evaluation commands,
    `make_figures.py` and the S3 sync;
  - a configuration table with `embeddings`, `cond_dropout`, `dim`/`depth` and `keep_every`.

  The AWS section is kept but marked as needed only for the gene-token runs and ESM2.
- **Notebook:** added Suraj's two figures that its own plots don't cover:
  - `val_training_length.png` in section 4, with a cell explaining why the network is small and training
    is short;
  - `test_cells.png` in section 5, before "What the plots show", with one more sentence there.

  Both are shown with `IPython.display.Image`, so they are embedded in a saved copy with outputs.
- Ran the whole notebook again: no errors.

## Decisions and why

- Figures are shown in code cells, not markdown image links. A link breaks once the notebook is
  submitted on its own; an output cell embeds the PNG.
- `val_training_length.png` is loaded as a committed image because its validation runs exist only on
  Suraj's laptop. The notebook says so.

## State

- Committed: README, notebook (without outputs), this report.
- `CLAUDE.md`'s "Approach" section still describes design D on ESM2 as the model; Suraj owns it.

## Next

- Before 2026-12-16: save a copy of the notebook with outputs for submission.
