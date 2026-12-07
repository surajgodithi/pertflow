# 2026-12-06 — Planning and initial pipeline

## What happened

Scoped the project from scratch and built the whole pipeline. Nothing has touched the real dataset
yet; everything was verified on synthetic data on a laptop CPU.

## Decisions and why

- **Flow matching over diffusion.** Diffusion starts from noise; flow matching starts from the
  actual control cells, which matches the biology (a knockdown acts on a cell that already exists)
  and makes the learned path itself the perturbation effect. Same model family otherwise.
- **Replogle et al. 2022, K562 essential screen.** Standard benchmark, roughly 310k cells, about
  2,000 targets, easy to download from Zenodo. **It is CRISPRi knockdown, not knockout** — an
  earlier suggestion of Norman 2019 was wrong for this purpose, since Norman is CRISPRa
  (activation). Note the knockdown/knockout distinction once in the notebook.
- **Design D: one transformer token per gene**, chosen over the safer PCA/MLP route after seeing
  training estimates of roughly 9–35 h on one L40S. The `tokenizer` config switch keeps B
  (`latent`, `n_latent_tokens: 1`) and gene modules (`64`) one line away, as both ablation and
  fallback.
- **ESM2 conditioning.** A one-hot perturbation ID cannot generalize to unseen genes. CellFlow
  uses the same idea: an MLP/transformer core with language-model embeddings describing the
  perturbation, not a language model over genes.
- **Scripts for heavy work, notebook for presentation.** The class deliverable is one `.ipynb`,
  but training inside it would make reruns painful.

## Results

Synthetic data (60 knockdowns, 300 genes, effects a nonlinear function of per-gene features so
generalization is possible). Held-out test knockdowns, `pearson_delta` / `pearson_delta_de` /
`energy_distance`:

| method | pearson_delta | pearson_delta_de | energy_distance |
|---|---|---|---|
| no_change | -0.06 | -0.11 | 24.9 |
| mean_shift | 0.27 | 0.61 | 18.4 |
| ridge | 0.79 | 0.89 | 8.8 |
| flow, 500 steps | 0.24 | 0.51 | 14.8 |
| flow, 3,000 steps | 0.73 | 0.85 | 9.1 |

The jump from 500 to 3,000 steps is the important part: conditioning works and the model learns
something gene-specific rather than a global mean shift. It was simply undertrained at 500.

Also verified: the OT pairing in `PairedBatchSampler._ot_reorder` reproduces the exact optimal
assignment cost, and `notebooks/project.ipynb` executes top to bottom producing 15 figures.

## What broke

- `ProcessedData.expression` originally returned rows in sorted order rather than the order asked
  for, which would have silently misaligned cells against their labels. Fixed to restore the
  caller's order.
- `train.py --resume` used `strict=False` on `load_state_dict`, which would hide a genuine
  architecture mismatch on resume. Now strict.

## State

- Commit `f7573c8` on `master`, working tree clean. (Remote created later the same day:
  https://github.com/surajgodithi/pertflow, private.)
- `gh` CLI is authenticated as `surajgodithi`.
- Verified: preprocessing, training, resume, evaluation, notebook execution — all on synthetic data
  only. Assumed but untested: anything about the real `.h5ad` (column names, control label, memory
  use), ESM2 embedding throughput, real GPU timings.
- `scripts/benchmark.py` numbers printed so far are from a laptop CPU and mean nothing for an L40S.

## Next

1. `bash scripts/download_data.sh`, then `scripts/preprocess.py` (~30 min, ~32 GB RAM). This is the
   first contact with real data; expect the knockdown count to drop after the single-guide and
   `--min-cells 50` filters.
2. `scripts/embed_genes.py` (~20 min on a GPU, one time).
3. `scripts/benchmark.py` on the real GPU **before** committing to a training schedule.
4. Train, evaluate, then fill in the notebook's section 7 and the interpretation figures. Budget a
   day at the end for writing, not compute.

### Open questions for the user

- ~~Repo name~~ — resolved: `pertflow`, private, created later the same day.
- **L40S access: SLURM cluster or a machine to SSH into?** Decides `slurm/train.sbatch` versus
  `nohup`.
- **AWS credits (~$100).** Recommended holding them as backup rather than duplicating L40S access
  already available. If used: spot instances, EBS for the data, stop the instance when idle.
