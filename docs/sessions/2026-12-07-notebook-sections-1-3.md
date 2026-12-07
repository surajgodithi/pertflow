# 2026-12-07 — Notebook sections 1–3 on real data (#8)

## What happened

- Ran sections 1–3 of [notebooks/project.ipynb](../../notebooks/project.ipynb) on
  `data/processed/replogle_k562`. All cells execute without errors; every figure was checked.
- Added a short interpretation after each figure, drawn from the real numbers below.
- Section 3: gene selection is now described as using control and training cells only (the leak
  fix from `6953a2e`), and listed after the split, which is the order the code runs in.
- The knockdown-not-knockout statement stays once, in the opening cell.

## What broke

- **The kernel died at the UMAP cell on macOS.** torch (imported by `pertflow.data`) and numba
  (used by UMAP's neighbour graph) load clashing OpenMP runtimes, and numba segfaults. Fixed in
  the setup cell with `os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")` before any
  import. `OMP_NUM_THREADS=1` does not help; `tbb` is not installed. Linux is probably unaffected.
- The on-target line printed "100% reduced their target" because of `:.0%` rounding; now `:.1%`
  (99.8%).

## Results (used in the prose)

- 303,111 cells, 1,832 knockdowns, 50–1,996 cells each (median 132), 10,691 controls.
- Median UMIs: 13,890 control, 13,377 knockdown.
- On-target: 1,661 measured, 99.8% reduced, median −0.33 (quartiles −0.62, −0.17).
  Target reduction vs effect size: Spearman ρ = −0.24, a weak relation.
- Effect size: median 2.30, max 11.68 (GATA1); 65.8% below 3. Ribosomal: 34 of 72 RPL/RPS in the
  strongest 200 (35 before the gene-set change). Split medians 2.33 / 2.08 / 2.32.
- Top 15: GATA1, AQR, CHMP3, INTS2, SUPT6H, EIF2S1, HSPA9, PHB, EIF2S3, MED9, MED30, EP400, PSMD2,
  MED12, PHB2.
- Heatmap clusters: Mediator (MED4/7/9/12/21/30), Integrator (INTS2/5/8), PHB/PHB2/HSPA9 lowering
  mitochondrially encoded genes; GATA1 lowers HBZ, HBG1/2, GP1BB.
- OT pairing on GATA1: mean squared distance 229.1 random vs 181.9 OT.

## State

- The notebook is committed without outputs, as before. A rendered preview of sections 1–3 is at
  `runs/preview/sections_1-3.html` (gitignored, local only).

## Next

- #9 (CORUM in section 6), then #10 once `runs/d2000/eval_test/` is in S3.
