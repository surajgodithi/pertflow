# Session reports

Newest first. Format and expectations are in [CLAUDE.md](../../CLAUDE.md).

- [2026-12-10 — README and report figures](2026-12-10-readme-figures.md) — README rewritten for the
  STRING flow with a results section; `val_training_length.png` and `test_cells.png` added to the notebook.
- [2026-12-08 — Write-up of the final model (#10)](2026-12-08-write-up.md) — notebook rewritten
  around the STRING flow; sections 4, 5 and 7 written; whole notebook runs top to bottom; retrain
  of `small_10k` reproduces the scored model on val.
- [2026-12-08 — STRING vs ESM2 in section 6, leakage check](2026-12-08-string-section-6.md) — notebook now compares
  the two embeddings; STRING puts a complex partner nearest for 70% vs 31%, and its ridge gain comes
  from knockdowns with a partner in training (+0.113 vs +0.016). Leakage check: STRING v11 (2019)
  keeps ~80% of the gain (+0.052 vs +0.065), so it is not a leak.
- [2026-12-08 — STRING embedding](2026-12-08-string-embedding.md) — ridge on a STRING network
  embedding beats ridge on ESM2 on every metric (val pearson_delta 0.234 vs 0.169); STRING v11 (2019)
  keeps about 80% of the gain, so it is not leakage. The flow on STRING overfits by memorising training
  knockdowns. Final model `runs/small_10k/step_7500.pt` (small, 10k steps) beats ridge on STRING on
  means and energy distance (−0.028), also on v11, but all its gain sits on val knockdowns with a CORUM
  partner in training; it ties ridge on the rest. **Test, scored once:** it beats ridge on STRING
  (pd 0.280 vs 0.271, ed −0.045 [−0.059, −0.032]) and ridge on ESM2 (ed −0.136). The gain is mostly on
  partner knockdowns, and the partner hybrid is no better than the standalone flow. Report figures in
  [docs/figures/](../figures/README.md). Every test is listed in [docs/experiments.md](../experiments.md).
- [2026-12-07 (late night) — Noise ceiling and CPU screen](2026-12-07-cpu-screen.md) — pearson_delta
  ceiling 0.47 vs ridge 0.17 on 183 val knockdowns; latent-1 + conditioning dropout ties ridge on means
  and beats its energy distance early on; as design D on the GPU it fails (stopped at ~3.8k steps).
- [2026-12-07 (night) — Ridge drift](2026-12-07-ridge-drift.md) — flow now learns a correction to
  cross-fitted ridge; beats ridge on 300 synthetic knockdowns but not on real data (0.05 vs 0.114
  val); `runs/d2000` stopped at 22k.
- [2026-12-07 (evening) — Main run stopped](2026-12-07-plain-flow-run.md) — plain flow stayed
  below mean shift for 39.7k steps and was stopped; plan: ridge drift with cross-fitting.
- [2026-12-07 — CORUM complexes (#9)](2026-12-07-corum.md) — same-complex knockdowns respond
  alike (AUC 0.83); ESM2 only partly knows it (AUC 0.63, but nearest neighbour is a partner 31%
  vs 1.6% by chance).
- [2026-12-07 — Notebook sections 1–3 (#8)](2026-12-07-notebook-sections-1-3.md) — sections
  1–3 run on real data with final text; fixed a macOS kernel crash at the UMAP cell.
- [2026-12-07 — Baseline results (#7)](2026-12-07-baselines.md) — `--baselines-only` in
  `evaluate.py`; test ridge pearson_delta_de 0.34 (0.61 strongest quarter) vs mean shift 0.26;
  data regenerated locally is byte-identical to S3.
- [2026-12-07 — Shared context and work split](2026-12-07-collab-setup.md) — Tuhin joins;
  notes now committed; skills config; AWS credits first, SLURM later.
- [2026-12-06 (later) — Download and preprocessing](2026-12-06-download-and-preprocess.md) —
  real data in hand: 303,111 cells, 1,832 knockdowns; rewrote preprocessing to stream a dense
  10.6 GB matrix; on-target QC passed.
- [2026-12-06 — Planning and initial pipeline](2026-12-06-project-setup.md) — scoped the project,
  chose Replogle 2022 and design D, built and smoke-tested the whole pipeline on synthetic data.
