# 2026-12-06 (later) — Download and preprocessing

## What happened

Downloaded the real Replogle K562 essential screen and preprocessed it. First contact with real
data, and it broke an assumption in the preprocessing script, which was rewritten. ESM2 embeddings
were deliberately deferred by the user.

## Decisions and why

- **Preprocessing now streams the file in row blocks.** `X` in this `.h5ad` is stored **dense**
  float32, 310,385 x 8,563 = **10.6 GB in one piece**; the original code called `.toarray()` and
  then copied the filtered result, peaking near 21 GB on a 32 GB machine. Streaming keeps peak
  memory to about 11.6 GB measured, and the new `--block` flag lowers it further.
  Sparse storage would not have helped: the matrix is 44% non-zero, so CSR would be larger.
- **Gene selection runs on a 50,000-cell sample**, not all cells. Verified safe first: any
  contiguous 12k-cell block covers ~1,950 of the 2,058 perturbations and 99.8% of neighbouring
  cells have different labels, so the file is already shuffled and a contiguous sample is
  representative. This also avoids scattered reads on a gzip-chunked dataset.
- **ESM2 model weights not downloaded.** User chose to skip; they need ~2.5 GB from HuggingFace and
  internet. The UniProt proteome (20,429 reviewed human proteins, 13 MB) *is* cached at
  `data/raw/uniprot_human_reviewed.fasta`, so only the model weights are still missing.

## Results

Preprocessing ran in **48 seconds**, peak RSS 11.6 GB.

| | |
|---|---|
| Cells kept | 303,111 of 310,385 |
| Genes | 2,000 highly variable, of 8,563 measured |
| Knockdowns | 1,832 of 2,058 (after `--min-cells 50`) |
| Split | 1,283 train / 183 val / 366 test |
| Control cells | 10,691 |
| Cells per knockdown | median 132, range 50–1,996 |
| PCA, 50 components | 20.1% of variance |

Auto-detection worked: `perturbation` column, `control` label, symbols in `var['gene_name']`.
All cells are single-guide (`nperts` is 0 or 1 throughout).

**On-target QC — the screen worked.** The target gene is measured for 1,661 of 1,832 knockdowns,
and **99.8% of them reduced their own target**, median change -0.33 log units (quartiles -0.62,
-0.33, -0.17).

**Effect sizes are biologically sensible**, which is good evidence the processing is correct.
Median effect 2.30, max 11.68. The strongest is **GATA1 (11.7)** — the master erythroid
transcription factor, and K562 is an erythroleukemia line, so this is exactly what should top the
list. The rest of the top 15 is core essential machinery: AQR (splicing), INTS2 (Integrator),
EIF2S1/EIF2S3 (translation initiation), MED9/MED30/MED12 (Mediator), PSMD2 (proteasome),
PHB/PHB2 (prohibitin). Multiple Mediator subunits clustering together is promising for the
interpretation section. Ribosomal genes are enriched: 35 of 72 RPL/RPS knockdowns are in the 200
strongest.

Smoke-tested the training path on the real data: sampler builds in 0.2 s (1.21 GB of expression on
device), OT-paired batch in 0.01 s, three training steps and an ODE integration all fine.

## Known limitation

**The knocked-down gene's own token is marked for only 237 of 1,832 knockdowns**, because essential
genes are usually uniformly expressed and so rarely survive highly-variable-gene selection. The
`target_embed` feature in `model.py` therefore does little. This is not fatal — ESM2 conditioning
is the real generalisation mechanism, and the on-target QC uses `target_expr` computed over all
8,563 measured genes, so that analysis is unaffected. Options if it matters later: force-include
measured target genes in the gene set (costly — attention scales with the square of token count),
or drop the feature. Recommendation is to leave it and note it as a limitation.

## State

- **Private repo: https://github.com/surajgodithi/pertflow**, branch `master`, everything pushed.
  Named `pertflow` after the package; the local folder is still `flowmatching-pertubation` with the
  typo, which does not matter since the remote name is what shows.
- **History was rewritten and force-pushed** at the user's request, to four commits ending at
  `1cd344c`. The rewrite stripped attribution trailers from every message and removed `CLAUDE.md`
  and `docs/sessions/` from every tree, which emptied and dropped the commit that had only added
  them. Code is byte-identical: the diff between the old and new tips is empty.
- A local backup of the pre-rewrite history sits at `refs/original/refs/heads/master`. It was
  never pushed, and the user chose to keep it for now. To drop it:
  `git update-ref -d refs/original/refs/heads/master && git reflog expire --expire=now --all && git gc --prune=now`
- **This file and `CLAUDE.md` are gitignored**, so they live only on the laptop and no clone will
  carry them. Copy them by hand when working on another machine.
- Verified at push time that the remote holds 23 source files and no `data/`, `runs/`, `*.h5ad` or
  `*.pt`.
- `data/raw/` and `data/processed/` are gitignored and exist **only on the laptop**. Any other
  machine must rerun `scripts/download_data.sh` and `scripts/preprocess.py`; both are deterministic
  given `--seed 0`, so the splits will match.
- Verified on real data: preprocessing, sampler, model forward/backward, ODE integration.
- Not verified: ESM2 embedding step, any GPU timing, full training.

## Next

1. Download ESM2 weights (~2.5 GB, needs internet), then `scripts/embed_genes.py`. The script
   currently picks CUDA or CPU only — **adding MPS support would make it practical on this Mac**
   (Metal is available; use float32, as float16 on MPS can produce NaNs).
2. `scripts/benchmark.py` on the real L40S before fixing a training schedule.
3. Train, evaluate, fill in the notebook.

### Open questions for the user

- **L40S access: SLURM cluster or an SSH box?** Decides `slurm/train.sbatch` versus `nohup`, and
  whether the data has to be regenerated on that machine or copied across.
- Whether to use the ~$100 of AWS credits at all. Standing recommendation: hold them as backup
  rather than duplicating L40S access already available.
