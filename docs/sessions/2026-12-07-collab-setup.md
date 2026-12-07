# 2026-12-07 — Shared context and work split

## What happened

- Tuhin joins the project. `CLAUDE.md` and `docs/sessions/` are now committed instead of
  gitignored, so both collaborators share the working context.
- Set up the mattpocock engineering skills: issues in GitHub Issues on `surajgodithi/pertflow`,
  default triage labels, single-context domain docs. Config lives in
  [docs/agents/](../agents/) and the `## Agent skills` block of [CLAUDE.md](../../CLAUDE.md).
- Answered the standing compute question: **AWS credits first** (shared account, Tuhin has
  access), SLURM only once they run out.

## Decisions and why

- The git rule now forbids AI attribution in commits, PRs, branch names and code comments, rather
  than "anything on the remote", since `CLAUDE.md` itself is now on the remote by choice.
- Proposed split (not yet confirmed with Tuhin): Suraj owns compute and the model (AWS, ESM2
  embeddings, benchmark, training runs); Tuhin owns baselines, evaluation analysis, interpretation
  and the notebook narrative. One owner for `notebooks/project.ipynb` avoids notebook merge
  conflicts.

## State

- Nothing new run. No ESM2 embeddings yet, no GPU timings, no real training run.
- `data/processed/replogle_k562` is 1.2 GB and exists only on Suraj's laptop; any other machine
  regenerates it (download + 48 s preprocessing) or copies it via S3.

## Next

1. AWS: check the G-instance vCPU quota (new accounts often have 0 and need a quota request,
   which can take a day), then launch a `g6e.xlarge`.
2. On it: download, preprocess, `embed_genes.py`, `benchmark.py`, then start `d2000`.
3. Tuhin, in parallel: baseline-only evaluation on real data, CORUM in place of the gene-name
   prefix stand-in, notebook sections 1–3 on real data.
