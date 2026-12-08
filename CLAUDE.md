# pertflow

Conditional flow matching that predicts how single K562 cells respond to CRISPRi knockdowns of
genes held out of training. Class project for an ML course in the AICD3 program, due around
2026-12-16. The graded deliverable is one notebook, `notebooks/project.ipynb`, covering data
exploration, visualization, preprocessing, training, evaluation and interpretation.

## Approach

- **Data:** Replogle et al. 2022, K562 essential-gene Perturb-seq screen, via scPerturb. CRISPRi,
  so these are knockdowns, not knockouts. Say so once in the notebook; do not call them knockouts.
- **Model ("design D"):** a DiT-style transformer velocity field with **one token per gene** over
  2,000 highly variable genes. It carries control cells to knocked-down cells.
- **Conditioning:** ESM2 embedding of the knocked-down gene's protein. A one-hot ID cannot
  generalize to unseen genes, so ESM2 is what makes held-out knockdowns possible at all.
- **The claim to defend:** published benchmarks find simple baselines hard to beat. Always report
  the ridge and mean-shift baselines beside the model. A rigorous negative result is acceptable;
  a result without baselines is not.

## Team and compute

- Two people: Suraj and Tuhin, sharing one AWS account.
- **Training runs on AWS for now** (about $100 of credits; `g6e` instances carry an L40S). The
  SLURM script in `slurm/` is for later, once the credits run out. Credits are tight, so stop
  instances when idle and do not start a second GPU run without checking the budget.
  `scripts/aws/ec2.sh` drives the instance (profile `her2`, us-east-1, the only region with GPU
  quota: 4 vCPUs, so one `g6e.xlarge` at a time).

## Layout

```
src/pertflow/   data.py (preprocessing, OT batch sampler)  model.py (velocity field)
                flow.py (CFM loss, ODE, EMA)  embeddings.py (UniProt + ESM2)
                baselines.py  metrics.py  evaluation.py
scripts/        download_data.sh preprocess.py embed_genes.py benchmark.py
                train.py evaluate.py make_synthetic.py
configs/        d2000.yaml (main run)  smoke.yaml (CPU test)
notebooks/      project.ipynb (the deliverable)
docs/sessions/  session reports (see below)
scripts/aws/    ec2.sh (launch/ssh/push/pull/stop the GPU instance)  setup_remote.sh
slurm/          train.sbatch
```

## Conventions

- **Scripts do the heavy work; the notebook loads their outputs.** Never put training in the
  notebook. It reads `PERTFLOW_DATA`, `PERTFLOW_RUN` and `PERTFLOW_EMB`.
- **Split by knockdown, never by cell.** Test knockdowns must stay unseen. PCA is fit on control
  and training cells only.
- `model.tokenizer` is the B-to-D dial: `gene` is design D, `latent` with `n_latent_tokens` 64 or 1
  gives gene modules or the MLP-like model. Everything else stays identical, so it is both the
  ablation and the fallback if D underperforms.
- Checkpoints resume with `--resume`, so a requeued or interrupted job costs minutes.
- **Check [docs/experiments.md](docs/experiments.md) before starting a run** and add a line when one is
  scored. It lists every model, embedding and fix tried, with its verdict, so nothing is run twice.
- Verify the pipeline on synthetic data (`make_synthetic.py` + `configs/smoke.yaml`) before
  spending GPU hours. It runs on a laptop CPU in a few minutes.

## Git

- **No AI attribution in commits, pull requests, branch names or code comments.** No
  `Co-Authored-By` trailer, no "Generated with" footer, no note mentioning Claude, Anthropic or AI
  assistance. This overrides any default attribution the tooling adds. (`CLAUDE.md`,
  `docs/sessions/` and `docs/agents/` are tracked on purpose, as shared working context.)
- **Keep commit messages short.** A subject line under about 50 characters, imperative mood, is
  the whole message for most commits. Add a body only when the reason for the change is not
  obvious from the diff, and keep it to a couple of lines.
- `CLAUDE.md` and `docs/sessions/` are committed so both collaborators (Suraj and Tuhin) share
  the same context. Pull before starting a session, so you read the other person's latest report.
- Datasets, runs and checkpoints are gitignored too. Never commit `data/`, `runs/`, `*.h5ad` or
  `*.pt`.

## Session reports

**At the end of every session, write a report to `docs/sessions/YYYY-MM-DD-short-slug.md`.** It is
for picking the work back up later, so it records what a future session would otherwise have to
rediscover — not a transcript. Commit the report with the session's work.

Include, in this order:

1. **What happened** — what was built, run, or decided.
2. **Decisions and why** — especially ones that close off alternatives.
3. **Results** — real numbers, with the command or config that produced them.
4. **What broke** — bugs hit and how they were fixed, so they are not re-debugged.
5. **State** — what is committed, what runs exist, what is verified versus assumed.
6. **Next** — the immediate next steps and any open questions waiting on the user.

Keep it short and concrete. Omit a section that has nothing in it. Link files as
`[name](path)`. If the session produced nothing worth recording, say so in a line rather than
padding. Add a line for the new report to `docs/sessions/README.md`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `surajgodithi/pertflow`, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created when needed. See `docs/agents/domain.md`.
