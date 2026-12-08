# 2026-12-07 — Shared context and work split

## What happened

- Tuhin joins the project. `CLAUDE.md` and `docs/sessions/` are now committed instead of
  gitignored, so both collaborators share the working context.
- Set up the mattpocock engineering skills: issues in GitHub Issues on `surajgodithi/pertflow`,
  default triage labels, single-context domain docs. Config lives in
  [docs/agents/](../agents/) and the `## Agent skills` block of [CLAUDE.md](../../CLAUDE.md).
- Answered the standing compute question: **AWS credits first** (shared account, Tuhin has
  access), SLURM only once they run out. Suraj trains (his laptop has the AWS setup); Tuhin takes
  baselines, analysis and the notebook.
- Opened GitHub issues #1–#10 for the split, under tracking issue #11, with sub-issues, native
  blockers, triage labels and `owner:suraj` / `owner:tuhin` labels.
- Reviewed all code for bugs and speed, fixed what was found (below), and regenerated
  `data/processed/replogle_k562`.

## Decisions and why

- The git rule now forbids AI attribution in commits, PRs, branch names and code comments, rather
  than "anything on the remote", since `CLAUDE.md` itself is now on the remote by choice.
- Proposed split (not yet confirmed with Tuhin): Suraj owns compute and the model (AWS, ESM2
  embeddings, benchmark, training runs); Tuhin owns baselines, evaluation analysis, interpretation
  and the notebook narrative. One owner for `notebooks/project.ipynb` avoids notebook merge
  conflicts.

## Code review: what changed

- **Leak fixed: highly variable genes were chosen using test-knockdown cells.** Genes now come
  from control and training cells only, like the PCA. The split is drawn before gene selection;
  it consumes the RNG first either way, so splits are identical. 118 of 2,000 genes changed
  (1,882 overlap); knockdowns, split, the 237 marked targets and median effect (2.30) unchanged.
  Preprocessing: 60 s, 10.2 GB peak.
- **Batch sampler no longer stalls the GPU.** The OT pairing ran `cdist` on the GPU and copied the
  cost back every step, which forced the CPU to wait for the previous step to finish. It now
  pairs on the CPU from `data.pca` (tiny: 8 x 16 x 16) and sends all indices in one pinned,
  non-blocking copy. Verified the optimal cost is identical to the old code on 200 batches (max
  relative difference 2e-16); batches differ only in ties from cells drawn twice.
- **Training loop no longer syncs every step:** the loss accumulates on the GPU and is read at
  log time only; a non-finite loss now stops the run instead of training on NaNs.
- **Fused AdamW on CUDA** (train and benchmark), and **EMA as one `_foreach_lerp_`** instead of a
  kernel per tensor. EMA verified bit-identical to the old version, including after
  `applied_to`.
- **Target-gene marker** used to build a mask the size of every token (B x 2000 x 256 floats,
  ~260 MB per forward at batch 128); it is now one in-place write per cell. Forward identical,
  gradients within 5e-7.
- Checked end to end. Real data: a 20-step train, a resume to 30 steps, and evaluation on 6 test
  knockdowns all ran (with random stand-in embeddings, so those numbers mean nothing). Synthetic,
  3,000 steps (`runs/smoke_long/config.yaml`), test knockdowns, flow `pearson_delta` (all /
  strongest quarter):

  | | all | strongest quarter |
  |---|---|---|
  | old code, old genes (last session) | 0.73 | 0.85 |
  | new code, old genes | 0.72 | 0.88 |
  | new code, leak-free genes | 0.63 | 0.77 |
  | ridge, either gene set | 0.79 | 0.87 |

  So the code changes are neutral. The drop in the last row comes from the gene set (174 of 200
  genes shared), on only 12 synthetic test knockdowns, so it is partly noise. Ridge did not move.
- Looked at and left alone: evaluation throughput (already GPU-bound at 200 cells), fused QKV
  (negligible), `torch.compile` (decide from `benchmark.py --compile` on the L40S, issue #3).

## AWS

- Account `her2` (645111675470, us-east-1), signed in with `aws login --profile her2` as **root**.
  Tuhin should get his own IAM user rather than root sign-in.
- [scripts/aws/ec2.sh](../../scripts/aws/ec2.sh) launches and drives one `g6e.xlarge`: key pair
  `pertflow` (`~/.ssh/pertflow.pem`), security group `pertflow-ssh` (SSH from the caller's current
  IP, added on each use), a 100 GB disk, and a CloudWatch alarm that stops the instance after an
  hour under 3% CPU. [setup_remote.sh](../../scripts/aws/setup_remote.sh) installs uv, the
  environment (Python 3.11), the data and the preprocessing on the instance.
- **Quota: 4 vCPUs of on-demand G instances in us-east-1 only** (exactly one g6e.xlarge); 0 in
  every other region checked and 0 for spot. Spot was within 15% of on-demand anyway (about
  $1.61–1.80 against $1.86/h), so the scripts use on-demand only.
- **First launch failed: no g6e.xlarge capacity in any us-east-1 zone.** The launch now tries
  every zone, then every region in `AWS_REGIONS` with enough quota. A retry loop got capacity on
  the second attempt, 4 minutes later.
- Quota increases to 4 vCPUs requested in us-east-2 and us-west-2 (pending); check with
  `scripts/aws/ec2.sh quota`.
- **Instance `i-037c99370340e16d4`**, g6e.xlarge in us-east-1, launched 2026-12-07 13:01 PT.
  L40S 46 GB, driver 595, torch 2.15.0+cu132, Python 3.11 env via uv. Disk 97 GB, 50 GB used by
  the AMI. It stops itself after an hour idle; `scripts/aws/ec2.sh start` brings it back with
  everything on disk.
- **Zenodo returns 403 to AWS addresses**, so `download_data.sh` cannot run on the instance. The
  processed data went to S3 from the laptop instead, and the instance fetched it through
  presigned URLs (it has no IAM role). Checksums match the laptop. The raw `.h5ad` is not on the
  instance; preprocess on the laptop if it ever changes.
- **S3 bucket `s3://pertflow-645111675470`** (private, all public access blocked) holds
  `processed/replogle_k562/` including `esm2.npz`. Anyone with access to the account pulls it with
  `aws s3 sync s3://pertflow-645111675470/processed/replogle_k562 data/processed/replogle_k562 --profile her2`.

## Results

- **ESM2 embeddings done** (`facebook/esm2_t33_650M_UR50D`, about a minute on the L40S):
  1,828 of 1,832 knockdowns have a sequence; 4 get a zero row. Shape (1832, 1280), no NaNs.
  The "pooler MISSING" warning from transformers is harmless: only `last_hidden_state` is used.
- **Benchmark on the L40S** (`scripts/benchmark.py`, batch 128, dim 256, depth 6; log kept at
  `~/bench.log` on the instance):

  | configuration | cells/s eager | cells/s compiled | peak GB (compiled) | 150k steps compiled |
  |---|---|---|---|---|
  | D: gene tokens, 2,000 genes | 273 | 423 | 21.1 | 12.6 h (~$23) |
  | D: gene tokens, 1,000 genes | 602 | 961 | 10.7 | 5.5 h |
  | gene modules, K=64 | 5,337 | 10,731 | 2.0 | 0.5 h |
  | B: K=1 | 5,617 | 13,891 | 0.8 | 0.4 h |

  **`compile: true` is now set in `configs/d2000.yaml`.** Verified on real data: a compiled
  400-step run held 421 cells/s, and validation, checkpoints and `evaluate.py` all worked.
- **Today's loop changes are worth about 1%** on real data (272 vs 270 cells/s, old code from
  `2cb38ab`, 600 steps each, matching losses). The step is GPU-bound at about 0.47 s eager, so the
  removed stalls were small. The real lever was compilation.
- GPU utilisation is low: about 38 TFLOPS achieved against the L40S's ~360 bf16 peak. Much of the
  step is memory-bound elementwise work on 128 x 2000 x 256 activations (adaLN modulation,
  gates, fp32 residual stream), which is why compilation helps so much. Head dim is 32 (8 heads
  at dim 256); 4 heads of 64 may be faster but changes the model, so it was left alone.

## State

- Main run in progress (see Next). Tuhin finished #7 in parallel: ridge 0.193 / 0.388 test
  `pearson_delta` (all / strongest quarter); see `2026-12-07-baselines.md`.
- `data/processed/replogle_k562` is 1.2 GB and exists only on Suraj's laptop; any other machine
  regenerates it (download + 48 s preprocessing) or copies it via S3.

## Next

1. **Superseded:** the main run was stopped at step 39,700; see
   [2026-12-07-plain-flow-run.md](2026-12-07-plain-flow-run.md). Original note:
   **Main run (#4) is training**: started 14:13 PT in tmux session `train` on the instance
   (`.venv/bin/python scripts/train.py configs/d2000.yaml --resume`, output also in
   `runs/d2000.log`), 420 cells/s, expected to finish around 03:00 PT on 2026-12-08. Restarting
   the stopped instance took 6 attempts over half an hour (no capacity in its zone). Then
   evaluate (#5) and pull the run back with `scripts/aws/ec2.sh pull d2000`.
   Early stopping was considered and rejected: the LR anneals on a cosine schedule and validation
   on 32 knockdowns is noisy; `best.pt` already keeps the peak. Stop by hand if validation
   plateaus well below ridge.
   SageMaker is a fallback if EC2 capacity stays short: the account has quota for one
   `ml.g6e.xlarge` training job, on-demand or spot (EC2 spot quota is 0). Not set up.
2. Tuhin: pull the data from S3 (above) or regenerate it locally; then #7 (baselines, now
   unblocked since `esm2.npz` exists), #8 (notebook 1–3), #9 (CORUM).
3. Tuhin needs repo collaborator access and, ideally, his own IAM user instead of root sign-in.
