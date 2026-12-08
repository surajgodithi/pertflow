# pertflow

Predict how single K562 cells respond to CRISPRi knockdowns of genes never seen in training, with
conditional flow matching over gene tokens. The deliverable is `notebooks/project.ipynb`; the
heavy steps run as scripts on a GPU.

Processed dataset: **303,111 cells x 2,000 genes over 1,832 knockdowns**, split by knockdown into
1,283 train / 183 validation / 366 test. Datasets are not in the repository; regenerate them with
the pipeline below, which is deterministic given `--seed 0`.

- **Data:** Replogle et al. 2022, K562 essential-gene Perturb-seq screen (CRISPRi), via scPerturb.
- **Model:** a transformer velocity field with one token per gene (2,000 genes). It carries control
  cells to knocked-down cells, conditioned on the ESM2 protein embedding of the target gene.
- **Baselines:** no change, mean shift, and ridge regression from ESM2 embedding to mean change.

## Setup

```bash
uv sync
source .venv/bin/activate
```

## Pipeline

```bash
bash scripts/download_data.sh                                    # 1.55 GB from Zenodo
python scripts/preprocess.py data/raw/ReplogleWeissman2022_K562_essential.h5ad data/processed/replogle_k562
python scripts/embed_genes.py data/processed/replogle_k562       # UniProt sequences + ESM2 (GPU)
python scripts/benchmark.py                                      # measure throughput first
python scripts/train.py configs/d2000.yaml                       # or: sbatch slurm/train.sbatch
python scripts/evaluate.py runs/d2000                            # flow model + baselines on test knockdowns
```

On AWS (one L40S, `g6e.xlarge`; needs `aws login --profile her2` first):

```bash
scripts/aws/ec2.sh launch                                        # once: key pair, security group, instance
scripts/aws/ec2.sh push                                          # copy the code over
scripts/aws/ec2.sh ssh 'bash pertflow/scripts/aws/setup_remote.sh'   # environment and data
scripts/aws/ec2.sh ssh                                           # then train inside tmux
scripts/aws/ec2.sh pull d2000                                    # bring a run back
scripts/aws/ec2.sh stop                                          # it also stops itself after an hour idle
```

Then open `notebooks/project.ipynb`. It reads `data/processed/replogle_k562` and `runs/d2000`; the
environment variables `PERTFLOW_DATA`, `PERTFLOW_RUN` and `PERTFLOW_EMB` point it elsewhere.

Preprocessing loads the full matrix into memory: give it about 32 GB of RAM.

## Checking the pipeline without a GPU

A small synthetic dataset runs the whole pipeline on a laptop CPU in a few minutes:

```bash
python scripts/make_synthetic.py
python scripts/preprocess.py data/synthetic/raw.h5ad data/synthetic/processed --n-genes 200 --n-pcs 20
python scripts/train.py configs/smoke.yaml --steps 3000
python scripts/evaluate.py runs/smoke --ode-steps 10
PERTFLOW_DATA=data/synthetic/processed PERTFLOW_RUN=runs/smoke PERTFLOW_EMB=data/synthetic/features.npz jupyter lab
```

## Configuration

`configs/d2000.yaml` holds every setting. The knobs that matter most:

| Setting | Effect |
|---|---|
| `model.tokenizer` | `gene`: one token per gene. `latent`: `n_latent_tokens` learned tokens (64 = gene modules, 1 = MLP-like) |
| `model.drift` | `ridge`: the flow learns the correction to a cross-fitted ridge prediction of each knockdown's mean change. `none`: the plain flow (ablation) |
| `model.pert_encoding` | `esm` or `onehot` (one-hot cannot generalise to unseen knockdowns: an ablation) |
| `train.ot` | optimal transport pairing of control and perturbed cells, or random pairing (ablation) |
| `train.perts_per_batch`, `train.cells_per_pert` | batch = their product; OT pairing happens within each knockdown |
| `model.grad_checkpoint` | trade compute for memory if a larger batch does not fit |

## Layout

```
src/pertflow/   data.py (preprocessing, batch sampler)  model.py (velocity field)  flow.py (loss, ODE, EMA)
                embeddings.py (UniProt + ESM2)  baselines.py  metrics.py  evaluation.py
scripts/        download, preprocess, embed, benchmark, train, evaluate, synthetic data
configs/        d2000.yaml (main run), smoke.yaml (CPU test)
notebooks/      project.ipynb (class deliverable)
```
