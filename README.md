# pertflow

Predict how single K562 cells respond to CRISPRi knockdowns of genes never seen in training, with
conditional flow matching. The deliverable is `notebooks/project.ipynb`; the heavy steps run as
scripts.

Processed dataset: **303,111 cells x 2,000 genes over 1,832 knockdowns**, split by knockdown into
1,283 train / 183 validation / 366 test. Datasets are not in the repository; regenerate them with
the pipeline below, which is deterministic given `--seed 0`.

- **Data:** Replogle et al. 2022, K562 essential-gene Perturb-seq screen (CRISPRi), via scPerturb.
- **Gene embedding:** each knocked-down gene is described by its position in the STRING protein
  interaction network (v12, combined score ≥ 400, 256 dimensions). This is what lets a model handle
  genes held out of training. The original plan used the ESM2 protein language model, which is kept as
  a baseline.
- **Model:** a velocity field $v(x, t \mid p) = d(p) + f_\theta(x, t, p)$. The drift $d(p)$ is ridge
  regression's prediction of the knockdown's mean change from its STRING embedding. The network
  $f_\theta$ learns a cell-level correction to it: one latent token for all 2,000 genes, three DiT-style
  blocks of width 128, with the knockdown's conditioning dropped half the time during training (about
  1.9M parameters, [configs/small_10k.yaml](configs/small_10k.yaml), checkpoint at step 7,500). It
  trains in a few minutes on a laptop CPU.
- **Baselines:** no change, mean shift, and ridge regression from the STRING or ESM2 embedding to the
  mean change.

The planned design (a transformer with one token per gene, conditioned on ESM2) did not beat ridge in
three GPU runs; [docs/experiments.md](docs/experiments.md) lists everything that was tried.

## Results

Test split: 366 knockdowns never seen in training, up to 200 cells each, scored once after the model
and checkpoint were fixed on validation knockdowns.

![Absolute test scores](docs/figures/test_scores.png)

| method | `pearson_delta` ↑ | `mse_de` ↓ | `energy_distance` ↓ |
|---|---|---|---|
| **flow (final model)** | **0.280** | **0.080** | **0.548** |
| ridge on STRING | 0.271 | 0.086 | 0.593 |
| ridge on ESM2 | 0.193 | 0.106 | 0.684 |
| mean shift | 0.140 | 0.118 | 0.747 |
| no change | 0.003 | 0.133 | 0.818 |

![Flow minus ridge on STRING](docs/figures/test_vs_ridge.png)

- **The flow beats its own starting point, ridge on STRING:** `energy_distance` −0.045 (95% interval
  −0.059 to −0.032), `mse_de` −0.006, `pearson_delta` +0.009, with `pearson_delta_de` tied. On the
  strongest quarter of knockdowns the `energy_distance` gain is −0.164.
- **The gene embedding matters more than the model.** Ridge on STRING beats ridge on ESM2 by +0.078 in
  `pearson_delta`. The gain holds with STRING v11 (2019), released before the screen, so it is not
  leakage. Knockdowns of subunits of the same protein complex respond alike, and STRING encodes complex
  membership far better than ESM2.
- **The gain sits mostly on knockdowns with a CORUM complex partner in training** (`energy_distance`
  −0.074 with a partner, −0.010 without).

![Predicted cells, the four strongest test knockdowns](docs/figures/test_cells.png)

- **Main limitation: both models under-predict strong responses.** The flow moves control cells further
  toward the observed cells than ridge does, but neither gets there: the slope of predicted on observed
  mean change is 0.1–0.2 for the strongest knockdowns.

All six figures, with captions, are in [docs/figures/](docs/figures/README.md).

## Setup

```bash
uv sync
source .venv/bin/activate
```

## Pipeline

```bash
D=data/processed/replogle_k562
bash scripts/download_data.sh                                    # 1.55 GB from Zenodo
python scripts/preprocess.py data/raw/ReplogleWeissman2022_K562_essential.h5ad $D
python scripts/embed_genes.py $D                                 # UniProt sequences + ESM2 (GPU)
python scripts/embed_string.py $D --dim 256                      # STRING network embedding (CPU, seconds)
python scripts/train.py configs/small_10k.yaml                   # final model, a few minutes on CPU
python scripts/evaluate.py runs/small_10k --checkpoint step_7500.pt --out runs/small_10k/eval_test_7500
python scripts/evaluate.py runs/baselines --baselines-only --config configs/d2000.yaml   # ridge on ESM2
python scripts/make_figures.py                                   # docs/figures/
```

The STRING download URLs are in the docstring of `scripts/embed_string.py`. Its options
`--version 11.0`, `--drop-channels textmining` and `--largest-component` build the leakage-check
embeddings; `scripts/compare_embeddings.py` scores ridge on any set of embeddings against ESM2 on
validation knockdowns. `scripts/partner_split.py` splits a run's scores by whether a knockdown has a
CORUM complex partner in training.

The test split has been scored once. Choose models on validation knockdowns (`--split val`).

Then open `notebooks/project.ipynb`. It reads `data/processed/replogle_k562` and `runs/small_10k`;
the environment variables `PERTFLOW_DATA`, `PERTFLOW_RUN` and `PERTFLOW_EMB` point it elsewhere. The
final model's test outputs are in S3:

```bash
aws s3 sync s3://pertflow-645111675470/runs/small_10k runs/small_10k --profile her2
aws s3 sync s3://pertflow-645111675470/runs/baselines runs/baselines --profile her2
```

Preprocessing loads the full matrix into memory: give it about 32 GB of RAM.

## GPU runs on AWS

The final model needs no GPU. The gene-token runs and ESM2 embedding used one L40S (`g6e.xlarge`;
needs `aws login --profile her2` first):

```bash
scripts/aws/ec2.sh launch                                        # once: key pair, security group, instance
scripts/aws/ec2.sh push                                          # copy the code over
scripts/aws/ec2.sh ssh 'bash pertflow/scripts/aws/setup_remote.sh'   # environment and data
scripts/aws/ec2.sh ssh                                           # then train inside tmux
scripts/aws/ec2.sh pull d2000                                    # bring a run back
scripts/aws/ec2.sh stop                                          # it also stops itself after an hour idle
```

## Checking the pipeline on synthetic data

A small synthetic dataset runs the whole pipeline on a laptop CPU in a few minutes:

```bash
python scripts/make_synthetic.py
python scripts/preprocess.py data/synthetic/raw.h5ad data/synthetic/processed --n-genes 200 --n-pcs 20
python scripts/train.py configs/smoke.yaml --steps 3000
python scripts/evaluate.py runs/smoke --ode-steps 10
PERTFLOW_DATA=data/synthetic/processed PERTFLOW_RUN=runs/smoke PERTFLOW_EMB=data/synthetic/features.npz jupyter lab
```

## Configuration

Each run is one YAML file in `configs/`; [configs/small_10k.yaml](configs/small_10k.yaml) is the final
model and [configs/d2000.yaml](configs/d2000.yaml) the original gene-token design. The knobs that
matter most:

| Setting | Effect |
|---|---|
| `embeddings` | the gene embedding (`.npz`) for both the drift and the conditioning; `cond_embeddings` overrides the conditioning alone |
| `model.tokenizer` | `gene`: one token per gene. `latent`: `n_latent_tokens` learned tokens (64 = gene modules, 1 = MLP-like; the final model uses 1) |
| `model.drift` | `ridge`: the flow learns the correction to a cross-fitted ridge prediction of each knockdown's mean change. `none`: the plain flow (ablation) |
| `model.cond_dropout` | probability that a cell's knockdown conditioning is replaced by a learned null in training (final model: 0.5) |
| `model.dim`, `model.depth` | width and number of blocks (final model: 128 and 3; larger networks memorise the training knockdowns) |
| `model.pert_encoding` | `esm` (the embedding table, whichever it is) or `onehot` (cannot generalise to unseen knockdowns: an ablation) |
| `train.ot` | optimal transport pairing of control and perturbed cells, or random pairing (ablation) |
| `train.perts_per_batch`, `train.cells_per_pert` | batch = their product; OT pairing happens within each knockdown |
| `train.keep_every` | keep `step_<n>.pt` checkpoints so a run's trajectory can be scored |

## Layout

```
src/pertflow/   data.py (preprocessing, batch sampler)  model.py (velocity field)  flow.py (loss, ODE, EMA)
                embeddings.py (UniProt + ESM2)  baselines.py  metrics.py  evaluation.py
scripts/        download, preprocess, embed (ESM2, STRING), train, evaluate, compare_embeddings,
                partner_split, make_figures, benchmark, synthetic data
configs/        small_10k.yaml (final model), d2000.yaml (gene-token design), smoke.yaml (CPU test), variants
notebooks/      project.ipynb (class deliverable)
docs/           experiments.md (every run and its verdict), figures/, sessions/ (session reports)
```
