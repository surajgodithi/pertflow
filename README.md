# PertFlow

**Suraj Godithi and Tuhin Chatterjee**

PertFlow predicts how a population of single cells responds when a gene is turned down, for genes it
never saw in training. It starts from a strong linear baseline and uses conditional flow matching to
learn what that baseline misses: how the response differs from cell to cell.

On 366 held-out knockdowns, PertFlow matched the measured cell populations more closely than the
baseline (energy distance 0.548 against 0.593, lower is better), with a small improvement in the
predicted average response.

## The gap in drug discovery

**Choosing the right target is one of the hardest steps in drug discovery.** Only about 10% of clinical
programmes are eventually approved, and drug mechanisms with human genetic support are 2.6 times more
likely to succeed than those without it [1]. Knowing what happens in a cell when a gene is turned down
is one source of evidence for choosing a target, because many drugs work by reducing a protein's
activity.

**That evidence is expensive to collect.** Perturb-seq turns genes down with CRISPR interference
(CRISPRi) and reads out the RNA of each cell. One genome-scale study needed more than 2.5 million cells
[2], and the experiment has to be repeated for each new cell type or condition. A model that predicts
the response to an untested knockdown could help decide which experiments to run first.

**Current models leave two problems open:**

1. **Simple baselines are hard to beat.** A 2025 benchmark compared five foundation models and two other
   deep learning models with deliberately simple baselines, and none outperformed them [3].
2. **An average hides differences between cells.** Two knockdowns can have the same average effect when
   one shifts every cell a little and the other changes only some cells a lot. For a drug target, it
   matters whether most cells respond or only a few.

PertFlow addresses both: it builds on a strong simple baseline instead of replacing it, and it predicts a
population of cells instead of one average.

**Scope.** This is a research prototype, tested on one leukemia cell line (K562) and one screen of
essential genes. The screen uses CRISPRi, so these are knockdowns (the gene is turned down), not
knockouts, and a knockdown only approximates what a drug does. The model has not been tested on drug
responses.

## Approach

![PertFlow: ridge's shared shift plus a flow network's per-cell correction move control cells to predicted knocked-down cells](docs/figures/approach.svg)

*Illustration; the dots are not real data.*

1. **Describe the gene.** Each gene is represented by its position in STRING, a network of protein
   associations. This is what lets the model handle a gene it has never seen: it can relate the new gene
   to its network neighbours in the training set.
2. **Predict the shared shift.** Ridge regression predicts the knockdown's average effect, the same for
   every cell.
3. **Learn a correction for each cell.** A flow matching network adjusts that shift depending on where
   each cell starts.
4. **Move the cells.** Control cells follow the combined direction in small steps and become the
   predicted population.
5. **Compare with real measurements.** Predictions for held-out knockdowns are scored against the
   measured cells, beside the baselines.

## Method in detail

### Data and preprocessing

The data is the K562 essential-gene screen from Replogle et al. 2022 [2], as harmonised by scPerturb. It
is processed by [src/pertflow/data.py](src/pertflow/data.py):

- Keep cells with a single perturbation, and knockdowns with at least 50 cells.
- Scale each cell to 10,000 counts and take log(1 + x).
- Select the 2,000 most variable genes and fit a 50-component PCA. Both use only control and training
  cells, so nothing about held-out knockdowns leaks in.
- Split **by knockdown, not by cell**: 1,283 train / 183 validation / 366 test.

The result is 303,111 cells × 2,000 genes over 1,832 knockdowns, including 10,691 control cells.
Datasets are not in the repository; the pipeline below regenerates them, with a fixed seed.

### Gene representation

We take the human STRING v12 network, keep links with a combined score of at least 400, normalise its
adjacency matrix symmetrically, and use the 256 leading eigenvectors as coordinates
([scripts/embed_string.py](scripts/embed_string.py)). Genes that share partners get similar coordinates.
STRING covers 1,822 of the 1,832 knocked-down genes; the rest get a zero vector. Our original choice,
the ESM2 protein language model, is kept as a comparison.

### Model

For a cell $x$, flow time $t$ from 0 to 1, and knockdown $p$, the model predicts a velocity:

$$v(x, t \mid p) = d(p) + f_\theta(x, t, p)$$

- **$d(p)$, the shared shift,** is ridge regression's prediction of the average change. For training
  knockdowns it comes from 5-fold cross-fitting: each one is predicted by a ridge model that did not see
  it. The network therefore learns to correct realistic errors.
- **$f_\theta$, the per-cell correction,** is a small transformer in the style of DiT
  ([src/pertflow/model.py](src/pertflow/model.py)). The 2,000 gene values are projected to one token of
  width 128, which passes through three blocks. Each block attends to four tokens made from the STRING
  embedding and is modulated by the time and the knockdown (adaptive layer normalisation). The output is
  one value per gene.

The network has about 1.9 million parameters.

### Training

1. **Pair cells.** Each step samples 4 knockdowns and 32 cells from each, plus 128 control cells. Within
   each knockdown, control and knocked-down cells are matched by optimal transport: the assignment that
   minimises total squared distance in PCA space. Sequencing destroys the cell, so no cell is measured
   both before and after, and these pairs are a modelling choice rather than observed trajectories.
2. **Pick a point between them.** For a pair $(x_0, x_1)$ and a random time $t$:

   $$x_t = (1 - t) x_0 + t x_1 + \sigma\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I), \quad \sigma = 0.05$$

3. **Predict the direction.** The loss is the mean squared error against the straight line between the
   two cells:

   $$\mathcal{L} = \lVert v(x_t, t \mid p) - (x_1 - x_0) \rVert^2$$

| Setting | Final model ([configs/small_10k.yaml](configs/small_10k.yaml)) |
|---|---|
| Optimizer | AdamW, weight decay 0.01, gradient clipping at 1.0 |
| Learning rate | 3e-4 after a 2,000-step warm-up, then cosine decay to 3e-5 |
| Batch | 128 pairs (4 knockdowns × 32) |
| Conditioning dropout | 0.5: half the time the network does not see which gene was knocked down |
| Weights used | Exponential moving average, decay 0.999 |
| Length | 10,000 steps; checkpoint at step 7,500, chosen on validation knockdowns |

The small size, conditioning dropout and short training all limit memorisation: larger networks and longer
runs fit the training knockdowns and did worse on unseen ones.

### Prediction

To predict a knockdown, we start from real control cells and follow the velocity from $t = 0$ to $t = 1$
with 20 midpoint steps ([src/pertflow/flow.py](src/pertflow/flow.py)). Negative expression is clipped to
zero. The flow time $t$ is not biological time: the path shows how the model moves cells, not how a real
cell changes.

### Evaluation

Every method receives the same control cells and is compared with the measured cells, up to 200 per
knockdown:

| Metric | What it measures | Better |
|---|---|---|
| `pearson_delta` | Correlation between the predicted and measured average change, over all 2,000 genes | Higher |
| `pearson_delta_de` | The same, over the 20 genes that change most | Higher |
| `mse_de` | Squared error of the predicted average, on the 20 genes that change most | Lower |
| `energy_distance` | Distance between the predicted and measured cell populations, in PCA space | Lower |

The baselines are no change, the mean shift over training knockdowns, and ridge regression on STRING or
ESM2. Intervals are 95% bootstrap intervals over knockdowns, paired by knockdown.

### What did not work

The original design, a larger transformer with one token per gene conditioned on ESM2, did not beat ridge
in three GPU runs. [docs/experiments.md](docs/experiments.md) lists everything that was tried.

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
the environment variables `PERTFLOW_DATA`, `PERTFLOW_RUN` and `PERTFLOW_EMB` point it elsewhere. Run
outputs are not in the repository; the commands above regenerate them. The embedding comparisons in
section 6 also need `runs/embeddings` and `runs/embeddings_leak_lcc`, whose commands are in the
notebook cells that read them.

Preprocessing loads the full matrix into memory: give it about 32 GB of RAM.

## GPU runs on AWS

The final model needs no GPU. The gene-token runs and ESM2 embedding used one L40S (`g6e.xlarge`).
The script uses your default AWS CLI profile; set `AWS_PROFILE` to use another:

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
docs/           experiments.md (every run and its verdict), figures/
```

## References

1. Minikel et al. Refining the impact of genetic evidence on clinical success. *Nature* 629, 624–629
   (2024). [doi:10.1038/s41586-024-07316-0](https://doi.org/10.1038/s41586-024-07316-0)
2. Replogle et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq.
   *Cell* 185, 2559–2575 (2022).
   [doi:10.1016/j.cell.2022.05.013](https://doi.org/10.1016/j.cell.2022.05.013)
3. Ahlmann-Eltze, Huber and Anders. Deep-learning-based gene perturbation effect prediction does not yet
   outperform simple linear baselines. *Nature Methods* (2025).
   [doi:10.1038/s41592-025-02772-6](https://doi.org/10.1038/s41592-025-02772-6)
