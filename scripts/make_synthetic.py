"""Write a small fake Perturb-seq dataset shaped like the scPerturb file, for testing the pipeline.

Each knockdown has a feature vector; its effect on gene programs is a nonlinear function of those
features, so a model given the features can generalise to unseen knockdowns. The features are
written as the embedding file that train.py expects in place of ESM2 embeddings.
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out_dir", nargs="?", default="data/synthetic")
parser.add_argument("--genes", type=int, default=300)
parser.add_argument("--perts", type=int, default=60)
parser.add_argument("--controls", type=int, default=1500)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
G, P, n_programs, n_features = args.genes, args.perts, 8, 16
genes = [f"SYN{i:04d}" for i in range(G)]
perts = genes[:P]

base = rng.normal(-1.0, 1.0, G)
loadings = rng.normal(0, 1, (n_programs, G)) * (rng.random((n_programs, G)) < 0.15)
features = rng.normal(0, 1, (P, n_features))
mixing = rng.normal(0, 0.6, (n_features, n_programs))
program_effect = np.tanh(features @ mixing) * 1.5

labels, X = [], []
for p in [-1] + list(range(P)):
    n = args.controls if p < 0 else rng.integers(60, 140)
    state = rng.normal(0, 0.4, (n, n_programs))
    log_rate = base + state @ loadings
    if p >= 0:
        response = 1 + 0.5 * np.tanh(state[:, :1])  # cells respond unevenly, depending on their state
        log_rate = log_rate + response * (program_effect[p] @ loadings)
        log_rate[:, p] -= 1.5  # the knockdown silences its own target
    library = rng.lognormal(np.log(3000), 0.3, (n, 1))
    rate = np.exp(log_rate)
    X.append(rng.poisson(rate / rate.sum(1, keepdims=True) * library))
    labels += ["control" if p < 0 else perts[p]] * n

X = np.concatenate(X).astype(np.float32)
obs = pd.DataFrame({
    "perturbation": labels,
    "nperts": [0 if l == "control" else 1 for l in labels],
    "gem_group": rng.integers(1, 4, len(labels)),
    "UMI_count": X.sum(1),
}, index=[f"cell{i}" for i in range(len(labels))])

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
ad.AnnData(X, obs=obs, var=pd.DataFrame(index=genes)).write_h5ad(out / "raw.h5ad")
np.savez(out / "features.npz", names=np.array(perts),
         emb=(features + rng.normal(0, 0.1, features.shape)).astype(np.float32), found=np.ones(P, bool))
print(f"wrote {out}: {X.shape[0]} cells, {G} genes, {P} knockdowns")
