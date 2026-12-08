"""Embed every knocked-down gene by its place in the STRING protein interaction network.

Takes the STRING v12 human network at a combined-score cutoff and uses the leading eigenvectors of
its symmetrically normalised adjacency as each protein's coordinates: genes that interact, or share
partners, get similar rows. Writes the same format as embed_genes.py, so it can stand in for ESM2.

Download first (into data/raw/string/):
    https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz
    https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz
    https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data_dir")
parser.add_argument("--string-dir", default="data/raw/string")
parser.add_argument("--min-score", type=int, default=400, help="STRING combined score cutoff (400 = medium)")
parser.add_argument("--dim", type=int, default=128)
parser.add_argument("--out", help="defaults to <data_dir>/string_<min_score>_<dim>.npz")
args = parser.parse_args()

data_dir, string_dir = Path(args.data_dir), Path(args.string_dir)
perts = json.loads((data_dir / "meta.json").read_text())["perts"]

info = pd.read_csv(string_dir / "9606.protein.info.v12.0.txt.gz", sep="\t", usecols=[0, 1])
info.columns = ["protein", "name"]
symbol_to_protein = dict(zip(info["name"], info["protein"]))

# Symbols STRING does not use as the preferred name: fall back to aliases that point at one protein only.
aliases = pd.read_csv(string_dir / "9606.protein.aliases.v12.0.txt.gz", sep="\t")
aliases.columns = ["protein", "alias", "source"]
aliases = aliases.drop_duplicates(["protein", "alias"])
unique = aliases.groupby("alias")["protein"].nunique() == 1
alias_to_protein = aliases[aliases["alias"].isin(unique[unique].index)].set_index("alias")["protein"].to_dict()

links = pd.read_csv(string_dir / "9606.protein.links.v12.0.txt.gz", sep=" ")
links = links[links["combined_score"] >= args.min_score]
proteins = np.unique(np.concatenate([links["protein1"].values, links["protein2"].values]))
index = {p: i for i, p in enumerate(proteins)}
rows, cols = links["protein1"].map(index).values, links["protein2"].map(index).values
adj = sp.csr_matrix((links["combined_score"].values / 1000.0, (rows, cols)), shape=(len(proteins),) * 2)
adj = adj.maximum(adj.T)
deg = np.asarray(adj.sum(1)).ravel()
d = sp.diags(1 / np.sqrt(deg))
vals, vecs = eigsh(d @ adj @ d, k=args.dim, which="LA")
vecs = vecs[:, np.argsort(-vals)]
print(f"STRING >= {args.min_score}: {len(proteins)} proteins, {adj.nnz // 2} edges; "
      f"eigenvalues {vals.max():.3f} .. {vals.min():.3f}")

emb = np.zeros((len(perts), args.dim), dtype=np.float32)
found = np.zeros(len(perts), dtype=bool)
for i, gene in enumerate(perts):
    protein = symbol_to_protein.get(gene) or alias_to_protein.get(gene)
    if protein in index:
        emb[i], found[i] = vecs[index[protein]], True
print(f"found {found.sum()} / {len(perts)} perturbed genes in the network")
missing = [p for p, f in zip(perts, found) if not f]
if missing:
    print("missing:", ", ".join(missing[:30]), "..." if len(missing) > 30 else "")

out = Path(args.out) if args.out else data_dir / f"string_{args.min_score}_{args.dim}.npz"
np.savez(out, names=np.array(perts), emb=emb, found=found, model=f"STRING v12 >= {args.min_score}, dim {args.dim}")
print(f"wrote {out}")
