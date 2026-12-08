"""Embed every knocked-down gene by its place in the STRING protein interaction network.

Takes the STRING v12 human network at a combined-score cutoff and uses the leading eigenvectors of
its symmetrically normalised adjacency as each protein's coordinates: genes that interact, or share
partners, get similar rows. Writes the same format as embed_genes.py, so it can stand in for ESM2.

Download first (into data/raw/string/):
    https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz
    https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz
    https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz

--drop-channels rebuilds the combined score without some evidence channels (e.g. textmining, which
mines papers published after the screen). It reads protein.links.detailed instead of protein.links.
--version 11.0 uses the 2019 release, from https://stringdb-static.org/download/ with the same paths.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data_dir")
parser.add_argument("--string-dir", default="data/raw/string")
parser.add_argument("--min-score", type=int, default=400, help="STRING combined score cutoff (400 = medium)")
parser.add_argument("--dim", type=int, default=128)
parser.add_argument("--version", default="12.0", help="STRING release: 12.0 (2023) or 11.0 (2019)")
parser.add_argument("--drop-channels", nargs="*", default=[],
                    help="evidence channels to leave out of the combined score, e.g. textmining")
parser.add_argument("--largest-component", action="store_true",
                    help="keep only the largest connected component; small ones each take an eigenvector")
parser.add_argument("--out", help="defaults to <data_dir>/string_<min_score>_<dim>[_v11][_no-<channel>].npz")
args = parser.parse_args()

data_dir, string_dir = Path(args.data_dir), Path(args.string_dir)
perts = json.loads((data_dir / "meta.json").read_text())["perts"]

v = args.version
info = pd.read_csv(string_dir / f"9606.protein.info.v{v}.txt.gz", sep="\t", usecols=[0, 1])
info.columns = ["protein", "name"]
symbol_to_protein = dict(zip(info["name"], info["protein"]))

# Symbols STRING does not use as the preferred name: fall back to aliases that point at one protein only.
# The v11 header is space-separated while its rows are tab-separated, so name the columns ourselves.
aliases = pd.read_csv(string_dir / f"9606.protein.aliases.v{v}.txt.gz", sep="\t", skiprows=1, header=None,
                      names=["protein", "alias", "source"])
aliases = aliases.drop_duplicates(["protein", "alias"])
unique = aliases.groupby("alias")["protein"].nunique() == 1
alias_to_protein = aliases[aliases["alias"].isin(unique[unique].index)].set_index("alias")["protein"].to_dict()

detailed = string_dir / f"9606.protein.links.detailed.v{v}.txt.gz"
if args.drop_channels:
    links = pd.read_csv(detailed, sep=" ")
    channels = [c for c in links.columns[2:] if c != "combined_score"]
    unknown = set(args.drop_channels) - set(channels)
    if unknown:
        parser.error(f"unknown channels {sorted(unknown)}; choose from {channels}")
    # STRING's own combination: strip the prior from each channel, combine as independent evidence,
    # then add the prior back once.
    prior = 0.041
    without_prior = 1.0
    for c in channels:
        if c not in args.drop_channels:
            without_prior *= 1 - ((links[c] / 1000 - prior) / (1 - prior)).clip(lower=0)
    combined = 1 - without_prior
    links["combined_score"] = np.round(1000 * (combined + prior * (1 - combined))).astype(int)
else:
    plain = string_dir / f"9606.protein.links.v{v}.txt.gz"
    links = pd.read_csv(plain if plain.exists() else detailed, sep=" ")
links = links[links["combined_score"] >= args.min_score]
proteins = np.unique(np.concatenate([links["protein1"].values, links["protein2"].values]))
if args.largest_component:
    index = {p: i for i, p in enumerate(proteins)}
    graph = sp.csr_matrix((np.ones(len(links)), (links["protein1"].map(index), links["protein2"].map(index))),
                          shape=(len(proteins),) * 2)
    _, label = connected_components(graph, directed=False)
    proteins = proteins[label == np.bincount(label).argmax()]
    keep = set(proteins)
    links = links[links["protein1"].isin(keep) & links["protein2"].isin(keep)]
index = {p: i for i, p in enumerate(proteins)}
rows, cols = links["protein1"].map(index).values, links["protein2"].map(index).values
adj = sp.csr_matrix((links["combined_score"].values / 1000.0, (rows, cols)), shape=(len(proteins),) * 2)
adj = adj.maximum(adj.T)
deg = np.asarray(adj.sum(1)).ravel()
d = sp.diags(1 / np.sqrt(deg))
vals, vecs = eigsh(d @ adj @ d, k=args.dim, which="LA")
vecs = vecs[:, np.argsort(-vals)]
print(f"STRING v{v} >= {args.min_score}: {len(proteins)} proteins, {adj.nnz // 2} edges; "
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

suffix = ("" if v == "12.0" else f"_v{v.split('.')[0]}") + "".join(f"_no-{c}" for c in args.drop_channels) \
    + ("_lcc" if args.largest_component else "")
out = Path(args.out) if args.out else data_dir / f"string_{args.min_score}_{args.dim}{suffix}.npz"
dropped = f", without {', '.join(args.drop_channels)}" if args.drop_channels else ""
np.savez(out, names=np.array(perts), emb=emb, found=found,
         model=f"STRING v{v} >= {args.min_score}{dropped}, dim {args.dim}")
print(f"wrote {out}")
