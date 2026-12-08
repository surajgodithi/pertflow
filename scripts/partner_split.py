"""Split a flow run's scores by whether each knockdown has a CORUM complex partner among the training
knockdowns, the same rule as notebook section 6 (`partner_in_train`), and score the hybrid that uses the
flow for knockdowns with a partner and ridge for the rest.

Reads <run_dir>/eval_<split>_<step>/per_pert.csv (written by evaluate.py) and prints, per step and per
metric, flow - ridge on each half and for the hybrid, with 95% bootstrap intervals over knockdowns.
CORUM must be at data/raw/corum/corum_human.txt (the notebook downloads it there).

    python scripts/partner_split.py runs/small_10k --steps 5000 7500 10000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run_dir")
parser.add_argument("--steps", nargs="+", required=True)
parser.add_argument("--split", default="val")
parser.add_argument("--data-dir", default="data/processed/replogle_k562")
parser.add_argument("--corum", default="data/raw/corum/corum_human.txt")
args = parser.parse_args()

METRICS = ["pearson_delta", "pearson_delta_de", "mse_de", "energy_distance"]
meta = json.loads((Path(args.data_dir) / "meta.json").read_text())
perts, split = np.array(meta["perts"]), np.array(meta["split"])
index = {gene: i for i, gene in enumerate(perts)}
partners = np.zeros((len(perts), len(perts)), dtype=bool)
corum = pd.read_csv(args.corum, sep="\t", usecols=["subunits_gene_name"])
for subunits in corum["subunits_gene_name"].dropna().str.split(";"):
    members = sorted({index[g] for g in subunits if g in index})
    partners[np.ix_(members, members)] = True
np.fill_diagonal(partners, False)
partner_in_train = dict(zip(perts, partners[:, split == "train"].any(1)))
rng = np.random.default_rng(0)


def interval(diff: np.ndarray) -> str:
    boot = diff[rng.integers(0, len(diff), (10_000, len(diff)))].mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return f"{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{'*' if lo > 0 or hi < 0 else ''}"


for step in args.steps:
    table = pd.read_csv(Path(args.run_dir) / f"eval_{args.split}_{step}" / "per_pert.csv")
    ridge = table[table.method == "ridge"].set_index("pert")[METRICS]
    flow = table[table.method == "flow"].set_index("pert")[METRICS].reindex(ridge.index)
    has = ridge.index.map(partner_in_train).to_numpy(bool)
    hybrid = flow.where(pd.DataFrame(np.repeat(has[:, None], len(METRICS), 1), index=flow.index, columns=METRICS), ridge)
    print(f"== {args.run_dir} step {step}: {has.sum()} knockdowns with a partner in training, {(~has).sum()} without")
    print(f"   flow - ridge, 95% interval; * = excludes zero")
    for m in METRICS:
        d = (flow[m] - ridge[m]).to_numpy()
        print(f"   {m:17s} partner {interval(d[has])}   no partner {interval(d[~has])}   "
              f"hybrid (all) {interval((hybrid[m] - ridge[m]).to_numpy())}")
