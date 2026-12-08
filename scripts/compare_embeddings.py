"""Score ridge on different knockdown embeddings, paired against ridge on ESM2.

Every embedding gets the same treatment: features standardised on the training knockdowns, the ridge
penalty chosen by 5-fold cross-validation over the training knockdowns only (so the validation
knockdowns pick nothing), then one fit on all of them. "a+b" concatenates two embeddings.

    python scripts/compare_embeddings.py runs/embeddings --split val \
        esm2=data/processed/replogle_k562/esm2.npz string=data/processed/replogle_k562/string_400_128.npz \
        esm2+string
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pertflow.baselines import MeanShift, RidgeOnEmbedding, cross_fitted_ridge, mean_deltas
from pertflow.data import ProcessedData, load_pert_embeddings
from pertflow.evaluation import METRICS, evaluate, paired_differences

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out_dir")
parser.add_argument("embeddings", nargs="+", help="name=path.npz, or a+b to concatenate two named ones")
parser.add_argument("--data-dir", default="data/processed/replogle_k562")
parser.add_argument("--split", default="val")
parser.add_argument("--reference", default="esm2", help="embedding the others are paired against")
parser.add_argument("--max-cells", type=int, default=200)
parser.add_argument("--allow-test", action="store_true", help="the test split is for the final report only")
args = parser.parse_args()
if args.split == "test" and not args.allow_test:
    parser.error("pick embeddings on val; pass --allow-test only for the final report")

data = ProcessedData(args.data_dir)
train, perts = data.perts_in("train"), data.perts_in(args.split)
train_deltas = mean_deltas(data, train)

embs = {}
for spec in args.embeddings:
    if "=" in spec:
        name, path = spec.split("=", 1)
        embs[name], found = load_pert_embeddings(path, data.perts)
        print(f"{name}: {embs[name].shape[1]} dims, found {found.sum()} / {len(found)}")
    else:
        embs[spec] = np.concatenate([embs[part] for part in spec.split("+")], axis=1)

predictors = {"mean_shift": MeanShift(train_deltas)}
for name, emb in embs.items():
    _, alpha = cross_fitted_ridge(emb, train, train_deltas)
    predictors[name] = RidgeOnEmbedding(emb, train, train_deltas, train, train_deltas, alphas=(alpha,))
    print(f"ridge on {name}: alpha {alpha:g} (5-fold CV on training knockdowns)")

result = evaluate(data, perts, predictors, max_cells=args.max_cells)
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
table = result.table
table.to_csv(out / f"per_pert_{args.split}.csv", index=False)

effect = np.array(data.meta["effect"])
cutoff = np.quantile(effect[perts], 0.75)
summary = pd.concat({
    "all": table.groupby("method")[METRICS].mean(),
    "strongest_quarter": table[table["effect"] >= cutoff].groupby("method")[METRICS].mean(),
}, names=["subset"])
summary.to_csv(out / f"summary_{args.split}.csv")
print(summary.round(4).to_string())

paired = paired_differences(table, reference=args.reference)
paired.to_csv(out / f"paired_{args.split}.csv", index=False)
print(f"\ndifference from ridge on {args.reference} (method - reference), 95% bootstrap interval over knockdowns")
print(paired.round(4).to_string(index=False))
