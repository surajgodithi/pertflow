"""Normalise, select genes, split perturbations and fit PCA for a Perturb-seq .h5ad file."""

import argparse

from pertflow.data import preprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("h5ad")
parser.add_argument("out_dir")
parser.add_argument("--n-genes", type=int, default=2000)
parser.add_argument("--n-pcs", type=int, default=50)
parser.add_argument("--min-cells", type=int, default=50)
parser.add_argument("--val-frac", type=float, default=0.1)
parser.add_argument("--test-frac", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--pert-col")
parser.add_argument("--control-label")
parser.add_argument("--hvg-cells", type=int, default=50_000, help="cells sampled to choose variable genes")
parser.add_argument("--block", type=int, default=12_130, help="rows read per block; lower it for less memory")
args = parser.parse_args()

preprocess(args.h5ad, args.out_dir, n_genes=args.n_genes, n_pcs=args.n_pcs, min_cells=args.min_cells,
           val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed,
           pert_col=args.pert_col, control_label=args.control_label,
           hvg_cells=args.hvg_cells, block=args.block)
