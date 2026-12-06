"""Embed every knocked-down gene of a processed dataset with the ESM2 protein language model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pertflow.embeddings import esm2_embed, fetch_sequences

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data_dir")
parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
parser.add_argument("--out", help="defaults to <data_dir>/esm2.npz")
parser.add_argument("--uniprot-cache", default="data/raw/uniprot_human_reviewed.fasta")
args = parser.parse_args()

data_dir = Path(args.data_dir)
perts = json.loads((data_dir / "meta.json").read_text())["perts"]
sequences = fetch_sequences(perts, Path(args.uniprot_cache))
print(f"found protein sequences for {len(sequences)} / {len(perts)} perturbed genes")
missing = [p for p in perts if p not in sequences]
if missing:
    print("missing:", ", ".join(missing[:30]), "..." if len(missing) > 30 else "")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
names = [p for p in perts if p in sequences]
emb = esm2_embed([sequences[p] for p in names], args.model, device)

full = np.zeros((len(perts), emb.shape[1]), dtype=np.float32)
index = {p: i for i, p in enumerate(perts)}
for name, row in zip(names, emb):
    full[index[name]] = row
found = np.array([p in sequences for p in perts])

out = Path(args.out) if args.out else data_dir / "esm2.npz"
np.savez(out, names=np.array(perts), emb=full, found=found, model=args.model)
print(f"wrote {out}: {full.shape}")
