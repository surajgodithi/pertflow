#!/usr/bin/env bash
# Replogle et al. 2022, K562 CRISPRi screen of essential genes, as harmonised by scPerturb (1.55 GB).
set -euo pipefail
mkdir -p data/raw
curl -L --fail -o data/raw/ReplogleWeissman2022_K562_essential.h5ad \
  "https://zenodo.org/records/7041849/files/ReplogleWeissman2022_K562_essential.h5ad?download=1"
