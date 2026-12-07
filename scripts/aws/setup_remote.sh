#!/usr/bin/env bash
# Run on the instance after `scripts/aws/ec2.sh push`: installs the environment, downloads and
# preprocesses the data, and checks the GPU. Safe to rerun; finished steps are skipped.
set -euo pipefail
cd "$HOME/pertflow"

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv sync --python 3.11   # the laptop's version, so both resolve the same lock entries

uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.cuda.get_device_name())"

[ -f data/raw/ReplogleWeissman2022_K562_essential.h5ad ] || bash scripts/download_data.sh
[ -f data/processed/replogle_k562/meta.json ] || uv run python scripts/preprocess.py \
  data/raw/ReplogleWeissman2022_K562_essential.h5ad data/processed/replogle_k562
echo "ready: data/processed/replogle_k562"
