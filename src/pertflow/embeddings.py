"""Protein language model (ESM2) embeddings of knocked-down genes."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import requests
import torch

UNIPROT_HUMAN_REVIEWED = (
    "https://rest.uniprot.org/uniprotkb/stream?format=fasta"
    "&query=%28organism_id%3A9606%29+AND+%28reviewed%3Atrue%29"
)
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"


def fetch_sequences(genes: list[str], cache: Path) -> dict[str, str]:
    """Canonical reviewed human protein sequence for each gene symbol that UniProt knows."""
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(UNIPROT_HUMAN_REVIEWED, timeout=300)
        response.raise_for_status()
        cache.write_text(response.text)

    by_gene = {}
    for name, seq in _parse_fasta(cache.read_text()):
        match = re.search(r"\bGN=(\S+)", name)
        if match and match.group(1) not in by_gene:
            by_gene[match.group(1)] = seq

    found = {g: by_gene[g] for g in genes if g in by_gene}
    for gene in (g for g in genes if g not in found):
        seq = _search_synonym(gene)
        if seq:
            found[gene] = seq
        time.sleep(0.1)
    return found


def _search_synonym(gene: str) -> str | None:
    """Look a symbol up through UniProt's gene field, which also matches older aliases."""
    params = {"query": f"gene:{gene} AND organism_id:9606 AND reviewed:true", "format": "fasta", "size": 1}
    try:
        response = requests.get(UNIPROT_SEARCH, params=params, timeout=30)
        response.raise_for_status()
    except requests.RequestException:
        return None
    entries = list(_parse_fasta(response.text))
    return entries[0][1] if entries else None


def _parse_fasta(text: str):
    name, chunks = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(chunks)
            name, chunks = line[1:], []
        elif line:
            chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks)


@torch.no_grad()
def esm2_embed(sequences: list[str], model_name: str, device: torch.device,
               max_len: int = 1022, max_batch_tokens: int = 12_000) -> np.ndarray:
    """Mean-pooled final-layer embedding per sequence. Proteins longer than `max_len` are split
    into windows, and the windows are averaged weighted by their length."""
    from transformers import AutoTokenizer, EsmModel

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = EsmModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    chunks = [(i, seq[s : s + max_len]) for i, seq in enumerate(sequences) for s in range(0, len(seq), max_len)]
    chunks.sort(key=lambda c: len(c[1]))
    sums = np.zeros((len(sequences), model.config.hidden_size), dtype=np.float64)
    lengths = np.zeros(len(sequences))

    batch: list[tuple[int, str]] = []
    for chunk in chunks + [None]:
        if chunk is not None and (len(batch) + 1) * (len(chunk[1]) + 2) <= max_batch_tokens:
            batch.append(chunk)
            continue
        if batch:
            enc = tokenizer([c[1] for c in batch], return_tensors="pt", padding=True).to(device)
            hidden = model(**enc).last_hidden_state.float()
            seq_len = torch.tensor([len(c[1]) for c in batch], device=device)
            pos = torch.arange(hidden.shape[1], device=device)[None]
            mask = ((pos >= 1) & (pos <= seq_len[:, None])).float()[..., None]
            residue_sum = (hidden * mask).sum(1).cpu().numpy()
            for (i, s), row in zip(batch, residue_sum):
                sums[i] += row
                lengths[i] += len(s)
        batch = [chunk] if chunk is not None else []

    return (sums / lengths[:, None]).astype(np.float32)
