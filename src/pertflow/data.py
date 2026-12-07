"""Turn a Perturb-seq AnnData file into dense arrays, and serve paired training batches.

A processed directory holds:
    X.npy            float16 (cells, genes)  log-normalised expression of the selected genes
    pca.npy          float32 (cells, n_pcs)  PCA coordinates, used for OT pairing and energy distance
    cell_pert.npy    int32   (cells,)        index into meta["perts"], -1 for control cells
    target_expr.npy  float32 (cells,)        each cell's expression of its own target gene, over all
                                             measured genes (NaN for controls or unmeasured targets)
    pca_model.npz                            PCA mean, components, explained variance ratio
    obs.csv                                  per-cell label and QC columns for exploration
    meta.json                                genes, perturbations, splits and summary statistics
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

CONTROL_LABELS = {"control", "non-targeting", "non_targeting", "ctrl", "nontargeting"}
PERT_COLUMNS = ["perturbation", "gene", "target_gene", "gene_target", "guide_target", "condition"]
SYMBOL_COLUMNS = ["gene_symbols", "gene_symbol", "gene_name", "gene_names", "symbol"]
QC_COLUMNS = ["gem_group", "UMI_count", "ncounts", "ngenes", "percent_mito", "total_counts", "n_genes_by_counts"]


def preprocess(
    h5ad_path: str | Path,
    out_dir: str | Path,
    *,
    n_genes: int = 2000,
    n_pcs: int = 50,
    min_cells: int = 50,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 0,
    pert_col: str | None = None,
    control_label: str | None = None,
    max_pca_fit_cells: int = 100_000,
    hvg_cells: int = 50_000,
    block: int = 12_130,
) -> dict:
    """Read the matrix in row blocks rather than whole. The Replogle K562 file stores X densely,
    so loading it in one piece needs 10.6 GB and filtering it needs that again; streaming keeps
    peak memory near `block` x genes plus the selected-gene matrix that is being built."""
    import anndata as ad
    import h5py
    from sklearn.decomposition import PCA

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    backed = ad.read_h5ad(h5ad_path, backed="r")
    obs = backed.obs.copy()
    gene_names = _symbol_names(backed.var)
    backed.file.close()

    pert_col = pert_col or _guess_pert_col(obs)
    labels_all = obs[pert_col].astype(str).to_numpy()
    control_label = control_label or _guess_control_label(labels_all)
    print(f"{len(obs)} cells, {len(gene_names)} genes; perturbation column '{pert_col}', control '{control_label}'")

    keep = _single_perturbation_mask(obs, labels_all, control_label)
    counts = pd.Series(labels_all[keep]).value_counts()
    enough = set(counts[counts >= min_cells].index) | {control_label}
    keep &= np.isin(labels_all, list(enough))
    labels = labels_all[keep]
    obs = obs.loc[keep]
    print(f"kept {keep.sum()} of {len(keep)} cells after dropping combinations, missing labels "
          f"and perturbations with < {min_cells} cells")

    perts = sorted(set(labels) - {control_label})
    pert_index = {p: i for i, p in enumerate(perts)}
    cell_pert = np.array([pert_index.get(l, -1) for l in labels], dtype=np.int32)

    gene_pos = {g: i for i, g in enumerate(gene_names)}
    target_col = np.array([gene_pos.get(p, -1) for p in perts])
    cell_target_col = np.where(cell_pert >= 0, target_col[np.maximum(cell_pert, 0)], -1)

    order = rng.permutation(len(perts))
    n_test, n_val = round(test_frac * len(perts)), round(val_frac * len(perts))
    split = np.array(["train"] * len(perts), dtype=object)
    split[order[:n_test]] = "test"
    split[order[n_test : n_test + n_val]] = "val"
    train_ids = np.where(split == "train")[0]

    # Genes are chosen from control and training cells only, like the PCA, so nothing about
    # held-out knockdowns leaks into the representation.
    fit_cells = keep.copy()
    fit_cells[keep] = (cell_pert == -1) | np.isin(cell_pert, train_ids)

    with h5py.File(h5ad_path, "r") as f:
        X_ds = f["X"]
        if X_ds.shape[1] != len(gene_names):
            raise ValueError(f"X has {X_ds.shape[1]} columns but var has {len(gene_names)} gene names")
        normalise = _looks_like_counts(X_ds[:200])
        print(f"X is {X_ds.shape[0]} x {X_ds.shape[1]} {X_ds.dtype}, "
              f"{'raw counts: normalising to 1e4 and taking log1p' if normalise else 'already normalised'}")
        hvg = _select_hvg(X_ds, fit_cells, gene_names, n_genes, hvg_cells, normalise)
        genes = [gene_names[i] for i in hvg]
        X, target_expr, measured_ctrl_mean = _stream_blocks(
            X_ds, keep, hvg, cell_target_col, cell_pert, normalise, block)

    target_ctrl_mean = {perts[i]: float(measured_ctrl_mean[c]) for i, c in enumerate(target_col) if c >= 0}

    fit_rows = np.where((cell_pert == -1) | np.isin(cell_pert, train_ids))[0]
    if len(fit_rows) > max_pca_fit_cells:
        fit_rows = np.sort(rng.choice(fit_rows, max_pca_fit_cells, replace=False))
    pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=seed).fit(X[fit_rows])
    Z = pca.transform(X).astype(np.float32)

    ctrl_mean = X[cell_pert == -1].mean(0)
    grouped = np.argsort(cell_pert, kind="stable")
    sorted_ids = cell_pert[grouped]
    ids = np.arange(len(perts))
    starts = np.searchsorted(sorted_ids, ids, "left")
    ends = np.searchsorted(sorted_ids, ids, "right")
    n_cells, effect = [], []
    for s, e in zip(starts, ends):
        rows = grouped[s:e]
        n_cells.append(len(rows))
        effect.append(float(np.linalg.norm(X[rows].mean(0) - ctrl_mean)))

    gene_index = {g: i for i, g in enumerate(genes)}
    meta = {
        "genes": genes,
        "perts": perts,
        "split": split.tolist(),
        "n_cells": n_cells,
        "effect": effect,
        "target_gene_idx": [gene_index.get(p, -1) for p in perts],
        "target_ctrl_mean": [target_ctrl_mean.get(p) for p in perts],
        "control_label": control_label,
        "pert_col": pert_col,
        "n_control": int((cell_pert == -1).sum()),
        "params": {
            "source": str(h5ad_path), "n_genes": n_genes, "n_pcs": n_pcs, "min_cells": min_cells,
            "val_frac": val_frac, "test_frac": test_frac, "seed": seed,
        },
    }

    np.save(out / "X.npy", X.astype(np.float16))
    np.save(out / "pca.npy", Z)
    np.save(out / "cell_pert.npy", cell_pert)
    np.save(out / "target_expr.npy", target_expr)
    np.savez(out / "pca_model.npz", mean=pca.mean_.astype(np.float32),
             components=pca.components_.astype(np.float32),
             explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32))
    kept_obs = obs[[c for c in QC_COLUMNS if c in obs]].copy()
    kept_obs.insert(0, "perturbation", labels)
    kept_obs.to_csv(out / "obs.csv")
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"wrote {out}: {X.shape[0]} cells x {X.shape[1]} genes, {len(perts)} perturbations "
          f"({(split == 'train').sum()} train / {(split == 'val').sum()} val / {(split == 'test').sum()} test)")
    return meta


def _select_hvg(X_ds, keep: np.ndarray, gene_names: np.ndarray, n_genes: int, hvg_cells: int,
                normalise: bool) -> np.ndarray:
    """Choose highly variable genes from a contiguous run of the cells `keep` marks. The file's cells are
    shuffled with respect to perturbation, so a contiguous run is representative, and it avoids
    the scattered reads a random sample would force on a gzip-chunked dataset."""
    import anndata as ad
    import scanpy as sc

    wanted = min(hvg_cells, int(keep.sum()))
    end = int(np.searchsorted(np.cumsum(keep), wanted) + 1)
    sample = X_ds[:end][keep[:end]].astype(np.float32)
    sub = ad.AnnData(sample, var=pd.DataFrame(index=pd.Index(gene_names)))
    if normalise:
        sc.pp.normalize_total(sub, target_sum=1e4)
        sc.pp.log1p(sub)
    sc.pp.highly_variable_genes(sub, n_top_genes=n_genes, flavor="seurat")
    hvg = np.where(sub.var["highly_variable"].to_numpy())[0]
    print(f"selected {len(hvg)} highly variable genes from a sample of {sample.shape[0]} cells")
    return hvg


def _stream_blocks(X_ds, keep: np.ndarray, hvg: np.ndarray, cell_target_col: np.ndarray,
                   cell_pert: np.ndarray, normalise: bool, block: int):
    """One pass over the file: build the selected-gene matrix, each cell's own target-gene
    expression over all measured genes, and the control mean over all measured genes."""
    n_keep = int(keep.sum())
    X = np.empty((n_keep, len(hvg)), dtype=np.float32)
    target_expr = np.full(n_keep, np.nan, dtype=np.float32)
    control_sum = np.zeros(X_ds.shape[1], dtype=np.float64)
    n_control = written = 0

    for start in range(0, X_ds.shape[0], block):
        mask = keep[start : start + block]
        if not mask.any():
            continue
        chunk = X_ds[start : start + block][mask].astype(np.float32)
        if normalise:
            total = chunk.sum(1, keepdims=True)
            chunk /= np.where(total > 0, total, 1)
            chunk *= 1e4
            np.log1p(chunk, out=chunk)
        rows = slice(written, written + len(chunk))
        X[rows] = chunk[:, hvg]
        cols = cell_target_col[rows]
        measured = np.where(cols >= 0)[0]
        if len(measured):
            target_expr[written + measured] = chunk[measured, cols[measured]]
        is_control = cell_pert[rows] < 0
        if is_control.any():
            control_sum += chunk[is_control].sum(0, dtype=np.float64)
            n_control += int(is_control.sum())
        written += len(chunk)
        print(f"  streamed {written}/{n_keep} cells", end="\r", flush=True)
    print()
    return X, target_expr, (control_sum / max(n_control, 1)).astype(np.float32)


def _symbol_names(var: pd.DataFrame) -> np.ndarray:
    """Gene symbols, made unique, preferring a symbol column when the index holds Ensembl ids."""
    names = var.index.astype(str).to_numpy()
    if np.mean([n.startswith("ENSG") for n in names[:200]]) > 0.5:
        for col in SYMBOL_COLUMNS:
            if col in var:
                names = var[col].astype(str).to_numpy()
                break
    seen: dict[str, int] = {}
    out = []
    for name in names:
        if name in seen:
            seen[name] += 1
            out.append(f"{name}-{seen[name]}")
        else:
            seen[name] = 0
            out.append(name)
    return np.array(out)


def _guess_pert_col(obs: pd.DataFrame) -> str:
    for col in PERT_COLUMNS:
        if col in obs:
            return col
    raise ValueError(f"no perturbation column found among {PERT_COLUMNS}; pass --pert-col. Columns: {list(obs)}")


def _guess_control_label(labels: np.ndarray) -> str:
    for label in pd.unique(labels):
        if label.lower() in CONTROL_LABELS:
            return label
    raise ValueError("no control label found; pass --control-label")


def _single_perturbation_mask(obs: pd.DataFrame, labels: np.ndarray, control_label: str) -> np.ndarray:
    missing = np.isin(labels, ["nan", "None", ""])
    if "nperts" in obs:
        single = pd.to_numeric(obs["nperts"], errors="coerce").fillna(99).to_numpy() <= 1
    else:
        single = ~pd.Series(labels).str.contains(r"[+_|]", regex=True).to_numpy() | (labels == control_label)
    return single & ~missing


def _looks_like_counts(block) -> bool:
    values = np.asarray(block).ravel()
    return values.size > 0 and np.allclose(values, np.round(values)) and values.max() > 20


class ProcessedData:
    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.X = np.load(self.dir / "X.npy", mmap_mode="r")
        self.pca = np.load(self.dir / "pca.npy")
        self.cell_pert = np.load(self.dir / "cell_pert.npy")
        pca_model = np.load(self.dir / "pca_model.npz")
        self.pca_mean = pca_model["mean"]
        self.pca_components = pca_model["components"]
        self.pca_variance_ratio = pca_model["explained_variance_ratio"]
        self.genes: list[str] = self.meta["genes"]
        self.perts: list[str] = self.meta["perts"]
        self.split = np.array(self.meta["split"])
        self.target_gene_idx = np.array(self.meta["target_gene_idx"])

        order = np.argsort(self.cell_pert, kind="stable")
        sorted_ids = self.cell_pert[order]
        ids = np.arange(-1, len(self.perts))
        starts = np.searchsorted(sorted_ids, ids, side="left")
        ends = np.searchsorted(sorted_ids, ids, side="right")
        self._cells = {int(i): order[s:e] for i, s, e in zip(ids, starts, ends)}
        self._control_mean = None

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def control_cells(self) -> np.ndarray:
        return self._cells[-1]

    @property
    def control_mean(self) -> np.ndarray:
        if self._control_mean is None:
            self._control_mean = self.expression(self.control_cells).mean(0)
        return self._control_mean

    def cells_of(self, pert: int) -> np.ndarray:
        return self._cells[int(pert)]

    def perts_in(self, split: str) -> np.ndarray:
        return np.where(self.split == split)[0]

    def expression(self, rows: np.ndarray) -> np.ndarray:
        """Rows of X as float32, in the order given."""
        rows = np.asarray(rows)
        order = np.argsort(rows)
        out = np.empty((len(rows), self.n_genes), dtype=np.float32)
        out[order] = self.X[rows[order]]
        return out

    def mean_delta(self, pert: int) -> np.ndarray:
        return self.expression(self.cells_of(pert)).mean(0) - self.control_mean

    def project(self, X: np.ndarray) -> np.ndarray:
        return (X - self.pca_mean) @ self.pca_components.T


def load_pert_embeddings(path: str | Path, perts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings aligned to `perts`; genes the file lacks get a zero row and found=False."""
    f = np.load(path, allow_pickle=True)
    index = {str(n): i for i, n in enumerate(f["names"])}
    emb = np.zeros((len(perts), f["emb"].shape[1]), dtype=np.float32)
    found = np.zeros(len(perts), dtype=bool)
    for i, p in enumerate(perts):
        j = index.get(p)
        if j is not None and f["found"][j]:
            emb[i], found[i] = f["emb"][j], True
    return emb, found


class PairedBatchSampler:
    """Batches of `perts_per_batch` perturbations x `cells_per_pert` cells, each perturbed cell
    paired with a control cell. With ot=True the pairing inside each perturbation is the exact
    optimal assignment under squared distance in PCA space; otherwise it is random.

    Holds the whole expression matrix on `device` (310k cells x 2000 genes is about 1.2 GB in fp16).
    The pairing runs on the CPU and the indices go to the GPU in one asynchronous copy, so building
    a batch never waits for the GPU to finish the previous training step.
    """

    def __init__(self, data: ProcessedData, split: str, perts_per_batch: int, cells_per_pert: int,
                 device: torch.device, ot: bool = True, seed: int = 0):
        self.n_perts, self.n_cells, self.ot, self.device = perts_per_batch, cells_per_pert, ot, device
        self.rng = np.random.default_rng(seed)
        self.perts = data.perts_in(split)
        self.pert_cells = [data.cells_of(p) for p in self.perts]
        self.ctrl = data.control_cells
        self.X = torch.from_numpy(np.array(data.X)).to(device)
        self.Z = data.pca
        self.target = torch.as_tensor(data.target_gene_idx, device=device, dtype=torch.long)

    def __call__(self):
        P, n = self.n_perts, self.n_cells
        chosen = self.rng.choice(len(self.perts), P, replace=len(self.perts) < P)
        i1 = np.concatenate([self.pert_cells[c][self.rng.integers(0, len(self.pert_cells[c]), n)] for c in chosen])
        i0 = self.ctrl[self.rng.integers(0, len(self.ctrl), P * n)]
        if self.ot:
            i0 = self._ot_reorder(i0, i1)
        idx = torch.from_numpy(np.stack([i0, i1, np.repeat(self.perts[chosen], n)]).astype(np.int64))
        if self.device.type == "cuda":
            idx = idx.pin_memory()
        i0, i1, pert = idx.to(self.device, non_blocking=True)
        return self.X[i0].float(), self.X[i1].float(), pert, self.target[pert]

    def _ot_reorder(self, i0: np.ndarray, i1: np.ndarray) -> np.ndarray:
        P, n = self.n_perts, self.n_cells
        z0, z1 = self.Z[i0].reshape(P, n, -1), self.Z[i1].reshape(P, n, -1)
        out = i0.reshape(P, n).copy()
        for k in range(P):
            rows, cols = linear_sum_assignment(cdist(z0[k], z1[k], "sqeuclidean"))
            perm = np.empty(n, dtype=np.int64)
            perm[cols] = rows
            out[k] = out[k][perm]
        return out.ravel()
