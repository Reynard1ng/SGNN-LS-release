import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch_sparse import SparseTensor


def read_csr(archive, name):
    for prefix in (name + "_matrix.", name + "_", name + "_matrix_"):
        if prefix + "indptr" in archive.files:
            shape = tuple(archive[prefix + "shape"])
            parts = tuple(archive[prefix + key] for key in ("data", "indices", "indptr"))
            matrix = sp.csr_matrix(parts, shape=shape, dtype=np.float32)
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            return matrix
    raise KeyError(f"Missing {name} CSR matrix in mag_coarse.npz")


def sparse_tensor(matrix, weighted):
    matrix.sort_indices()
    return SparseTensor(
        rowptr=torch.from_numpy(matrix.indptr).long(),
        col=torch.from_numpy(matrix.indices).long(),
        value=torch.from_numpy(matrix.data) if weighted else None,
        sparse_sizes=matrix.shape,
        is_sorted=True,
    )


def prepare(root):
    directory = Path(root) / "MAG-scholar"
    output = directory / "processed"
    output.mkdir(parents=True, exist_ok=True)
    with np.load(directory / "mag_coarse.npz") as archive:
        labels = torch.from_numpy(archive["labels"]).long().flatten()
        n = labels.numel()
        attr = read_csr(archive, "attr")
        if attr.shape[0] != n or labels.min() < 0 or labels.max() >= 8:
            raise ValueError("Expected one MAG-Scholar-C class ID (0 to 7) per feature row")
        torch.save(sparse_tensor(attr, weighted=True), output / "mc_attr.pt")
        torch.save(labels, output / "mc_y.pt")
        del attr

        adj = read_csr(archive, "adj")
        if adj.shape != (n, n):
            raise ValueError("Unexpected MAG-Scholar-C adjacency shape")
        adj.data.fill(1)
        adj = adj.maximum(adj.T).tocsr()
        adj.setdiag(1)
        degree = torch.from_numpy(np.diff(adj.indptr)).float()
        torch.save(sparse_tensor(adj, weighted=False), output / "mc_SparseTensor.pt")
        torch.save(degree, output / "mc_deg.pt")
        torch.save(degree.rsqrt(), output / "mc_deg_is.pt")
        print(f"Saved {n} nodes and {adj.nnz} adjacency entries to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data")
    prepare(parser.parse_args().root)
