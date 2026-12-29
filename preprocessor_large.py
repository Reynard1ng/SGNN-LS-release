import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.utils import add_remaining_self_loops, to_undirected
from torch_sparse import SparseTensor
from utils import load_sparse_cache


def load_dataset(root):
    # OGB's PyG cache contains Data instances as well as tensors.
    scope = nullcontext()
    if hasattr(torch.serialization, "safe_globals"):
        import numpy as np
        from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage
        # OGB stores num_nodes as a NumPy integer in its binary datasets.
        scope = torch.serialization.safe_globals([
            Data, DataEdgeAttr, DataTensorAttr, GlobalStorage,
            np.core.multiarray.scalar, np.dtype, type(np.dtype(np.int64)), type(np.dtype(np.int32)),
        ])
    with scope:
        return PygNodePropPredDataset(name="ogbn-papers100M", root=str(root))


def cache_dir(root):
    return Path(root) / "ogbn_papers100M" / "processed"


def preprocess(data, root):
    out = cache_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    n = int(data.num_nodes)
    edges, _ = add_remaining_self_loops(data.edge_index, num_nodes=n)
    edges = to_undirected(edges, num_nodes=n)
    torch.save(edges, out / "su_edge_index.pt")

    # Keep the sorted graph in CSR, without a second copy of the COO rows.
    row, col = edges
    counts = torch.bincount(row, minlength=n)
    ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    adj = SparseTensor(rowptr=ptr, col=col.clone(), sparse_sizes=(n, n), is_sorted=True)
    torch.save(adj, out / "su_SparseTensor.pt")
    degree = counts.float()
    inv = degree.rsqrt()
    torch.save(degree, out / "su_deg.pt")
    torch.save(inv, out / "su_deg_is.pt")
    norm = adj.set_value(inv[row] * inv[col], layout="coo")
    torch.save(norm, out / "su_SparseTensorNorm.pt")


def load_graph(root):
    folder = cache_dir(root)
    adj = load_sparse_cache(folder / "su_SparseTensor.pt")
    if not isinstance(adj, SparseTensor):
        raise ValueError(f"Rebuild the graph with python preprocessor_large.py --root {root}")
    return adj, torch.load(folder / "su_deg.pt"), torch.load(folder / "su_deg_is.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data")
    args = parser.parse_args()
    preprocess(load_dataset(args.root)[0], args.root)
