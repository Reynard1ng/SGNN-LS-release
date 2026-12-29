import argparse
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from utils import mag_split, batch_generator_idx, load_sparse_cache
from PPRGo_sup import PPRGo_mag, MLP_mag
from LSGPRL_mag import LSGPRL_mag
from LSAPPNPL_mag import LSAPPNPL_mag


SPLIT_SEEDS = (983997847, 4023022221, 4019585660, 2108550661,
               1648766618, 629014539, 3212139042, 2424918363)


def RunExp(args, dataset, data, Net):
    device = torch.device('cuda:'+str(args.device) if torch.cuda.is_available() else 'cpu')
    if args.net == 'PPRGo_mag':
        model = Net(args, data['num_nodes'], data['attr'].size(1), 8, args.hidden,
                    args.nlayer, args.dropout, data['topk_idx'])
    else:
        model = Net(data, args)
    model = model.to(device)
    x = data['attr'].to(device)
    y = data['y'].to(device)
    train_idx = data['train_idx'].to(device)

    if args.net == 'LSGPRL_mag':
        optimizer = torch.optim.Adam([
            {'params': model.lins.parameters(), 'weight_decay': args.weight_decay, 'lr': args.lr},
            {'params': [model.att], 'weight_decay': args.prop_wd, 'lr': args.prop_lr}
        ])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    @torch.no_grad()
    def evaluate(indices):
        model.eval()
        correct, total_loss = 0, 0.0
        for batch in batch_generator_idx(indices, args.batchsize):
            batch = batch.to(device)
            out = model(x, batch)
            correct += out.argmax(1).eq(y[batch]).sum().item()
            total_loss += F.nll_loss(out, y[batch], reduction="sum").item()
        if not np.isfinite(total_loss):
            raise FloatingPointError("Nonfinite MAG evaluation loss")
        return correct / len(indices), total_loss / len(indices)

    best_val_acc, best_val_loss = -1.0, float('inf')
    time_run = []
    for epoch in range(args.epochs):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        out = model(x, train_idx)
        loss = F.nll_loss(out, y[train_idx])
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite MAG training loss at epoch {epoch + 1}")
        loss.backward()
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        time_run.append(time.perf_counter() - started)
        del out, loss

        val_acc, val_loss = evaluate(data['valid_idx'])
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc, best_val_loss = val_acc, val_loss
            best_epoch = epoch + 1
            theta = model.att.detach().cpu().clone() if hasattr(model, "att") else None
            with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
                test_acc, _ = evaluate(data['test_idx'])
        print(f'epoch={epoch + 1} val_acc={val_acc:.4f} val_loss={val_loss:.4f}', flush=True)

    print(f'best_epoch={best_epoch} train_seconds_per_epoch={np.mean(time_run):.4f}')
    return test_acc, best_val_acc, theta, time_run


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42, help='first training seed.')
    parser.add_argument('--epochs', type=int, default=300, help='max epochs.')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate.')
    parser.add_argument('--prop_lr', type=float, default=0.01, help='learning rate.')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='weight decay.')
    parser.add_argument('--prop_wd', type=float, default=0.0005, help='weight decay.')
    parser.add_argument('--early_stopping', type=int, default=200, help='early stopping.')
    parser.add_argument('--hidden', type=int, default=128, help='hidden units.')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout for neural networks.')
    parser.add_argument('--dprate', type=float, default=0.5, help='dprate for neural networks.')

    parser.add_argument('--train_rate', type=float, default=0.6, help='train set rate.')
    parser.add_argument('--val_rate', type=float, default=0.2, help='val set rate.')
    parser.add_argument('--nlayer', type=int, default=2, help='num of network layers')
    parser.add_argument('--alpha', type=float, default=0.1, help='alpha for APPN.')

    parser.add_argument('--device', type=int, default=0, help='GPU device.')
    parser.add_argument('--runs', type=int, default=1, help='number of runs.')
    parser.add_argument('--net', type=str, choices=['PPRGo_mag', 'LSGPRL_mag', 'LSAPPNPL_mag', 'MLP_mag'], default='LSGPRL_mag')
    parser.add_argument('--eps', type=float, default=0.0001, help='eps for PPRGo')
    parser.add_argument('--topk', type=int, default=32, help='topk for PPRGo')

    parser.add_argument('--train_nodes', type=int, default=105415)
    parser.add_argument('--batchsize', type=int, default=150000)
    parser.add_argument('--rws', type=int, default=20)
    parser.add_argument('--root', type=str, default='./data', help='root dir of data')
    parser.add_argument('--tsplit', type=bool, default=False, help='training set splitted only')
    parser.add_argument('--K', type=int, default=2, help='propagation steps.')
    parser.add_argument('--q', type=int, default=0, help='The constant for ChebBase.')
    parser.add_argument('--ec', type=float, default=1.0, help='Constant of Edge Generating')

    args = parser.parse_args()
    if not 1 <= args.runs <= len(SPLIT_SEEDS):
        parser.error(f'--runs must be between 1 and {len(SPLIT_SEEDS)}')
    if min(args.epochs, args.train_nodes, args.batchsize, args.rws) <= 0:
        parser.error('epochs, train_nodes, batchsize and rws must be positive')
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)

    Net = {'LSGPRL_mag': LSGPRL_mag, 'LSAPPNPL_mag': LSAPPNPL_mag,
           'MLP_mag': MLP_mag, 'PPRGo_mag': PPRGo_mag}[args.net]
    root = Path(args.root) / 'MAG-scholar'
    cache = root / 'processed'
    data = {'attr': load_sparse_cache(cache / 'mc_attr.pt'),
            'y': torch.load(cache / 'mc_y.pt', map_location='cpu').long().flatten()}
    n = data['num_nodes'] = data['attr'].size(0)
    if data['y'].numel() != n or 2 * args.train_nodes >= n:
        parser.error('check feature and label counts and --train_nodes')

    if args.net == 'PPRGo_mag':
        from PPR_calc import topk_ppr_matrix
        from preprocessor_mag import read_csr
        from torch_sparse import SparseTensor

        with np.load(root / 'mag_coarse.npz') as archive:
            adj = read_csr(archive, 'adj')
        started = time.perf_counter()
        topk = topk_ppr_matrix(adj, args.alpha, args.eps, np.arange(n), args.topk, normalization='sym')
        data['topk_idx'] = SparseTensor.from_scipy(topk)
        print("Precomputation time:", time.perf_counter() - started)
        del adj, topk

    results = []
    time_results = []
    for run, split_seed in enumerate(SPLIT_SEEDS[:args.runs]):
        indices = mag_split(split_seed, n, args.train_nodes, n_val=args.train_nodes)
        for key, ids in zip(('train_idx', 'valid_idx', 'test_idx'), indices):
            data[key] = torch.from_numpy(ids).long()
        seed = args.seed + run
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        test_acc, val_acc, theta_0, time_run = RunExp(args, None, data, Net)
        print(f'run={run + 1} seed={seed} split_seed={split_seed} val_acc={val_acc:.6f} test_acc={test_acc:.6f}')
        results.append(test_acc * 100)
        time_results.extend(time_run)

    std = np.std(results, ddof=1) if args.runs > 1 else 0.0
    print(f'{args.net} runs={args.runs} test_acc_mean={np.mean(results):.4f}% '
          f'test_acc_std={std:.4f}% train_seconds_per_epoch={np.mean(time_results):.4f}')
