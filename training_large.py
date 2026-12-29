import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from LSAPPNPL import LSAPPNPL
from LSGPRL import LSGPRL
from preprocessor_large import load_dataset
from utils import batch_generator_idx

def RunExp(args, dataset, data, Net):

    device = torch.device('cuda:'+str(args.device) if torch.cuda.is_available() else 'cpu')
    host = torch.device('cpu')

    def train(model, optimizer, data):
        batchStack = batch_generator_idx(data.train_split, args.batchsize)
        for i in batchStack:
            model.train()
            optimizer.zero_grad()
            out = model(data, i.to(device)).to(host)
            loss = F.nll_loss(out, data.y[i].long())
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            del out
            torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate(model, indices):
        model.eval()
        correct = 0
        for i in batch_generator_idx(indices, args.batchsize):
            out = model(data, i.to(device)).to(host)
            if not torch.isfinite(out).all().item():
                raise FloatingPointError("Nonfinite evaluation output")
            correct += out.argmax(1).eq(data.y[i].long()).sum().item()
        return correct / indices.numel()

    t_st=time.time()
    tmp_net = Net(dataset, args)
    model = tmp_net.to(device)
    print("Model construction time:", time.time()-t_st)

    if args.net in ['LSGPRL']:
        optimizer = torch.optim.Adam([
            {'params': model.lins.parameters(), 'weight_decay': args.weight_decay, 'lr': args.lr},
            {'params': model.att,               'weight_decay': args.prop_wd, 'lr': args.prop_lr}
        ])
    elif args.net in ['LSAPPNPL']:
        optimizer = torch.optim.Adam([
            {'params': model.lins.parameters(), 'weight_decay': args.weight_decay, 'lr': args.lr}
        ])   
    time_run=[]
    model.move_to_device()
    best_val_acc = -1.0
    for epoch in range(args.epochs):
        start = time.time()
        train(model, optimizer, data)
        val_acc = evaluate(model, data.valid_split)
        test_acc = evaluate(model, data.test_split)
        if val_acc > best_val_acc:
            best_val_acc, best_test_acc = val_acc, test_acc
            theta = model.att.detach().cpu().flatten().numpy().copy()
        time_run.append(time.time() - start)
        print(f"epoch {epoch + 1}: val={val_acc:.4f} test={test_acc:.4f} time={time_run[-1]:.2f}s", flush=True)

    return best_val_acc, best_test_acc, theta, time_run


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='./data')
    parser.add_argument('--seed', type=int, default=4200, help='first training seed.')
    parser.add_argument('--epochs', type=int, default=2, help='max epochs.')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate.')       
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='weight decay.')  
    parser.add_argument('--early_stopping', type=int, default=200, help='early stopping.')
    parser.add_argument('--hidden', type=int, default=64, help='hidden units.')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout for neural networks.')

    parser.add_argument('--rws', type=int, default=10, help='random walks per node')
    parser.add_argument('--batchsize', type=int, default=100000, help='nodes per batch')
    parser.add_argument('--ban0', type=bool, default=False, help='ban own embeddings')
    parser.add_argument('--sdim', type=bool, default=False, help='data dim reduction')
    

    parser.add_argument('--train_rate', type=float, default=0.6, help='train set rate.')
    parser.add_argument('--val_rate', type=float, default=0.2, help='val set rate.')
    parser.add_argument('--K', type=int, default=2, help='propagation steps.')
    parser.add_argument('--nlayer', type=int, default=1, help='num of network layers')
    parser.add_argument('--alpha', type=float, default=0.9, help='alpha for APPN.')
    parser.add_argument('--dprate', type=float, default=0.5, help='dropout for propagation layer.')

    parser.add_argument('--dataset', type=str, choices=['ogbn-papers100M'],default='ogbn-papers100M')
    parser.add_argument('--device', type=int, default=0, help='GPU device.')
    parser.add_argument('--runs', type=int, default=5, help='number of runs.')
    parser.add_argument('--net', type=str, choices=['LSGPRL', 'LSAPPNPL'], default='LSGPRL')
    parser.add_argument('--prop_lr', type=float, default=0.01, help='learning rate for propagation layer.')
    parser.add_argument('--prop_wd', type=float, default=0.0005, help='learning rate for propagation layer.')
    parser.add_argument('--Init', type=str, choices=['SGC', 'PPR', 'NPPR', 'Random', 'WS', 'Null'], default='PPR')

    parser.add_argument('--tsplit', type=bool, default=False, help='training set splitted only')
    #parser.add_argument('--osplit', type=bool, default=False, help='maintain original splits')
    #parser.add_argument('--full', type=bool, default=False, help='full-supervise')
    parser.add_argument('--q', type=int, default=0, help='The constant for ChebBase.')
    #parser.add_argument('--semi_rnd', type=bool, default=False, help='semi random splits')
    parser.add_argument('--ec', type=float, default=1.0, help='Constant of Edge Generating')
    
    args = parser.parse_args()
    if min(args.epochs, args.runs, args.batchsize, args.rws) < 1:
        parser.error("epochs, runs, batchsize and rws must be positive")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)

    Net = {"LSGPRL": LSGPRL, "LSAPPNPL": LSAPPNPL}[args.net]
    dataset = load_dataset(args.root)
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    data.y = data.y.flatten()
    data.train_split = split_idx['train']
    data.valid_split = split_idx['valid']
    data.test_split = split_idx['test']

    results = []
    for run in range(args.runs):
        seed = args.seed + run
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        val, test, theta, times = RunExp(args, dataset, data, Net)
        results.append(test)
        print(f"run {run + 1} seed={seed} val={val:.4f} test={test:.4f} epoch_time={np.mean(times):.2f}s")

    std = np.std(results, ddof=1) if args.runs > 1 else 0.0
    print(f"{args.net} {args.dataset} ({args.runs} runs) test accuracy: "
          f"{100 * np.mean(results):.2f} ± {100 * std:.2f}%")
