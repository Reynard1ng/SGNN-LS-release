from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn import Linear, ModuleList
from torch_geometric.nn.conv import MessagePassing
from torch_sparse import SparseTensor, matmul

from PPRGo_sup import MixedLinear, MixedDropout
from utils import load_sparse_cache


#only for message passing
class passing(MessagePassing):
    def __init__(self):
        super().__init__(aggr='add')
    
    def forward(self, x, edge_index = None, edge_weight = None, adj_t = None):
        if adj_t is not None:
            return self.propagate(edge_index=adj_t, x=x)
        else:    
            return self.propagate(edge_index=edge_index, x=x, edge_weight=edge_weight)
    
    def message(self, x_j, edge_weight):
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j

    def message_and_aggregate(self, adj_t, x):
        return matmul(adj_t, x, reduce=self.aggr)
#only for message passing

class LSAPPNPL_mag(torch.nn.Module):
    def __init__(self, data, args):
        super(LSAPPNPL_mag, self).__init__()
        self.num_features = data['attr'].size(1)
        self.hidden = args.hidden
        self.dropout = args.dropout
        self.dprate = args.dprate
        self.K = args.K
        self.nlayer = args.nlayer
        self.ec = args.ec
        
        self.lins = ModuleList()
        self.lins.append(MixedLinear(self.num_features, self.hidden))
        self.lins.append(Linear(self.hidden, self.hidden))
        self.lins.append(Linear(self.hidden, 8))
        self.sparsedp = MixedDropout(self.dropout)
        
        tmptensor = args.alpha * ((1-args.alpha) ** torch.arange(0, args.K+1))
        tmptensor[-1] = (1-args.alpha) ** args.K
        # tmptensor = torch.ones(args.K+1)
        tmptensor = tmptensor.repeat(1, 1)
        self.register_buffer('att', tmptensor)

        # rws settings 
        self.rws = args.rws
        self.device = torch.device('cuda:'+str(args.device) if torch.cuda.is_available() else 'cpu')
        self.host = torch.device('cpu')

        root = Path(args.root) / "MAG-scholar" / "processed"
        self.adj = load_sparse_cache(root / "mc_SparseTensor.pt")
        self.degree = torch.load(root / "mc_deg.pt", map_location="cpu").float()
        self.deg_inv_sqrt = torch.load(root / "mc_deg_is.pt", map_location="cpu").float()
        self.passer = passing()
        self.move()
        self.reset_parameters()
        
    def reset_parameters(self):
        for i in range(3):
            self.lins[i].reset_parameters()
    
    def move(self):
        self.passer = self.passer.to(self.device)
        self.degree = self.degree.to(self.device)
        self.deg_inv_sqrt = self.deg_inv_sqrt.to(self.device)
        self.adj = self.adj.to(self.device)

    def spar_samp(self, batch, hop):
        dsum = self.degree[batch].sum()
        num_edges = self.rws * batch.size()[0]
        samp_head_idx = torch.multinomial(self.degree[batch], num_edges, replacement = True)
        samp_head = batch[samp_head_idx]
        samp_end = self.adj.random_walk(samp_head, hop)[:, -1]
        val = self.deg_inv_sqrt[samp_head] * self.deg_inv_sqrt[samp_end] * dsum / num_edges
        return samp_head_idx, samp_end, val
        
    def Lin_dev_dev(self, id, x, dropout):
        if id == 0:
            return self.lins[id](self.sparsedp(x))
        else:
            return self.lins[id](F.dropout(x, p = dropout, training=self.training))
    
    def forward(self, x, batch):
        aggx = self.Lin_dev_dev(0, x[batch], self.dropout)
        aggx = F.relu(aggx)
        aggx = self.Lin_dev_dev(1, aggx, self.dropout) * self.att[0, 0]
        
        for i in range(1, self.K + 1):
            heads, ends, weight = self.spar_samp(batch, i)
            tmp = self.Lin_dev_dev(0, x[ends], self.dropout)
            tmp = F.relu(tmp)
            tmp = self.Lin_dev_dev(1, tmp, self.dropout)
            propMat = SparseTensor(
                row = heads,
                col = torch.arange(0, ends.size()[0], device = self.device),
                value = weight,
                sparse_sizes = (batch.size()[0], ends.size()[0])
            ).coalesce()
            aggx += self.att[0, i] * self.passer(tmp, adj_t = propMat)
        x = F.relu(aggx)
        x = self.Lin_dev_dev(2, x, 0.0)
        return F.log_softmax(x, dim=1)
