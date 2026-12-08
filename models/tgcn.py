import torch 
from torch import nn 

from torch_geometric.nn import GCN 
from torch.nn import GRU

WEEK = 60*60*24*7

class TGCN(nn.Module): 
    def __init__(self, in_dim, hidden_dim, gcn_layers, rnn_layers, out_dim, device='cpu', window_size=WEEK): 
        super().__init__()

        self.gnn = GCN(in_dim, hidden_dim, gcn_layers).to(device)
        self.rnn = GRU(hidden_dim, hidden_dim, num_layers=rnn_layers).to(device)

        # Want asymetric adj mat approximation, so use different embedding for 
        # src and dst. (Maybe these nets should be deeper?)
        self.src_net = nn.Linear(hidden_dim, out_dim, device=device)
        self.dst_net = nn.Linear(hidden_dim, out_dim, device=device)

        self.opt = nn.BCEWithLogitsLoss() 
        self.window_size = window_size

        self.args = (in_dim, hidden_dim, gcn_layers, rnn_layers, out_dim)
        self.kwargs = {'window_size': window_size, 'device': device}

    def _get_windows(self, ts): 
        windows = ts // self.window_size
        windows = windows - windows[0]
        return windows 

    def embed(self, x, ei, windows): 
        num_windows = windows.max() + 1

        # Offset nids in each window so we can process the whole graph in 
        # one go. Will chunk the outputs after the GNN pass 
        input_ei = ei + x.size(0)*windows 
        input_x = x.repeat(num_windows,1)

        z = self.gnn(input_x, input_ei)           # LV x d 
        z = z.reshape(num_windows, x.size(0), -1) # L x V x d 
        z,_ = self.rnn.forward(z) 

        return self.src_net(z), self.dst_net(z) 

    def forward(self, x, ei, ts): 
        windows = self._get_windows(ts)
        src_z, dst_z = self.embed(x, ei, windows)

        # z[w] has seen windows 0..w, so it predicts edges in window w+1.
        # Window 0 edges have no prior embedding to be predicted from
        mask = windows > 0
        prev = windows[mask] - 1
        src, dst = ei[:, mask]

        pos = (src_z[prev, src] * dst_z[prev, dst]).sum(-1)

        # Negatives: keep each positive's src and window, swap in a random dst
        neg_dst = torch.randint(0, x.size(0), dst.shape, device=dst.device)
        neg = (src_z[prev, src] * dst_z[prev, neg_dst]).sum(-1)

        preds = torch.cat([pos, neg])
        labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
        return self.opt(preds, labels)