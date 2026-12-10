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

        self.device = device
        self.args = (in_dim, hidden_dim, gcn_layers, rnn_layers, out_dim)
        self.kwargs = {'window_size': window_size, 'device': device}

    def _get_windows(self, ts):
        windows = ts // self.window_size
        windows = windows - windows[0]
        return windows

    @classmethod
    def load(cls, fname):
        data = torch.load(fname, weights_only=True, map_location='cpu')
        device = data['kwargs']['device']

        m = cls(*data['args'], **data['kwargs'])
        m.load_state_dict(data['sd'])
        return m

    def save(self, fname):
        torch.save({
            'sd': self.state_dict(),
            'args': self.args,
            'kwargs': self.kwargs
        }, fname)

    def embed(self, x, ei, ts, h0=None):
        # Windows relative to this segment's first week
        windows = ts // self.window_size
        start = windows.min().item()
        windows = windows - start
        num_windows = windows.max().item() + 1

        # Offset nids in each window so we can process the whole graph in
        # one go. Will chunk the outputs after the GNN pass
        input_ei = ei + x.size(0)*windows
        input_x = x.repeat(num_windows, 1)

        z = self.gnn(input_x, input_ei)           # LV x d
        z = z.reshape(num_windows, x.size(0), -1) # L x V x d
        z, h = self.rnn(z, h0)

        if h0 is not None:
            # Continuing an earlier segment: its last output (the top GRU layer's
            # final state) is the embedding for the week before this one starts
            z = torch.cat([h0[-1].unsqueeze(0), z])
            start -= 1

        return z, h, start

    def score(self, z, start, ei, ts, neg=1):
        # z[i] has seen weeks up to start+i, so it predicts edges in week start+i+1
        prev = ts // self.window_size - start - 1
        mask = (prev >= 0) & (prev < z.size(0))
        prev, (src, dst) = prev[mask], ei[:, mask]

        # Only project the rows we need, not the whole L x V x d tensor
        src_z = self.src_net(z[prev, src])
        pos = (src_z * self.dst_net(z[prev, dst])).sum(-1)
        if not neg:
            return pos, None

        # Negatives: keep each positive's src and week, swap in a random dst
        neg_dst = torch.randint(0, z.size(1), (dst.size(0)*neg,), device=dst.device)
        neg = (src_z.repeat(neg,1) * self.dst_net(z[prev.repeat(neg), neg_dst])).sum(-1)
        return pos, neg

    def loss(self, pos, neg):
        preds = torch.cat([pos, neg])
        labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
        return self.opt(preds, labels)