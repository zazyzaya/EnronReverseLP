import copy 
from types import SimpleNamespace

import numpy as np 
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import torch 
from torch.optim import Adam 
from torch_geometric.data import Data 

from models.tgcn import TGCN, WEEK


OVERPRICED = 118    # Week where Fortune article calls Enron overpriced
RESIGNATION = 141   # Week at which Skilling resigns. 
BANKRUPT = 157      # Week they file for bankruptcy 
END = 160           # End of 2001, emails thin out. Almost everyone gone. 

VAL_FRAC = 0.05

def load_dataset(device, fname='data/enron_graph.pt'): 
    g = torch.load(fname, weights_only=False)
    g = g.to(device)
    
    x = torch.eye(g.num_nodes, device=device)
    windows = g.ts // WEEK 
    pre_mask = windows < OVERPRICED 
    te_mask = torch.logical_and(~pre_mask, windows < END)

    # Hold out a random 5% of pre-article edges for early stopping. They're never
    # in the graph the model embeds during training
    va_mask = pre_mask & (torch.rand(pre_mask.size(0), device=device) < VAL_FRAC)
    tr_mask = pre_mask & ~va_mask

    tr = Data(x=x, edge_index=g.edge_index[:, tr_mask], ts=g.ts[tr_mask])
    va = Data(x=x, edge_index=g.edge_index[:, va_mask], ts=g.ts[va_mask])

    # Test continues the GRU from the full pre-article history (train + val edges)
    te = Data(
        x=x, 
        edge_index=g.edge_index[:, te_mask], ts=g.ts[te_mask], 
        hist_ei=g.edge_index[:, pre_mask], hist_ts=g.ts[pre_mask], 
        node_names = g.node_names
    )
    return tr, va, te

def metrics(pos, neg): 
    y = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)]).cpu().numpy()
    p = torch.cat([pos, neg]).cpu().numpy()
    pr,re,thresh = precision_recall_curve(y,p)

    # Cheating to do this on test data, but 
    f1_scores = np.divide(
        2 * pr * re, 
        pr + re, 
        out=np.zeros_like(pr), 
        where=(pr + re) != 0
    )

    # Note: precision_recall_curve returns one extra element for precision/recall at threshold=1
    best_threshold = thresh[np.argmax(f1_scores[:-1])]

    return {
        'AP': average_precision_score(y, p), 
        'AUC': roc_auc_score(y, p),
        'best_cutoff': best_threshold, 
        'curves': (pr,re,thresh)
    }

def train(model, tr, va, hyperparams): 
    opt = Adam(model.parameters(), lr=hyperparams.lr)

    best_ap, best_state = -1, None
    history = []
    no_progress = 0 
    epoch = 0
    while no_progress < hyperparams.patience: 
        opt.zero_grad()
        z, _, start = model.embed(tr.x, tr.edge_index, tr.ts)

        # Validate with this epoch's embeddings (no second GNN pass). These are the
        # weights before this epoch's step, so that's the state we save
        with torch.no_grad(): 
            result = metrics(*model.score(z, start, va.edge_index, va.ts))
            auc = result['AUC']
            ap = result['AP']
        if ap > best_ap: 
            best_ap, best_state = ap, copy.deepcopy(model.state_dict())
            no_progress = 0
        else: 
            no_progress += 1

        loss = model.loss(*model.score(z, start, tr.edge_index, tr.ts, neg=hyperparams.neg_ratio))
        loss.backward()
        opt.step()

        history.append({'epoch': epoch, 'loss': loss.item(), 'ap': ap, 'auc': auc})
        print(f"[{epoch}] loss {loss.item():.4f}  val AP {ap:.4f}  AUC {auc:.4f}")
        epoch += 1

    model.load_state_dict(best_state)
    return history

@torch.no_grad()
def test(model, te): 
    _, h, _ = model.embed(te.x, te.hist_ei, te.hist_ts)
    z, _, start = model.embed(te.x, te.edge_index, te.ts, h)
    return metrics(*model.score(z, start, te.edge_index, te.ts))


if __name__ == '__main__': 
    hp = SimpleNamespace(
        lr=0.001, 
        patience=25,
        hidden=64, 
        gcn_layers=2, 
        rnn_layers=2, 
        emb_dim=32,
        device=0, 
        seed=0,
        neg_ratio=20
    )

    torch.manual_seed(hp.seed)
    tr,va,te = load_dataset(device=hp.device)
    model = TGCN(tr.x.size(0), hp.hidden, hp.gcn_layers, hp.rnn_layers, hp.emb_dim, device=hp.device)

    hist = train(model, tr,va,hp)
    model.save(f'weights/tgcn-s{hp.seed}.pt')
    print(test(model,te))