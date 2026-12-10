import gc
import torch

from models.tgcn import TGCN
from train import load_dataset


@torch.no_grad
def get_approx_adj_mats(model, g):
    # Generate the embeddings for source and destination nodes
    z, h, _ = model.embed(g.x, g.hist_ei, g.hist_ts)    
    A_counter = torch.sigmoid(model.src_net(z[-1]) @ model.dst_net(z[-1]).T).cpu()

    z, _, _ = model.embed(g.x, g.edge_index, g.ts, h)

    src_z = model.src_net(z)            # L x V x d
    dst_z = model.dst_net(z)

    # Approximate the adjacency matrices for each week
    # L x V x V
    A = torch.sigmoid(src_z @ dst_z.transpose(1,2))

    # Offset so A_hat[i] predicts A[i+1]
    return A[:-1].cpu(), A_counter


@torch.no_grad
def get_actual_adj_mats(model, g):
    ts, ei = g.ts, g.edge_index
    windows = ts // model.window_size
    windows = windows - windows.min()

    V = g.x.size(0)
    A = torch.zeros(windows.max().item() + 1, V, V, device=model.device)
    A[windows, ei[0], ei[1]] = 1        # L x V x V, binary

    # Offset so A_hat[i] predicts A[i+1]
    return A.cpu()

@torch.no_grad
def get_data_for_analysis():
    model = TGCN.load('../weights/tgcn-s0.pt')
    _, _, g = load_dataset(0, fname='../data/enron_graph.pt')
    try:
        A_hat, A_counter = get_approx_adj_mats(model, g)
        A = get_actual_adj_mats(model, g)
        ts = g.ts[1:].cpu()
        names = g.node_names
    finally:
        # Being very careful to free all of the memory bc this is called from
        # an ipynotebook so this function tends to get called more than once
        # during debugging etc.
        del model, g
        gc.collect()
        torch.cuda.empty_cache()

    return A_hat, A_counter, A, ts, names