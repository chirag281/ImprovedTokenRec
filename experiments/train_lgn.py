"""LightGCN (He et al., SIGIR 2020) trained on train.txt without each user's last item, for a clean validation.

The held-out last train item is the validation target. It is used for early stopping and reporting only, so
TokenRec runs trained on these vectors (--cf_model lgnho --holdout_last) have a validation set nothing has seen.
Settings from the LightGCN paper: 64 dims, 3 layers, BPR loss with one sampled negative, Adam lr 1e-3,
L2 1e-4 on the batch's layer-0 embeddings, batch 2048, normal(0, 0.1) init.
Early stopping: held-out NDCG@20 every 5 epochs, patience 50 epochs, at most 1000 epochs.
Output: src/lgnho/lgnho-<DATA>-64.pth.tar (propagated vectors of the best epoch, TokenRec's checkpoint format)
and experiments/results/lgnho_<DATA>.json (curve, and the clean test of the selected model for reference).

Usage: CUDA_VISIBLE_DEVICES=<gpu> python train_lgn.py Beauty
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfscore  # noqa: E402

DATA = sys.argv[1]
DIM, LAYERS, LR, REG, BATCH, SEED = 64, 3, 1e-3, 1e-4, 2048, 2024
EVAL_EVERY, PATIENCE, MAX_EPOCHS = 5, 50, 1000
DISC = 1.0 / torch.log2(torch.arange(2, 22).float())
dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if dev.type == 'cuda':  # shared GPU: keep the footprint small
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4.0 / (torch.cuda.get_device_properties(dev).total_memory / 2**30)), dev)
torch.manual_seed(SEED)
t0 = time.time()

train = cfscore.read_rows(DATA, 'train.txt')
full = cfscore.read_rows(DATA, 'test.txt')
n_users, n_items = len(train), cfscore.count_items(DATA)
hist = [r[:-1] for r in train]  # the graph: every train item except each user's last
valid_tgt = torch.tensor([r[-1] for r in train])
test_tgt = torch.tensor([r[-1] for r in full])
rows = torch.tensor([u for u in range(n_users) for _ in hist[u]])
cols = torch.tensor([i for u in range(n_users) for i in hist[u]])
keys = torch.unique(rows * n_items + cols)  # sorted edge keys, for the negative-sampling check
rows, cols = keys // n_items, keys % n_items
du = torch.bincount(rows, minlength=n_users).float()
di = torch.bincount(cols, minlength=n_items).float()
w = du[rows].clamp_min(1).pow(-0.5) * di[cols].clamp_min(1).pow(-0.5)
Rn = torch.sparse_coo_tensor(torch.stack([rows, cols]), w, (n_users, n_items)).coalesce().to(dev)
RnT = Rn.t().coalesce()
keys_d, rows_d, cols_d = keys.to(dev), rows.to(dev), cols.to(dev)

Eu = torch.nn.Parameter(torch.randn(n_users, DIM, device=dev) * 0.1)
Ei = torch.nn.Parameter(torch.randn(n_items, DIM, device=dev) * 0.1)
opt = torch.optim.Adam([Eu, Ei], lr=LR)


def propagate():
    us, its, u, i = [Eu], [Ei], Eu, Ei
    for _ in range(LAYERS):
        u, i = torch.sparse.mm(Rn, i), torch.sparse.mm(RnT, u)
        us.append(u)
        its.append(i)
    return torch.stack(us).mean(0), torch.stack(its).mean(0)


@torch.no_grad()
def rank_metrics(U, I, masks, tgt):
    hr, nd = torch.zeros(n_users), torch.zeros(n_users)
    for s in range(0, n_users, 2048):
        ub = torch.arange(s, min(s + 2048, n_users))
        S = (U[ub.to(dev)] @ I.t()).cpu().masked_fill(cfscore.mask_rows(masks, ub, n_items), float('-inf'))
        m = (S.topk(20, dim=1).indices == tgt[ub].unsqueeze(1)).float()
        hr[ub], nd[ub] = m.sum(1), (m * DISC).sum(1)
    return hr.mean().item(), nd.mean().item()


best, best_epoch, best_vec, curve = -1.0, 0, None, []
for epoch in range(1, MAX_EPOCHS + 1):
    tic, total = time.time(), 0.0
    perm = torch.randperm(len(keys_d), device=dev)
    for b in perm.split(BATCH):
        u, p = rows_d[b], cols_d[b]
        n = torch.randint(0, n_items, (len(b),), device=dev)
        for _ in range(3):  # resample negatives that are positives
            pos = keys_d[torch.searchsorted(keys_d, u * n_items + n).clamp_max(len(keys_d) - 1)] == u * n_items + n
            if not pos.any():
                break
            n = torch.where(pos, torch.randint(0, n_items, (len(b),), device=dev), n)
        U, I = propagate()
        bpr = F.softplus((U[u] * I[n]).sum(1) - (U[u] * I[p]).sum(1)).mean()
        reg = 0.5 * (Eu[u].pow(2).sum() + Ei[p].pow(2).sum() + Ei[n].pow(2).sum()) / len(b)
        loss = bpr + REG * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += bpr.item() * len(b)
    if epoch % EVAL_EVERY == 0:
        with torch.no_grad():
            U, I = propagate()
        hr, nd = rank_metrics(U, I, hist, valid_tgt)
        curve.append((epoch, round(hr, 5), round(nd, 5)))
        if nd > best:
            best, best_epoch, best_vec = nd, epoch, (U.cpu().clone(), I.cpu().clone())
        print(f'{DATA} epoch {epoch} bpr {total / len(keys_d):.4f} valid HR@20 {hr:.4f} NDCG@20 {nd:.4f} ({time.time() - tic:.1f}s)', flush=True)
        if epoch - best_epoch >= PATIENCE:
            break

U, I = best_vec
valid = rank_metrics(U.to(dev), I.to(dev), hist, valid_tgt)
test = rank_metrics(U.to(dev), I.to(dev), train, test_tgt)
out_dir = f'{cfscore.ROOT}/src/lgnho'
os.makedirs(out_dir, exist_ok=True)
torch.save({'embedding_user.weight': U, 'embedding_item.weight': I}, f'{out_dir}/lgnho-{DATA}-64.pth.tar')
os.makedirs(cfscore.RESULTS, exist_ok=True)
with open(f'{cfscore.RESULTS}/lgnho_{DATA}.json', 'w') as f:
    json.dump({'data': DATA, 'best_epoch': best_epoch, 'valid_HR20_NDCG20': valid, 'clean_test_HR20_NDCG20': test,
               'edges': len(keys), 'settings': dict(dim=DIM, layers=LAYERS, lr=LR, reg=REG, batch=BATCH, seed=SEED),
               'curve': curve, 'seconds': time.time() - t0}, f, indent=1)
print(f'{DATA}: best epoch {best_epoch}; valid HR@20 {valid[0]:.4f} NDCG@20 {valid[1]:.4f}; '
      f'clean test HR@20 {test[0]:.4f} NDCG@20 {test[1]:.4f}; saved src/lgnho/lgnho-{DATA}-64.pth.tar ({time.time() - t0:.0f}s)')
