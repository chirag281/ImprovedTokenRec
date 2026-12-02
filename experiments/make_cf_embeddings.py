"""Propagate the shipped LightGCN weights over the train graph and save them in TokenRec's checkpoint format.

The shipped src/lgn/*.pth.tar holds LightGCN's layer-0 weights. LightGCN's real user/item vectors are
those weights averaged over layers 0..L of the normalised user-item graph (L = 3, LightGCN's default).
The graph is train.txt, which never contains a user's last (test) item.

Usage: python make_cf_embeddings.py LastFM   ->  src/lgnprop/lgnprop-LastFM-64.pth.tar
"""
import os
import sys

import torch

DATA = sys.argv[1] if len(sys.argv) > 1 else 'LastFM'
LAYERS = 3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)

ck = torch.load(f'{ROOT}/src/lgn/lgn-{DATA}-64.pth.tar', map_location='cpu')
Eu, Ei = ck['embedding_user.weight'].float(), ck['embedding_item.weight'].float()
n_users, n_items = Eu.shape[0], Ei.shape[0]

rows, cols = [], []
with open(f'{ROOT}/data/{DATA}/train.txt') as f:
    for line in f:
        ids = [int(x) for x in line.split()]
        rows += [ids[0]] * (len(ids) - 1)
        cols += ids[1:]
R = torch.sparse_coo_tensor(torch.tensor([rows, cols]), torch.ones(len(rows)), (n_users, n_items)).coalesce()
R = torch.sparse_coo_tensor(R.indices(), torch.ones(R.indices().shape[1]), R.shape).coalesce()  # binary
du, di = torch.sparse.sum(R, 1).to_dense(), torch.sparse.sum(R, 0).to_dense()
du_is = torch.where(du > 0, du.pow(-0.5), torch.zeros_like(du))
di_is = torch.where(di > 0, di.pow(-0.5), torch.zeros_like(di))
idx = R.indices()
Rn = torch.sparse_coo_tensor(idx, du_is[idx[0]] * di_is[idx[1]], R.shape).coalesce()
RnT = Rn.t().coalesce()

us, its, u, i = [Eu], [Ei], Eu, Ei
for _ in range(LAYERS):
    u, i = torch.sparse.mm(Rn, i), torch.sparse.mm(RnT, u)
    us.append(u)
    its.append(i)
Pu, Pi = torch.stack(us).mean(0), torch.stack(its).mean(0)
# Propagation shrinks the vectors about 2.5x, and the MQ-Tokenizer collapses to a handful of codes at that scale.
# One scalar per side restores the shipped mean norm; cosine retrieval and per-user dot-product rankings are unchanged.
Pu = Pu * (Eu.norm(dim=1).mean() / Pu.norm(dim=1).mean())
Pi = Pi * (Ei.norm(dim=1).mean() / Pi.norm(dim=1).mean())

out_dir = f'{ROOT}/src/lgnprop'
os.makedirs(out_dir, exist_ok=True)
out = f'{out_dir}/lgnprop-{DATA}-64.pth.tar'
torch.save({'embedding_user.weight': Pu, 'embedding_item.weight': Pi}, out)
print(f'{DATA}: users={n_users} items={n_items} edges={idx.shape[1]} layers={LAYERS} -> {out}')
print(f'norms  ego user/item {Eu.norm(dim=1).mean():.3f}/{Ei.norm(dim=1).mean():.3f}'
      f'  propagated user/item {Pu.norm(dim=1).mean():.3f}/{Pi.norm(dim=1).mean():.3f}')
