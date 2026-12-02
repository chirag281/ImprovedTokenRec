"""Is the holdout validation leaked? Score it with LightGCN alone (no LLM).

Validation target = each user's last train.txt item. That edge is inside the graph LightGCN was trained on
and the graph lgnprop was propagated over, so CF scores can see it. Compare these numbers with the runs'
valid_hit@10 / valid_ndcg@10 lines.
"""
import os

import torch
import torch.nn.functional as F

torch.set_num_threads(8)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
DATA = 'LastFM'

train = [[int(x) for x in line.split()] for line in open(f'{ROOT}/data/{DATA}/train.txt')]
ck = torch.load(f'{ROOT}/src/lgn/lgn-{DATA}-64.pth.tar', map_location='cpu')
pk = torch.load(f'{ROOT}/src/lgnprop/lgnprop-{DATA}-64.pth.tar', map_location='cpu')
spaces = {
    'ego (baseline run scores against this)': (ck['embedding_user.weight'].float(), ck['embedding_item.weight'].float()),
    'propagated (improved run scores against this)': (pk['embedding_user.weight'].float(), pk['embedding_item.weight'].float()),
}

users = [row[0] for row in train if len(row) >= 3]
targets = torch.tensor([row[-1] for row in train if len(row) >= 3])
disc = 1.0 / torch.log2(torch.arange(2, 12).float())
for name, (U, I) in spaces.items():
    for sim in ('dot', 'cosine'):
        u, i = (F.normalize(U, dim=1), F.normalize(I, dim=1)) if sim == 'cosine' else (U, I)
        S = u[users] @ i.t()
        for r, row in enumerate(row for row in train if len(row) >= 3):
            S[r, row[1:-1]] = -float('inf')  # every earlier item masked, as in the run's validation
        match = (S.topk(10, dim=1).indices == targets.unsqueeze(1)).float()
        print(f'{name:46s} {sim:6s} HR@10={match.sum().item() / len(users):.4f}'
              f'  NDCG@10={(match * disc).sum().item() / len(users):.4f}')
