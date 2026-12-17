"""Per-user trust in the BSPM teacher, read by train.py --kd_trust.

Each user's last train.txt item is held out of the graph, as in tune_bspm.py. BSPM ranks every item the user has
not interacted with, and the user's trust is 1 / log2(rank + 1) of the held-out item (the NDCG discount, no cutoff).
Weights are scaled to mean 1 over the users that have one; users with a single training item get 1.
Only train.txt is read: no validation or test item is used.

Usage: python make_trust.py ML1M  ->  TokenRec/src/teacher/trust-bspm-ML1M.pt
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfscore  # noqa: E402

DATA = sys.argv[1]
CHUNK = 2048
torch.set_num_threads(8)

train = cfscore.read_rows(DATA, 'train.txt')
n_users, n_items = len(train), cfscore.count_items(DATA)
hist = [r[:-1] for r in train]
g = cfscore.Graph(hist, n_items)
c = cfscore.bspm_config(DATA)
users = torch.tensor([u for u in range(n_users) if len(train[u]) >= 2])
targets = torch.tensor([train[u][-1] for u in users.tolist()])

raw = torch.zeros(len(users))
for s in range(0, len(users), CHUNK):
    ub, t = users[s:s + CHUNK], targets[s:s + CHUNK]
    S = cfscore.bspm_rows(g, ub, c).masked_fill(cfscore.mask_rows(hist, ub, n_items), float('-inf'))
    ts = S[torch.arange(len(ub)), t]
    rank = (S > ts.unsqueeze(1)).sum(1) + 1
    raw[s:s + CHUNK] = 1.0 / torch.log2(rank.float() + 1)

w = torch.ones(n_users)
w[users] = raw / raw.mean()
q = torch.quantile(w[users], torch.tensor([0.1, 0.5, 0.9]))
print(f'{DATA} BSPM {c}: {len(users)} of {n_users} users scored; holdout HR@20 = {(raw >= 1 / torch.log2(torch.tensor(21.0))).float().mean():.4f}')
print(f'weights: mean {w.mean():.3f} p10 {q[0]:.3f} median {q[1]:.3f} p90 {q[2]:.3f} max {w.max():.3f}')
out = f'{cfscore.ROOT}/src/teacher/trust-bspm-{DATA}.pt'
torch.save({'w': w, 'data': DATA, 'teacher': 'bspm', 'bspm_config': c,
            'rule': '1/log2(rank+1) of the held-out last train item, scaled to mean 1'}, out)
print('->', out)
