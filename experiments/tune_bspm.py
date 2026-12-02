"""Tune BSPM's sharpening time and ODE solver for one dataset on a validation split.

Validation: each user's last train.txt item is held out of the graph and used as the target, with every earlier
item masked. BSPM has no trained weights, so this split never sees the item it is scored on.
Output: experiments/results/bspm_best_<DATA>.json, read by make_teacher.py and fusion_check.py.

Usage: python tune_bspm.py Beauty
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfscore  # noqa: E402

DATA = sys.argv[1]
MAX_USERS, CHUNK = 6000, 2048
torch.set_num_threads(8)
t0 = time.time()

train = cfscore.read_rows(DATA, 'train.txt')
n_users, n_items = len(train), cfscore.count_items(DATA)
hist = [r[:-1] for r in train]
users = torch.tensor([u for u in range(n_users) if len(train[u]) >= 2])
if len(users) > MAX_USERS:
    users = users[torch.randperm(len(users), generator=torch.Generator().manual_seed(0))[:MAX_USERS]]
targets = torch.tensor([train[u][-1] for u in users.tolist()])
g = cfscore.Graph(hist, n_items)
disc = 1.0 / torch.log2(torch.arange(2, 22).float())

# Extended once past 3.0 because Beauty and Clothing peaked at the old edge; the grid is fixed from here on.
grid = [dict(solver=s, K_s=1, T_s=t, beta=0.0, final_sharpening=True, t_point=False)
        for s in ('euler', 'rk4') for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)]
table = []
for c in grid:
    hr = nd = 0.0
    for s in range(0, len(users), CHUNK):
        ub = users[s:s + CHUNK]
        S = cfscore.bspm_rows(g, ub, c).masked_fill(cfscore.mask_rows(hist, ub, n_items), float('-inf'))
        match = (S.topk(20, dim=1).indices == targets[s:s + CHUNK].unsqueeze(1)).float()
        hr += match.sum().item()
        nd += (match * disc).sum().item()
    table.append({**c, 'HR@20': hr / len(users), 'NDCG@20': nd / len(users)})
    print(f"{DATA} {c['solver']:5s} T_s={c['T_s']:<4} HR@20={hr / len(users):.4f} NDCG@20={nd / len(users):.4f}",
          flush=True)
best = max(table, key=lambda r: r['NDCG@20'])
best_c = {k: best[k] for k in grid[0]}
os.makedirs(cfscore.RESULTS, exist_ok=True)
with open(f'{cfscore.RESULTS}/bspm_best_{DATA}.json', 'w') as f:
    json.dump({'data': DATA, 'best': best_c, 'validation_users': len(users), 'table': table}, f, indent=1)
print(f'{DATA}: best BSPM setting {best_c} ({time.time() - t0:.0f}s)')
