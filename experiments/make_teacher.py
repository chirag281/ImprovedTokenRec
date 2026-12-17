"""Teacher scores for distilling a CF model into TokenRec.

For every user: the teacher's z-scores over the items the user has NOT interacted with in train.txt.
Interacted items are stored as 0; the distillation loss masks them out.
Teachers: lgn (LightGCN, propagated 3 layers), bspm (BSPM, step 1 setting), lgn+bspm (sum of both z-scores,
standardised again).
The softmax temperature is fixed without looking at any label: the value at which the teacher's top-50 items
hold half of its probability mass, averaged over users.

With a third argument 'ho', each user's last train item is left out of the graph and of the interacted items
(LightGCN: lgnho vectors), for a clean validation: python make_teacher.py Beauty bspm ho -> bspm-ho-Beauty.pt
Usage: python make_teacher.py LastFM lgn   ->  src/teacher/lgn-LastFM.pt
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfscore  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else 'LastFM'
TEACHER = sys.argv[2] if len(sys.argv) > 2 else 'lgn'
HO = len(sys.argv) > 3 and sys.argv[3] == 'ho'
CHUNK = 4096
# Finer and wider than the grid the LastFM teachers were built with: BSPM on Clothing needed a tau above 2.0
# to get near the target. LastFM's teacher files are already in use and are left as they are.
TAUS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 1.75,
        2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0)
torch.set_num_threads(8)

parts = TEACHER.split('+')
assert set(parts) <= {'lgn', 'bspm'}, f'unknown teacher {TEACHER}'
train = cfscore.read_rows(DATA, 'train.txt')
if HO:  # the validation target is never part of the teacher
    train = [r[:-1] for r in train]
n_users, n_items = len(train), cfscore.count_items(DATA)
if 'lgn' in parts:
    U, I = cfscore.lgn_embeddings(DATA, 'lgnho' if HO else 'lgnprop')
bspm_c = cfscore.bspm_config(DATA) if 'bspm' in parts else None
if 'bspm' in parts:
    g = cfscore.Graph(train, n_items)
    print(f'BSPM setting for {DATA}: {bspm_c}')

Z = torch.zeros(n_users, n_items, dtype=torch.float16)
for s in range(0, n_users, CHUNK):
    ub = torch.arange(s, min(s + CHUNK, n_users))
    known = cfscore.mask_rows(train, ub, n_items)
    z = sum(cfscore.zscore(U[ub] @ I.t() if p == 'lgn' else cfscore.bspm_rows(g, ub, bspm_c), known) for p in parts)
    if len(parts) > 1:
        z = cfscore.zscore(z, known)
    Z[ub] = z.half()

sample = torch.randperm(n_users, generator=torch.Generator().manual_seed(0))[:2000]
known = cfscore.mask_rows(train, sample, n_items)
zs = Z[sample].float()
print(f'{TEACHER} teacher on {DATA}: mean probability mass held by the teacher top-k items')
print('  tau    top10  top50  top200')
best = None
for tau in TAUS:
    p = torch.softmax((zs / tau).masked_fill(known, float('-inf')), dim=1).sort(dim=1, descending=True).values
    mass = {k: p[:, :k].sum(1).mean().item() for k in (10, 50, 200)}
    print(f'  {tau:<5}  {mass[10]:.3f}  {mass[50]:.3f}  {mass[200]:.3f}')
    if best is None or abs(mass[50] - 0.5) < abs(best[1] - 0.5):
        best = (tau, mass[50])

out_dir = f'{cfscore.ROOT}/src/teacher'
os.makedirs(out_dir, exist_ok=True)
out = f'{out_dir}/{TEACHER}-ho-{DATA}.pt' if HO else f'{out_dir}/{TEACHER}-{DATA}.pt'
torch.save({'z': Z, 'tau': best[0], 'teacher': TEACHER, 'data': DATA, 'tau_rule': 'top-50 mass = 0.5',
            'bspm_config': bspm_c, 'holdout_last': HO}, out)
print(f'chosen tau = {best[0]} (top-50 mass {best[1]:.3f}) -> {out}')
