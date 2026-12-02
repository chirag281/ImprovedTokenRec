"""How many distinct token codes the tokenizer gave out, and the geometry of each embedding set."""
import os

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
DATA = 'LastFM'
rows = [line.split() for line in open(f'{ROOT}/data/{DATA}/test.txt')]

for tag in ('', '_lgnprop'):
    df = pd.read_csv(f'{ROOT}/data/{DATA}/test_codebook{tag}.txt', header=0)
    items = {}
    for row, cb in zip(rows, df.item_cb_id):
        for i, c in zip(row[1:], cb.split()):
            items[i] = c
    label = tag or '(shipped)'
    per_book = [len({c.split('><')[b] for c in items.values()}) for b in range(3)]
    print(f'codebook {label:10s}: unique item codes {len(set(items.values()))} of {len(items)} items,'
          f' tokens used per sub-codebook {per_book}, unique user codes {df.user_cb_id.nunique()} of {len(df)} users')

for name in ('lgn/lgn', 'lgnprop/lgnprop'):
    ck = torch.load(f'{ROOT}/src/{name}-{DATA}-64.pth.tar', map_location='cpu')
    for key in ('embedding_user.weight', 'embedding_item.weight'):
        E = ck[key].float()
        m = E.mean(0)
        cos_to_mean = F.cosine_similarity(E, m.unsqueeze(0)).mean()
        print(f'{name:16s} {key[10:14]}: mean norm {E.norm(dim=1).mean():.3f}  norm of mean vector {m.norm():.3f}'
              f'  avg cos to mean {cos_to_mean:.3f}  per-dim std {E.std(0).mean():.3f}')
