"""Checks on the authors' released checkpoints (authors_ckpt/), before any of them is evaluated.

1. Safety: every pickle file (projection.pt, vq/*.pth) must load with torch.load(weights_only=True), which only
   allows tensors and plain containers, so loading it cannot run code. Any failure stops the script.
2. Consistency: the released tokenizer checkpoints (vq/) must give the same token codes as the shipped codebook
   files (data/<D>/test_codebook.txt) that the evaluation feeds the backbone. Every item and user is compared.

Usage: python authors_ckpt_check.py
"""
import glob
import os
import sys

import pandas as pd
import torch

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
A = f'{P}/authors_ckpt'  # the authors' released checkpoints go here
CODE = f'{P}/code'
os.chdir(CODE)
sys.path.insert(0, CODE)
import model  # noqa: E402
import utils  # noqa: E402

N_TOKEN = {'LastFM': 256, 'ML1M': 256, 'Beauty': 512, 'Clothing': 512}
CHUNK = 512  # MQ.encode builds an [N, codewords, dim] tensor, so encode in chunks

bad = []
for f in sorted(glob.glob(f'{A}/**/*.pt', recursive=True) + glob.glob(f'{A}/**/*.pth', recursive=True)):
    try:
        obj = torch.load(f, map_location='cpu', weights_only=True)
        print(f'safe    {os.path.relpath(f, A)}  ({type(obj).__name__}, {len(obj)} entries)')
    except Exception as e:  # noqa: BLE001
        bad.append(f)
        print(f'UNSAFE  {os.path.relpath(f, A)}: {type(e).__name__}: {str(e)[:150]}')
if bad:
    raise SystemExit(f'{len(bad)} file(s) failed the weights_only check; stopping before any evaluation')

for data, n_token in N_TOKEN.items():
    lg = torch.load(f'../src/lgn/lgn-{data}-64.pth.tar', map_location='cpu', weights_only=True)
    U, I = lg['embedding_user.weight'].float().cpu(), lg['embedding_item.weight'].float().cpu()
    rows = [line.split() for line in open(f'../data/{data}/test.txt')]
    df = pd.read_csv(f'../data/{data}/test_codebook.txt', header=0)
    shipped = {'item': {}, 'user': {}}
    for row, ucb, icb in zip(rows, df.user_cb_id, df.item_cb_id):
        shipped['user'][int(row[0])] = ucb
        for i, c in zip(row[1:], icb.split()):
            shipped['item'][int(i)] = c
    for side, emb, fmt in (('item', I, utils.item_codebook_to_str), ('user', U, utils.user_codebook_to_str)):
        path = f'{A}/vq/{side}-MQ-lgn-{data}-64.pth'
        if not os.path.exists(path):
            print(f'{data:8s} {side}: no released tokenizer checkpoint')
            continue
        vq = model.MQ(input_dim=emb.shape[1], dim=512, n_embedding=n_token, m_book=3)
        try:
            vq.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        except RuntimeError as e:
            print(f'{data:8s} {side}: checkpoint does not fit the released MQ class: {str(e)[:150]}')
            continue
        vq.eval()
        ids = sorted(shipped[side])
        strings = []
        with torch.no_grad():
            for s in range(0, len(ids), CHUNK):
                codes = vq.encode(emb[ids[s:s + CHUNK]].clone())  # encode adds to its input in place
                strings += fmt(codes).split(' ')
        same = sum(st == shipped[side][i] for st, i in zip(strings, ids))
        print(f'{data:8s} {side}: {same}/{len(ids)} codes match the shipped codebook file ({100 * same / len(ids):.1f}%)',
              flush=True)
