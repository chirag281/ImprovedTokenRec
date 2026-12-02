"""Do the authors' released tokenizer checkpoints (authors_ckpt/vq/) reproduce the shipped codebook files?

The released checkpoints fit only the MQ class of the first code upload (commit 01d366f, April 2025): one shared
encoder with residual codebooks. The current MQ class (K parallel encoders, as the paper describes) does not load
them. Sizes are read from each checkpoint, so nothing is assumed. All files passed the weights_only check first.

Usage: python authors_vq_codes.py
"""
import importlib.util
import os
import sys

import pandas as pd
import torch

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
A = f'{P}/authors_ckpt'  # the authors' released checkpoints go here
CODE = f'{P}/code'
os.chdir(CODE)
sys.path.insert(0, CODE)
import utils  # noqa: E402

spec = importlib.util.spec_from_file_location('model_april', f'{P}/tmp/april_code/model_01d366f.py')
april = importlib.util.module_from_spec(spec)
spec.loader.exec_module(april)
CHUNK = 512  # encode builds an [N, codewords, dim] tensor, so encode in chunks

for data in ('LastFM', 'ML1M', 'Beauty', 'Clothing'):
    lg = torch.load(f'../src/lgn/lgn-{data}-64.pth.tar', map_location='cpu', weights_only=True)
    emb = {'user': lg['embedding_user.weight'].float().cpu(), 'item': lg['embedding_item.weight'].float().cpu()}
    rows = [line.split() for line in open(f'../data/{data}/test.txt')]
    df = pd.read_csv(f'../data/{data}/test_codebook.txt', header=0)
    shipped = {'item': {}, 'user': {}}
    for row, ucb, icb in zip(rows, df.user_cb_id, df.item_cb_id):
        shipped['user'][int(row[0])] = ucb
        for i, c in zip(row[1:], icb.split()):
            shipped['item'][int(i)] = c
    fmt = {'item': utils.item_codebook_to_str, 'user': utils.user_codebook_to_str}
    for side in ('item', 'user'):
        path = f'{A}/vq/{side}-MQ-lgn-{data}-64.pth'
        if not os.path.exists(path):
            print(f'{data:8s} {side}: no released tokenizer checkpoint')
            continue
        sd = torch.load(path, map_location='cpu', weights_only=True)
        n_emb, dim = sd['codebook.0.weight'].shape
        m_book = sum(1 for k in sd if k.startswith('codebook.') and k.endswith('.weight'))
        vq = april.MQ(input_dim=sd['encoder.0.weight'].shape[1], dim=dim, n_embedding=n_emb, m_book=m_book)
        note = ''
        if 'pos.weight' in sd:
            vq.load_state_dict(sd)
        else:  # some checkpoints come from a variant of the class without the position embedding
            result = vq.load_state_dict(sd, strict=False)
            assert list(result.missing_keys) == ['pos.weight'] and not result.unexpected_keys, result
            vq.pos.weight.data.zero_()
            note = ', no position embedding'
        vq.eval()
        ids = sorted(shipped[side])
        strings = []
        with torch.no_grad():
            for s in range(0, len(ids), CHUNK):
                codes = vq.encode(emb[side][ids[s:s + CHUNK]].clone())  # encode adds to its input in place
                strings += fmt[side](codes).split(' ')
        same = sum(st == shipped[side][i] for st, i in zip(strings, ids))
        print(f'{data:8s} {side}: {m_book} residual codebooks x {n_emb} tokens{note}; {same}/{len(ids)} codes match '
              f'the shipped codebook file ({100 * same / len(ids):.1f}%)', flush=True)
