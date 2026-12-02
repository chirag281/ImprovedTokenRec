"""Training-set size and prompt length per dataset, to estimate epoch times; also checks the codebook tokens.

For each dataset: augmented training samples (what main.py trains on), the mean prompt length in T5 tokens
over a sample of them, and whether every codebook token in the prompts is one vocabulary entry once
codebook_tokens(3, n_token) is added. Runs on CPU, reads no labels.

Usage: python dataset_sizes.py
"""
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
os.chdir(f'{ROOT}/code')
sys.path.insert(0, f'{ROOT}/code')
from transformers import AutoTokenizer  # noqa: E402

import dataset  # noqa: E402
import utils  # noqa: E402

N_TOKEN = {'LastFM': 256, 'ML1M': 256, 'Beauty': 512, 'Clothing': 512}
random.seed(0)
for data, n_token in N_TOKEN.items():
    train, test, train_cb, test_cb, n_items, n_users = dataset.read_data(data)
    rows, cbs = utils.data_augment(train, train_cb, item_limit=50)
    tok = AutoTokenizer.from_pretrained('../src/t5-small', legacy=False, local_files_only=True)
    tok.add_tokens(utils.codebook_tokens(3, n_token))
    ds = dataset.LLM4RecTrainDataset(rows, cbs)
    picks = random.sample(range(len(ds)), min(2000, len(ds)))
    lengths, bad = [], 0
    for i in picks:
        s = ds[i]
        prompt = utils.prompt([s[3]], [s[4]])[0]
        ids = tok(prompt, max_length=512, truncation=True).input_ids
        lengths.append(len(ids))
        pieces = tok.convert_ids_to_tokens(ids)
        bad += sum(1 for p in pieces if p in ('<', '>', '▁<') or p.startswith('▁<'))
    mean_len = sum(lengths) / len(lengths)
    print(f'{data:8s} users {n_users:6d} items {n_items:6d} train samples {len(rows):7d} '
          f'batches@128 {-(-len(rows) // 128):5d} mean prompt tokens {mean_len:6.1f} '
          f'work vs LastFM-units {len(rows) * mean_len / 1e6:7.2f}M  split-token pieces {bad}', flush=True)
