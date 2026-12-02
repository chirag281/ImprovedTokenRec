"""Fusion check: does a TokenRec checkpoint add anything on top of LightGCN?

Every test user is scored against every item by
  llm   the TokenRec checkpoint (cosine to the item vectors it was trained against)
  lgn   LightGCN, propagated 3 layers (dot product)
  bspm  BSPM, the physics-inspired blurring-sharpening model, with step 1's validation-tuned setting
and by equal-weight sums of per-user z-scores. The weights are fixed at 1:1, so nothing is tuned on the
test set. The weight sweep at the end is a diagnostic only, because it is read off the test set.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python fusion_check.py LastFM _improved
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

DATA = sys.argv[1] if len(sys.argv) > 1 else 'LastFM'
RUN = sys.argv[2] if len(sys.argv) > 2 else '_improved'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{HERE}/results'
sys.path.insert(0, HERE)
import cfscore  # noqa: E402

CODE = f'{cfscore.ROOT}/code'
os.chdir(CODE)  # TokenRec's loaders use paths relative to code/
sys.path.insert(0, CODE)
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoTokenizer, T5Model  # noqa: E402

import dataset  # noqa: E402
import model  # noqa: E402
import utils  # noqa: E402

torch.set_num_threads(8)
ITEM_LIMIT, SRC_LEN, TGT_LEN, BATCH, KS = 50, 512, 20, 128, (10, 20)
DECODER_PREPEND = 'The interaction history shows that the user preference could be'
DISC = 1.0 / torch.log2(torch.arange(2, max(KS) + 2).float())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
t0 = time.time()

full = cfscore.read_rows(DATA, 'test.txt')
train = cfscore.read_rows(DATA, 'train.txt')
n_users, n_items = len(full), cfscore.count_items(DATA)
assert all(train[u] == full[u][:-1] for u in range(n_users)), 'train.txt is not test.txt minus the last item'

# paper = what TokenRec's test.py scores (first 51 items, the 51st is the target); clean = the true last item
protos = {}
for kind in ('paper', 'clean'):
    tgt, msk = [], []
    for u in range(n_users):
        s = full[u][:ITEM_LIMIT + 1] if kind == 'paper' else full[u]
        tgt.append(s[-1])
        msk.append(s[:-1])
    protos[kind] = (torch.tensor(tgt), msk)

# ---------------- LLM scores, built exactly as test.py builds them ----------------
_, test_data, _, test_cb, _, _ = dataset.read_data(DATA)
paper_rows, paper_cb = utils.data_construction(test_data, test_cb, ITEM_LIMIT)
llm_sets = {'paper': dataset.LLM4RecDataset(paper_rows, paper_cb, no_shuffle=True),
            'clean': dataset.HeldOutDataset(test_data, test_cb, ITEM_LIMIT, no_shuffle=True)}
ckpt = f'{cfscore.ROOT}/checkpoints/backbone/{DATA}{RUN}'
tok = AutoTokenizer.from_pretrained(ckpt, legacy=False)
t5 = T5Model.from_pretrained(ckpt).to(device).eval()
U, I = cfscore.lgn_embeddings(DATA)
proj = model.projection(input_dim=512, output_dim=I.shape[1], target_length=TGT_LEN)
proj.load_state_dict(torch.load(f'{ckpt}/projection.pt', map_location='cpu'))
proj.to(device).eval()


@torch.no_grad()
def llm_scores(ds):
    S = torch.zeros(n_users, n_items)
    seen = torch.zeros(n_users, dtype=torch.bool)
    for user_id, _, _, user_cb_id, item_cb_id, _ in DataLoader(ds, batch_size=BATCH, shuffle=False):
        sents = utils.prompt(user_cb_id, item_cb_id, is_test=True, is_unseen=False)
        enc = tok(sents, return_tensors='pt', max_length=SRC_LEN, padding='longest', truncation=True)
        dec = tok([DECODER_PREPEND] * len(sents), return_tensors='pt', max_length=TGT_LEN,
                  padding='max_length', truncation=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            h = t5(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                   decoder_input_ids=t5._shift_right(dec.input_ids).to(device)).last_hidden_state
            out = proj(h)
        S[user_id] = F.normalize(out.float().cpu(), dim=1) @ F.normalize(I, dim=1).t()
        seen[user_id] = True
    return S, seen


S_llm, covered = {}, {}
for kind, ds in llm_sets.items():
    S_llm[kind], seen = llm_scores(ds)
    covered[kind] = seen.nonzero().squeeze(1)
S_cf = {'lgn': U @ I.t(),
        'bspm': cfscore.bspm_rows(cfscore.Graph(train, n_items), torch.arange(n_users), cfscore.bspm_config(DATA))}
print(f'{DATA}{RUN}: scores ready in {time.time() - t0:.0f}s; users scored: '
      + ', '.join(f'{k} {len(v)}/{n_users}' for k, v in covered.items()), flush=True)


def scores(kind, weights):
    """Rows for the covered users: raw scores for one model, a sum of per-user z-scores for several."""
    users = covered[kind]
    mask = cfscore.mask_rows(protos[kind][1], users, n_items)
    pick = lambda name: (S_llm[kind] if name == 'llm' else S_cf[name])[users]  # noqa: E731
    if len(weights) == 1:
        S = pick(next(iter(weights)))
    else:
        S = sum(w * cfscore.zscore(pick(name), mask) for name, w in weights.items())
    return S.masked_fill(mask, float('-inf'))


def per_user(kind, weights):
    users = covered[kind]
    top = scores(kind, weights).topk(max(KS), dim=1).indices
    match = (top == protos[kind][0][users].unsqueeze(1)).float()
    out = {}
    for k in KS:
        out[f'HR@{k}'] = match[:, :k].sum(1)
        out[f'NDCG@{k}'] = (match[:, :k] * DISC[:k]).sum(1)
    return out


def boot(a, b, n=2000):
    """Paired bootstrap over users: mean difference a - b and its 95% interval."""
    d = a - b
    idx = torch.randint(0, len(d), (n, len(d)), generator=torch.Generator().manual_seed(0))
    means = d[idx].mean(1)
    return d.mean().item(), means.quantile(0.025).item(), means.quantile(0.975).item()


COMBOS = {
    'llm (TokenRec checkpoint)': {'llm': 1},
    'lgn (LightGCN alone)': {'lgn': 1},
    'bspm (BSPM alone)': {'bspm': 1},
    'llm + lgn': {'llm': 1, 'lgn': 1},
    'lgn + bspm': {'lgn': 1, 'bspm': 1},
    'llm + lgn + bspm': {'llm': 1, 'lgn': 1, 'bspm': 1},
}
results, users_hits = {}, {}
for kind in ('clean', 'paper'):
    print(f'\n{kind} protocol ({len(covered[kind])} users)          HR@10   HR@20   NDCG@10 NDCG@20')
    for name, w in COMBOS.items():
        pu = per_user(kind, w)
        users_hits[(kind, name)] = pu
        results.setdefault(name, {})[kind] = {m: v.mean().item() for m, v in pu.items()}
        r = results[name][kind]
        print(f'  {name:32s} {r["HR@10"]:.4f}  {r["HR@20"]:.4f}  {r["NDCG@10"]:.4f}  {r["NDCG@20"]:.4f}')

print('\nclean protocol, paired bootstrap vs LightGCN alone (mean difference [95% interval])')
base = users_hits[('clean', 'lgn (LightGCN alone)')]
boots = {}
for name in ('llm (TokenRec checkpoint)', 'llm + lgn', 'lgn + bspm', 'llm + lgn + bspm', 'bspm (BSPM alone)'):
    pu = users_hits[('clean', name)]
    boots[name] = {m: boot(pu[m], base[m]) for m in ('HR@20', 'NDCG@20')}
    b = boots[name]
    print(f'  {name:32s} HR@20 {b["HR@20"][0]:+.4f} [{b["HR@20"][1]:+.4f}, {b["HR@20"][2]:+.4f}]'
          f'   NDCG@20 {b["NDCG@20"][0]:+.4f} [{b["NDCG@20"][1]:+.4f}, {b["NDCG@20"][2]:+.4f}]')

print('\ndiagnostic only (read off the test set, not a result): clean protocol, w * llm + 1 * lgn')
sweep = {}
for w in (0.25, 0.5, 1.0, 2.0):
    pu = per_user('clean', {'llm': w, 'lgn': 1})
    sweep[w] = {m: pu[m].mean().item() for m in ('HR@20', 'NDCG@20')}
    print(f'  w = {w:<4}  HR@20 {sweep[w]["HR@20"]:.4f}  NDCG@20 {sweep[w]["NDCG@20"]:.4f}')

os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/fusion_{DATA}{RUN}.json', 'w') as f:
    json.dump({'data': DATA, 'run': RUN, 'results': results, 'bootstrap_vs_lgn_clean': boots,
               'diagnostic_sweep_clean': sweep, 'seconds': time.time() - t0}, f, indent=1)
print(f'\nsaved {OUT}/fusion_{DATA}{RUN}.json  total {time.time() - t0:.0f}s')
