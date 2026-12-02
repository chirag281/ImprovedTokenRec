"""Compare TokenRec checkpoints user by user, with paired bootstrap intervals.

Each run is <run_name>[:<cf_model>]; cf_model (default lgnprop) names the item vectors the run was trained
against and is scored with. Every pair of runs, and every run against LightGCN alone, gets a paired bootstrap
over users (2000 resamples, seed 0) of the difference in HR@20 and NDCG@20. Nothing here is tuned.

Usage: CUDA_VISIBLE_DEVICES=<gpu or empty> python compare_runs.py LastFM _improved _maskknown _kd_lgn
"""
import itertools
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfscore  # noqa: E402

DATA = sys.argv[1]
SPECS = [r.split(':') for r in sys.argv[2:]]
RUNS = [(f[0], f[1] if len(f) > 1 and f[1] else 'lgnprop') for f in SPECS]
# '<run>:<cf>:slow' loads the tokenizer with T5Tokenizer(legacy=False), as the released test.py does; the authors'
# checkpoints ship no tokenizer.json and need transformers 4.35 (env435) for this
SLOW_TOK = {f[0] for f in SPECS if len(f) > 2 and f[2] == 'slow'}
CODE = f'{cfscore.ROOT}/code'
os.chdir(CODE)  # TokenRec's loaders use paths relative to code/
sys.path.insert(0, CODE)
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoTokenizer, T5Model  # noqa: E402

import dataset  # noqa: E402
import model  # noqa: E402
import utils  # noqa: E402

torch.set_num_threads(8)
# ITEM_LIMIT is the history cap. 50 is the released code's default; the paper used 100 (Table I's interaction
# counts equal each user's history capped at 100), so set ITEM_LIMIT=100 when comparing with the paper's tables.
ITEM_LIMIT = int(os.environ.get('ITEM_LIMIT', '50'))
SRC_LEN, TGT_LEN, BATCH, KS, N_BOOT = 512, 20, 64, (10, 20), 2000
DECODER_PREPEND = 'The interaction history shows that the user preference could be'
DISC = 1.0 / torch.log2(torch.arange(2, max(KS) + 2).float())
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':  # shared GPU: keep the footprint small
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3.0 / total), device)
t0 = time.time()

full = cfscore.read_rows(DATA, 'test.txt')
n_users, n_items = len(full), cfscore.count_items(DATA)
protos = {}  # paper = TokenRec's test.py (first 51 items, the 51st is the target); clean = the true last item
for kind in ('clean', 'paper'):
    tgt, msk = [], []
    for u in range(n_users):
        s = full[u][:ITEM_LIMIT + 1] if kind == 'paper' else full[u]
        tgt.append(s[-1])
        msk.append(s[:-1])
    protos[kind] = (torch.tensor(tgt), msk)

_, test_data, _, test_cb, _, _ = dataset.read_data(DATA)
paper_rows, paper_cb = utils.data_construction(test_data, test_cb, ITEM_LIMIT)
sets = {'clean': dataset.HeldOutDataset(test_data, test_cb, ITEM_LIMIT, no_shuffle=True),
        'paper': dataset.LLM4RecDataset(paper_rows, paper_cb, no_shuffle=True)}


def item_vectors(cf):
    ck = torch.load(f'{cfscore.ROOT}/src/{cf}/{cf}-{DATA}-64.pth.tar', map_location='cpu')
    return ck['embedding_user.weight'].float(), ck['embedding_item.weight'].float()


def metrics_from(S, users, kind):
    tgt, msk = protos[kind]
    S = S.masked_fill(cfscore.mask_rows(msk, users, n_items), float('-inf'))
    match = (S.topk(max(KS), dim=1).indices == tgt[users].unsqueeze(1)).float()
    out = {}
    for k in KS:
        out[f'HR@{k}'] = match[:, :k].sum(1)
        out[f'NDCG@{k}'] = (match[:, :k] * DISC[:k]).sum(1)
    return out


@torch.no_grad()
def llm_per_user(run, cf):
    ckpt = f'{cfscore.ROOT}/checkpoints/backbone/{DATA}{run}'
    if run in SLOW_TOK:
        from transformers import T5Tokenizer
        tok = T5Tokenizer.from_pretrained(ckpt, legacy=False)
    else:
        tok = AutoTokenizer.from_pretrained(ckpt, legacy=False)
    t5 = T5Model.from_pretrained(ckpt).to(device).eval()
    _, I = item_vectors(cf)
    In = F.normalize(I, dim=1)
    proj = model.projection(input_dim=512, output_dim=I.shape[1], target_length=TGT_LEN)
    proj.load_state_dict(torch.load(f'{ckpt}/projection.pt', map_location='cpu'))
    proj.to(device).eval()
    res = {}
    for kind, ds in sets.items():
        users, parts = [], []
        for user_id, _, _, user_cb_id, item_cb_id, _ in DataLoader(ds, batch_size=BATCH, shuffle=False):
            sents = utils.prompt(user_cb_id, item_cb_id, is_test=True, is_unseen=False)
            enc = tok(sents, return_tensors='pt', max_length=SRC_LEN, padding='longest', truncation=True)
            dec = tok([DECODER_PREPEND] * len(sents), return_tensors='pt', max_length=TGT_LEN,
                      padding='max_length', truncation=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                h = t5(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                       decoder_input_ids=t5._shift_right(dec.input_ids).to(device)).last_hidden_state
                p = proj(h)
            parts.append(metrics_from(F.normalize(p.float().cpu(), dim=1) @ In.t(), user_id, kind))
            users.append(user_id)
        res[kind] = (torch.cat(users), {m: torch.cat([q[m] for q in parts]) for m in parts[0]})
    del t5
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res


per_user = {}
for run, cf in RUNS:
    per_user[run] = llm_per_user(run, cf)
U, I = cfscore.lgn_embeddings(DATA)
graph = cfscore.Graph(cfscore.read_rows(DATA, 'train.txt'), n_items)
bspm_c = cfscore.bspm_config(DATA)
cf_models = {'LightGCN alone': lambda ub: U[ub] @ I.t(),
             'BSPM alone': lambda ub: cfscore.bspm_rows(graph, ub, bspm_c)}
for name, scorer in cf_models.items():  # in chunks, so the big datasets fit in memory
    per_user[name] = {}
    for kind in sets:
        users = per_user[RUNS[0][0]][kind][0]
        assert all(torch.equal(per_user[r][kind][0], users) for r, _ in RUNS), 'runs scored different users'
        parts = [metrics_from(scorer(users[s:s + 2048]), users[s:s + 2048], kind) for s in range(0, len(users), 2048)]
        per_user[name][kind] = (users, {m: torch.cat([q[m] for q in parts]) for m in parts[0]})
print(f'BSPM setting for {DATA}: {bspm_c}')

names = [r for r, _ in RUNS] + list(cf_models)
summary = {}
for kind in ('clean', 'paper'):
    n = len(per_user[names[0]][kind][0])
    print(f'\n{DATA} {kind} protocol ({n} users)    HR@10   HR@20   NDCG@10 NDCG@20')
    for name in names:
        m = {k: v.mean().item() for k, v in per_user[name][kind][1].items()}
        summary.setdefault(name, {})[kind] = m
        print(f'  {name:24s} {m["HR@10"]:.4f}  {m["HR@20"]:.4f}  {m["NDCG@10"]:.4f}  {m["NDCG@20"]:.4f}')

boots_by_kind = {}
for kind in ('clean', 'paper'):
    n = len(per_user[names[0]][kind][0])
    idx = torch.randint(0, n, (N_BOOT, n), generator=torch.Generator().manual_seed(0))
    boots = boots_by_kind[kind] = {}
    print(f'\n{kind} protocol, paired bootstrap: A minus B, mean [95% interval]; * = interval excludes 0')
    for a, b in itertools.combinations(names, 2):
        row = {}
        for m in ('HR@20', 'NDCG@20'):
            d = per_user[a][kind][1][m] - per_user[b][kind][1][m]
            means = d[idx].mean(1)
            lo, hi = means.quantile(0.025).item(), means.quantile(0.975).item()
            row[m] = (d.mean().item(), lo, hi)
        boots[f'{a} vs {b}'] = row
        flag = lambda r: '*' if r[1] > 0 or r[2] < 0 else ' '  # noqa: E731
        print(f'  {a:16s} vs {b:16s} HR@20 {row["HR@20"][0]:+.4f} [{row["HR@20"][1]:+.4f}, {row["HR@20"][2]:+.4f}]{flag(row["HR@20"])}'
              f'  NDCG@20 {row["NDCG@20"][0]:+.4f} [{row["NDCG@20"][1]:+.4f}, {row["NDCG@20"][2]:+.4f}]{flag(row["NDCG@20"])}')

os.makedirs(cfscore.RESULTS, exist_ok=True)
cap = '' if ITEM_LIMIT == 50 else f'_cap{ITEM_LIMIT}'
out = f'{cfscore.RESULTS}/compare_{DATA}_{"_".join(r.strip("_") for r, _ in RUNS)}{cap}.json'
with open(out, 'w') as f:
    json.dump({'data': DATA, 'runs': RUNS, 'device': device.type, 'summary': summary, 'bootstrap_clean': boots_by_kind['clean'],
               'bootstrap_paper': boots_by_kind['paper'], 'slow_tokenizer': sorted(SLOW_TOK),
               'seconds': time.time() - t0}, f, indent=1)
print(f'\nsaved {out}  ({device.type}, {time.time() - t0:.0f}s)')
