"""SASRec baseline (Kang and McAuley, ICDM 2018), trained with cross-entropy over all items, on TokenRec's splits.
Architecture and initialisation follow RecBole's SASRec defaults (2 blocks, 2 heads, 64 dims, 256-wide GELU
feed-forward, normal(0, 0.02) weights), with pre-layer-norm blocks; every position of the window is a target.

Training: each user's train.txt items except the last, which is held out for model selection. These are the same
training targets TokenRec uses (its training samples never target a user's last train.txt item).
Selection: dropout in DROPOUTS and the epoch with the best held-out NDCG@20, early stopping after PATIENCE epochs.
The test set is never used for selection. The selected model is tested with every train.txt item as input.
Test protocols as in compare_runs.py: clean (the true last item, every earlier item masked) and paper (the first
cap + 1 items, the last of them is the target) for caps 50 and 100.
Output: experiments/results/sasrec_<DATA>.pt (per-user metrics for valid, clean, paper50 and paper100, read by
compare_runs.py as '+sasrec') and .json.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python sasrec.py Beauty
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfscore  # noqa: E402

DATA = sys.argv[1]
MAX_LEN = 200 if DATA == 'ML1M' else 50  # the SASRec paper's setting
DIM, BLOCKS, HEADS, LR, BATCH = 64, 2, 2, 1e-3, 128
DROPOUTS, MAX_EPOCHS, PATIENCE, SEED = (0.2, 0.5), 200, 20, 2024
KS = (10, 20)
DISC = 1.0 / torch.log2(torch.arange(2, max(KS) + 2).float())
dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if dev.type == 'cuda':  # shared GPU: keep the footprint small
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4.0 / (torch.cuda.get_device_properties(dev).total_memory / 2**30)), dev)
torch.set_num_threads(8)
t0 = time.time()

train = cfscore.read_rows(DATA, 'train.txt')
full = cfscore.read_rows(DATA, 'test.txt')
n_users, n_items = len(train), cfscore.count_items(DATA)
assert all(full[u][:-1] == train[u] for u in range(n_users)), 'test.txt rows must be train.txt rows plus one item'


def pad_left(rows):  # item i -> i + 1, 0 = padding; keeps the most recent MAX_LEN items
    out = torch.zeros(len(rows), MAX_LEN, dtype=torch.long)
    for j, r in enumerate(rows):
        r = r[-MAX_LEN:]
        if r:
            out[j, MAX_LEN - len(r):] = torch.tensor(r) + 1
    return out


fit = [r[:-1] for r in train]  # the last train.txt item is held out
X_fit, Y_fit = pad_left([r[:-1] for r in fit]), pad_left([r[1:] for r in fit])
evals = {'valid': (fit, [r[-1] for r in train])}  # protocol -> (input and masked items, target) per user
evals['clean'] = ([r[:-1] for r in full], [r[-1] for r in full])
for cap in (50, 100):
    evals[f'paper{cap}'] = ([r[:cap + 1][:-1] for r in full], [r[:cap + 1][-1] for r in full])


class Block(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.out = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Dropout(p), nn.Linear(4 * DIM, DIM))
        self.drop, self.p = nn.Dropout(p), p

    def forward(self, h, allow):  # allow [B, 1, L, L]: True where a position may attend
        B, L, _ = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, L, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow, dropout_p=self.p if self.training else 0.0)
        h = h + self.drop(self.out(a.transpose(1, 2).reshape(B, L, DIM)))
        return h + self.drop(self.ff(self.ln2(h)))


class SASRec(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, DIM, padding_idx=0)
        self.pos = nn.Embedding(MAX_LEN, DIM)
        self.blocks = nn.ModuleList(Block(p) for _ in range(BLOCKS))
        self.ln_in, self.ln, self.drop = nn.LayerNorm(DIM), nn.LayerNorm(DIM), nn.Dropout(p)
        self.apply(self._init)

    @staticmethod
    def _init(m):  # RecBole's SASRec initialisation
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x):  # x [B, MAX_LEN], left-padded
        real = (x > 0).unsqueeze(-1)
        h = self.drop(self.ln_in(self.item(x) + self.pos.weight)) * real
        idx = torch.arange(MAX_LEN, device=x.device)
        causal = idx[None, :] <= idx[:, None]
        allow = (causal & ((x > 0)[:, None, :] | torch.eye(MAX_LEN, dtype=torch.bool, device=x.device))).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, allow) * real
        return self.ln(h)

    def logits(self, h):
        return h @ self.item.weight[1:].t()


@torch.no_grad()
def evaluate(net, kind):
    net.eval()
    hist, tgt = evals[kind]
    tgt = torch.tensor(tgt)
    out = {f'{m}@{k}': torch.zeros(n_users) for m in ('HR', 'NDCG') for k in KS}
    for s in range(0, n_users, 1024):
        ub = torch.arange(s, min(s + 1024, n_users))
        S = net.logits(net(pad_left([hist[u] for u in ub.tolist()]).to(dev))[:, -1]).float().cpu()
        S = S.masked_fill(cfscore.mask_rows(hist, ub, n_items), float('-inf'))
        match = (S.topk(max(KS), dim=1).indices == tgt[ub].unsqueeze(1)).float()
        for k in KS:
            out[f'HR@{k}'][ub] = match[:, :k].sum(1)
            out[f'NDCG@{k}'][ub] = (match[:, :k] * DISC[:k]).sum(1)
    net.train()
    return out


def fit_one(p):
    torch.manual_seed(SEED)
    net = SASRec(p).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR, betas=(0.9, 0.98))
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, best_epoch, curve = -1.0, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        tic, total = time.time(), 0.0
        for b in torch.randperm(n_users, generator=gen).split(BATCH):
            x, y = X_fit[b].to(dev), Y_fit[b].to(dev)
            keep = y > 0
            loss = F.cross_entropy(net.logits(net(x)[keep]), y[keep] - 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        v = evaluate(net, 'valid')['NDCG@20'].mean().item()
        curve.append(round(v, 5))
        if v > best:
            best, best_epoch = v, epoch
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        print(f'{DATA} dropout {p} epoch {epoch} loss {total / n_users:.4f} valid NDCG@20 {v:.4f} ({time.time() - tic:.0f}s)', flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    return net, best, best_epoch, curve


runs = {}
for p in DROPOUTS:
    net, v, e, curve = fit_one(p)
    runs[p] = (net, v, e, curve)
    print(f'{DATA} dropout {p}: best valid NDCG@20 {v:.4f} at epoch {e}', flush=True)
p_best = max(runs, key=lambda p: runs[p][1])
net = runs[p_best][0]
res = {kind: evaluate(net, kind) for kind in ('valid', 'clean', 'paper50', 'paper100')}
summary = {kind: {m: v.mean().item() for m, v in r.items()} for kind, r in res.items()}
for kind, m in summary.items():
    print(f'{DATA} SASRec {kind:8s} HR@10 {m["HR@10"]:.4f}  HR@20 {m["HR@20"]:.4f}  NDCG@10 {m["NDCG@10"]:.4f}  NDCG@20 {m["NDCG@20"]:.4f}')
os.makedirs(cfscore.RESULTS, exist_ok=True)
torch.save({k: res[k] for k in ('valid', 'clean', 'paper50', 'paper100')}, f'{cfscore.RESULTS}/sasrec_{DATA}.pt')
with open(f'{cfscore.RESULTS}/sasrec_{DATA}.json', 'w') as f:
    json.dump({'data': DATA, 'max_len': MAX_LEN, 'dim': DIM, 'blocks': BLOCKS, 'heads': HEADS, 'lr': LR, 'batch': BATCH,
               'selected_dropout': p_best, 'selection': {str(p): {'valid_ndcg20': r[1], 'epoch': r[2], 'curve': r[3]} for p, r in runs.items()},
               'summary': summary, 'seconds': time.time() - t0}, f, indent=1)
print(f'{DATA}: selected dropout {p_best}, epoch {runs[p_best][2]}; saved results/sasrec_{DATA}.pt ({time.time() - t0:.0f}s)')
