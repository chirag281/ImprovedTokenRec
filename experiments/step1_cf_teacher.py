"""Step 1: CF-only scorers on TokenRec's own data split and metric (CPU only).

Scorers
  mf_shipped        src/mf embeddings, dot product
  lgn_shipped_ego   src/lgn embeddings as TokenRec reads them (layer-0 weights), dot product
  lgn_propagated    the same weights propagated over the train graph (LightGCN, 3 layers, mean)
  gfcf              linear filter + ideal low-pass (GF-CF), tuned on a validation split
  bspm              blurring-sharpening ODEs (BSPM), tuned on a validation split

Protocols
  paper  what main.py/test.py score: first item_limit+1 items of test.txt,
         the last of them is the target, the earlier ones are masked
  clean  the user's true last item is the target, every earlier item is masked
  valid  tuning only: second-to-last item is the target, graph built without it

Usage: THREADS=8 python step1_cf_teacher.py LastFM
"""
import itertools
import json
import os
import sys
import time

import torch

torch.set_num_threads(int(os.environ.get('THREADS', '8')))
DATA = sys.argv[1] if len(sys.argv) > 1 else 'LastFM'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
OUT = os.path.join(ROOT, 'experiments', 'results')
ITEM_LIMIT = 50          # parse.py default, used by main.py's data_construction
KS = (10, 20)
BATCH = 2048


def read_rows(name):
    rows = {}
    with open(f'{ROOT}/data/{DATA}/{name}') as f:
        for line in f:
            ids = [int(x) for x in line.split()]
            if ids:
                rows[ids[0]] = ids[1:]
    return rows


full = read_rows('test.txt')
train = read_rows('train.txt')
with open(f'{ROOT}/data/{DATA}/item_list.txt') as f:
    n_items = sum(1 for _ in f) - 1
n_users = len(full)
assert sorted(full) == list(range(n_users)), 'user ids are not 0..n-1'
mismatch = sum(train[u] != full[u][:-1] for u in range(n_users))
long_users = sum(len(full[u]) > ITEM_LIMIT + 1 for u in range(n_users))
print(f'{DATA}: users={n_users} items={n_items} | train.txt != test.txt minus last item: {mismatch} users'
      f' | users whose paper-protocol target is not their last item: {long_users}', flush=True)


def split(kind):
    """Interaction rows for the graph, target per user, masked items per user."""
    hist, tgt, mask = [], [], []
    for u in range(n_users):
        seq = full[u]
        if kind == 'paper':
            s = seq[:ITEM_LIMIT + 1]
            hist.append(train[u]); tgt.append(s[-1]); mask.append(s[:-1])
        elif kind == 'clean':
            hist.append(train[u]); tgt.append(seq[-1]); mask.append(seq[:-1])
        elif kind == 'valid':
            tr = train[u]
            hist.append(tr[:-1]); tgt.append(tr[-1]); mask.append(tr[:-1])
    return hist, torch.tensor(tgt), mask


class Graph:
    def __init__(self, hist):
        rows = torch.tensor([u for u in range(n_users) for _ in hist[u]], dtype=torch.long)
        cols = torch.tensor([i for u in range(n_users) for i in hist[u]], dtype=torch.long)
        R = torch.sparse_coo_tensor(torch.stack([rows, cols]), torch.ones(len(rows)), (n_users, n_items)).coalesce()
        R = torch.sparse_coo_tensor(R.indices(), torch.ones(R.indices().shape[1]), R.shape).coalesce()  # binary
        du = torch.sparse.sum(R, 1).to_dense()
        di = torch.sparse.sum(R, 0).to_dense()
        du_is = torch.where(du > 0, du.pow(-0.5), torch.zeros_like(du))
        self.di_is = torch.where(di > 0, di.pow(-0.5), torch.zeros_like(di))
        self.di_s = torch.where(di > 0, di.pow(0.5), torch.zeros_like(di))
        idx = R.indices()
        self.R = R
        self.Rn = torch.sparse_coo_tensor(idx, du_is[idx[0]] * self.di_is[idx[1]], R.shape).coalesce()
        self.RnT = self.Rn.t().coalesce()
        self.V = None
        self._dense = R.to_dense() if n_users * n_items <= 6e7 else None

    def rows(self, ub):
        if self._dense is not None:
            return self._dense[ub]
        return self.R.index_select(0, ub).to_dense()

    def P(self, x):  # x @ Rn^T Rn  (item-item graph filter)
        return torch.sparse.mm(self.RnT, torch.sparse.mm(self.Rn, x.t())).t()

    def svd(self, kmax):
        if n_users * n_items <= 6e7:
            _, _, Vh = torch.linalg.svd(self.Rn.to_dense(), full_matrices=False)
            self.V = Vh[:kmax].t().contiguous()
        else:
            _, _, V = torch.svd_lowrank(self.Rn, q=kmax + 16, niter=8)
            self.V = V[:, :kmax].contiguous()

    def M(self, x, k):  # ideal low-pass: x D^-1/2 V_k V_k^T D^1/2
        V = self.V[:, :k]
        return ((x * self.di_is) @ V) @ V.t() * self.di_s

    def propagate(self, Eu, Ei, layers=3):  # LightGCN propagation, mean over layers 0..L
        us, its, u, i = [Eu], [Ei], Eu, Ei
        for _ in range(layers):
            u, i = torch.sparse.mm(self.Rn, i), torch.sparse.mm(self.RnT, u)
            us.append(u); its.append(i)
        return torch.stack(us).mean(0), torch.stack(its).mean(0)


def ode(y, f, T, K, method):
    h, states = T / K, []
    for _ in range(K):
        if method == 'euler':
            y = y + h * f(y)
        else:  # classic RK4; any 4-stage order-4 RK gives the same result on a linear ODE
            k1 = f(y); k2 = f(y + 0.5 * h * k1); k3 = f(y + 0.5 * h * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        states.append(y)
    return states


def bspm(g, r, c):
    blur = g.P(r)                                       # Euler, T_b = K_b = 1:  r + (rP - r)
    idl = g.M(r, c['k']) if c['beta'] > 0 else 0.0      # Euler, T_idl = K_idl = 1
    y0 = blur + c['beta'] * idl if c['final_sharpening'] else blur
    sharp = ode(y0, lambda y: -g.P(y), c['T_s'], c['K_s'], c['solver'])
    out = torch.stack([blur] + sharp).mean(0) if c['t_point'] else sharp[-1]
    if not c['final_sharpening']:
        out = out + c['beta'] * idl
    return out


def gfcf(g, r, c):
    return g.P(r) + c['alpha'] * g.M(r, c['k'])


DISC = 1.0 / torch.log2(torch.arange(2, max(KS) + 2).float())


def evaluate(score_rows, tgt, mask):
    hit = {k: 0.0 for k in KS}
    nd = {k: 0.0 for k in KS}
    for s in range(0, n_users, BATCH):
        ub = torch.arange(s, min(s + BATCH, n_users))
        S = score_rows(ub).clone()
        rr = torch.cat([torch.full((len(mask[u]),), j, dtype=torch.long) for j, u in enumerate(ub.tolist())])
        cc = torch.cat([torch.tensor(mask[u], dtype=torch.long) for u in ub.tolist()])
        S[rr, cc] = -float('inf')
        match = (S.topk(max(KS), dim=1).indices == tgt[ub].unsqueeze(1)).float()
        for k in KS:
            hit[k] += match[:, :k].sum().item()
            nd[k] += (match[:, :k] * DISC[:k]).sum().item()
    res = {f'HR@{k}': hit[k] / n_users for k in KS}
    res.update({f'NDCG@{k}': nd[k] / n_users for k in KS})
    return res


def fmt(res):
    return '  '.join(f'{k}={v:.4f}' for k, v in res.items())


K_GRID = [k for k in (64, 128, 256, 448) if k <= min(n_users, n_items)]
GFCF_GRID = [dict(k=k, alpha=a) for k in K_GRID for a in (0.0, 0.1, 0.3, 0.5, 1.0)]
BSPM_GRID = []
for solver, T_s, beta, fs, tp in itertools.product(('euler', 'rk4'), (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
                                                   (0.0, 0.1, 0.2, 0.3, 0.5), (True, False), (False, True)):
    for k in (K_GRID if beta > 0 else K_GRID[:1]):
        BSPM_GRID.append(dict(solver=solver, K_s=1, T_s=T_s, beta=beta, k=k, final_sharpening=fs, t_point=tp))

t0 = time.time()
# ---- tune GF-CF and BSPM on the validation split (the test item is never seen) ----
hist, tgt_v, mask_v = split('valid')
gv = Graph(hist)
gv.svd(max(K_GRID))
best = {}
for name, fn, grid in (('gfcf', gfcf, GFCF_GRID), ('bspm', bspm, BSPM_GRID)):
    scored = []
    for c in grid:
        res = evaluate(lambda ub: fn(gv, gv.rows(ub), c), tgt_v, mask_v)
        scored.append((res['NDCG@20'], res, c))
    scored.sort(key=lambda x: -x[0])
    best[name] = scored[0][2]
    print(f'[valid] {name}: {len(grid)} configs tried, best {scored[0][2]} -> {fmt(scored[0][1])}', flush=True)
print(f'tuning took {time.time() - t0:.0f}s', flush=True)

# ---- score everything on the test item, both protocols ----
mf = torch.load(f'{ROOT}/src/mf/mf-{DATA}-64.pth.tar', map_location='cpu')
lgn = torch.load(f'{ROOT}/src/lgn/lgn-{DATA}-64.pth.tar', map_location='cpu')
mf_u, mf_i = mf['embedding_user.weight'].float(), mf['embedding_item.weight'].float()
lg_u, lg_i = lgn['embedding_user.weight'].float(), lgn['embedding_item.weight'].float()

table = {}
for proto in ('paper', 'clean'):
    hist, tgt, mask = split(proto)
    g = Graph(hist)
    g.svd(max(K_GRID))
    pu, pi = g.propagate(lg_u, lg_i, layers=3)
    scorers = {
        'mf_shipped': lambda ub: mf_u[ub] @ mf_i.t(),
        'lgn_shipped_ego (TokenRec input)': lambda ub: lg_u[ub] @ lg_i.t(),
        'lgn_propagated_3layers': lambda ub: pu[ub] @ pi.t(),
        'gfcf_tuned': lambda ub: gfcf(g, g.rows(ub), best['gfcf']),
        'bspm_tuned': lambda ub: bspm(g, g.rows(ub), best['bspm']),
    }
    for name, fn in scorers.items():
        table.setdefault(name, {})[proto] = evaluate(fn, tgt, mask)

print(f'\n{DATA} test results (paper protocol | clean protocol)')
for name, r in table.items():
    print(f'{name:34s} {fmt(r["paper"])}  |  {fmt(r["clean"])}')
os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/step1_{DATA}.json', 'w') as f:
    json.dump({'data': DATA, 'best': best, 'table': table, 'long_users': long_users,
               'seconds': time.time() - t0}, f, indent=1)
print(f'saved {OUT}/step1_{DATA}.json  total {time.time() - t0:.0f}s')
