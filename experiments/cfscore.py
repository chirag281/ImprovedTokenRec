"""CF scorers shared by the experiment scripts: LightGCN (propagated 3 layers) and BSPM, plus helpers.

Every scorer uses the train.txt graph only, so a user's last (test) item is never seen.
"""
import os

import torch

import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root (the folder above experiments/)
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
# Step 1's best BSPM setting on LastFM, picked on a validation split that held out each user's last train item.
BSPM_BEST = dict(solver='rk4', K_s=1, T_s=1.0, beta=0.0, final_sharpening=True, t_point=False)


def bspm_config(data):
    """The dataset's validation-tuned BSPM setting (tune_bspm.py), or step 1's LastFM setting."""
    path = f'{RESULTS}/bspm_best_{data}.json'
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)['best']
    return dict(BSPM_BEST)


def read_rows(data, name):
    """Item lists per user from a TokenRec data file, indexed by user id."""
    with open(f'{ROOT}/data/{data}/{name}') as f:
        rows = [[int(x) for x in line.split()] for line in f if line.strip()]
    assert [r[0] for r in rows] == list(range(len(rows))), f'{name}: user ids are not 0..n-1'
    return [r[1:] for r in rows]


def count_items(data):
    with open(f'{ROOT}/data/{data}/item_list.txt') as f:
        return sum(1 for _ in f) - 1  # header line


def mask_rows(lists, ub, n_items):
    """Bool [len(ub), n_items], True at every item of lists[u] for u in ub."""
    ub = ub.tolist()
    m = torch.zeros(len(ub), n_items, dtype=torch.bool)
    rows = [j for j, u in enumerate(ub) for _ in lists[u]]
    cols = [i for u in ub for i in lists[u]]
    if rows:
        m[torch.tensor(rows), torch.tensor(cols)] = True
    return m


def lgn_embeddings(data, name='lgnprop'):
    """LightGCN vectors after 3 layers of propagation: lgnprop = the shipped weights propagated
    (experiments/make_cf_embeddings.py); lgnho = trained without each user's last train item (train_lgn.py)."""
    ck = torch.load(f'{ROOT}/src/{name}/{name}-{data}-64.pth.tar', map_location='cpu')
    return ck['embedding_user.weight'].float(), ck['embedding_item.weight'].float()


class Graph:
    """Normalised user-item graph of the given histories, for BSPM."""

    def __init__(self, hist, n_items):
        n_users = len(hist)
        rows = torch.tensor([u for u in range(n_users) for _ in hist[u]], dtype=torch.long)
        cols = torch.tensor([i for u in range(n_users) for i in hist[u]], dtype=torch.long)
        R = torch.sparse_coo_tensor(torch.stack([rows, cols]), torch.ones(len(rows)), (n_users, n_items)).coalesce()
        R = torch.sparse_coo_tensor(R.indices(), torch.ones(R.indices().shape[1]), R.shape).coalesce()  # binary
        du, di = torch.sparse.sum(R, 1).to_dense(), torch.sparse.sum(R, 0).to_dense()
        du_is = torch.where(du > 0, du.pow(-0.5), torch.zeros_like(du))
        di_is = torch.where(di > 0, di.pow(-0.5), torch.zeros_like(di))
        idx = R.indices()
        self.R = R
        self.Rn = torch.sparse_coo_tensor(idx, du_is[idx[0]] * di_is[idx[1]], R.shape).coalesce()
        self.RnT = self.Rn.t().coalesce()

    def rows(self, ub):
        return self.R.index_select(0, ub).to_dense()

    def P(self, x):  # x @ Rn^T Rn, the item-item graph filter
        return torch.sparse.mm(self.RnT, torch.sparse.mm(self.Rn, x.t())).t()


def bspm_rows(g, ub, c=BSPM_BEST):
    """BSPM scores for users ub: blur with one Euler step of the graph filter, then sharpen with an ODE solver."""
    if c['beta'] > 0 or not c['final_sharpening'] or c['t_point']:
        raise NotImplementedError('only the step 1 setting is implemented here')
    y = g.P(g.rows(ub))  # blurring: Euler, T_b = K_b = 1
    h, f = c['T_s'] / c['K_s'], (lambda v: -g.P(v))
    for _ in range(c['K_s']):
        if c['solver'] == 'euler':
            y = y + h * f(y)
        else:  # classic RK4
            k1 = f(y)
            k2 = f(y + 0.5 * h * k1)
            k3 = f(y + 0.5 * h * k2)
            k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def zscore(S, mask):
    """Per-row z-scores over the entries where mask is False; masked entries become 0."""
    Sm = S.masked_fill(mask, float('nan'))
    mean = torch.nanmean(Sm, dim=1, keepdim=True)
    std = torch.nanmean((Sm - mean) ** 2, dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    return ((S - mean) / std).masked_fill(mask, 0.0)
