"""Phase 9 summary: 3-seed means of the order-aware method, read from compare_runs JSON files.

Prints, per dataset and history cap: each model's HR@20 / NDCG@20 on the paper's test and the clean test (our two
variants as 3-seed mean, sd and per-seed values), the per-seed effect of distillation, and each seed against the
authors' released model and the re-run baselines, with 95% paired bootstrap intervals (* = interval excludes 0).
Also prints ours against the numbers the TokenRec paper reports (Tables II and III), which have no intervals.

Usage: python summarize_p9.py   (run inside experiments/results)
"""
import json
import statistics as st

KD = ['_kd_recent', '_kd_recent_s2025', '_kd_recent_s2026']
CTRL = ['_maskknown_recent', '_maskknown_recent_s2025', '_maskknown_recent_s2026']
RUNS = ['_authors'] + KD + CTRL
OTHERS = ['_authors', 'LightGCN alone', 'BSPM alone', 'sasrec']
M = ('HR@20', 'NDCG@20')
# TokenRec paper, HR@20 / NDCG@20 at history 100: TokenRec's row, and the best of its 16 baselines per metric
PAPER = {'LastFM': ((0.0936, 0.0348), (0.0786, 0.0319)), 'Beauty': ((0.0615, 0.0276), (0.0606, 0.0259)),
         'Clothing': ((0.0240, 0.0112), (0.0227, 0.0110))}


def fmt(r):  # (mean, lo, hi)
    star = '*' if r[1] > 0 or r[2] < 0 else ' '
    return f'{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]{star}'


def diff(boot, a, b, m):  # a minus b, from whichever order the pair was stored in
    if f'{a} vs {b}' in boot:
        return boot[f'{a} vs {b}'][m]
    mean, lo, hi = boot[f'{b} vs {a}'][m]
    return (-mean, -hi, -lo)


for cap in ('_cap100', ''):
    for d in ('LastFM', 'Beauty', 'Clothing'):
        name = f'compare_{d}_' + '_'.join(r.strip('_') for r in RUNS) + f'_sasrec{cap}.json'
        try:
            j = json.load(open(name))
        except FileNotFoundError:
            print(f'\n### {d} history {cap[4:] or 50}: missing {name}')
            continue
        s = j['summary']
        print(f'\n### {d}, history {cap[4:] or 50}')
        for kind in ('paper', 'clean'):
            boot = j[f'bootstrap_{kind}']
            print(f'  {kind} test, HR@20 / NDCG@20')
            for o in OTHERS:
                print(f'    {o:24s} {s[o][kind]["HR@20"]:.4f} / {s[o][kind]["NDCG@20"]:.4f}')
            for label, runs in (('ours, distillation', KD), ('ours, no distillation', CTRL)):
                v = {m: [s[r][kind][m] for r in runs] for m in M}
                per = '  '.join(f'{v["HR@20"][i]:.4f}/{v["NDCG@20"][i]:.4f}' for i in range(3))
                print(f'    {label:24s} {st.mean(v["HR@20"]):.4f} / {st.mean(v["NDCG@20"]):.4f}'
                      f'  (sd {st.stdev(v["HR@20"]):.4f} / {st.stdev(v["NDCG@20"]):.4f}; seeds {per})')
            print('    distillation minus none, per seed:')
            for a, b in zip(KD, CTRL):
                print(f'      {a:18s} HR@20 {fmt(diff(boot, a, b, "HR@20"))}  NDCG@20 {fmt(diff(boot, a, b, "NDCG@20"))}')
            for o in OTHERS:
                print(f'    ours minus {o}, per seed (distillation | none), NDCG@20:')
                for a, b in zip(KD, CTRL):
                    print(f'      {fmt(diff(boot, a, o, "NDCG@20"))} | {fmt(diff(boot, b, o, "NDCG@20"))}'
                          f'   HR@20 {fmt(diff(boot, a, o, "HR@20"))} | {fmt(diff(boot, b, o, "HR@20"))}')
        if cap == '_cap100':
            (t_hr, t_nd), (b_hr, b_nd) = PAPER[d]
            for label, runs in (('distillation', KD), ('no distillation', CTRL)):
                hr = st.mean(s[r]['paper']['HR@20'] for r in runs)
                nd = st.mean(s[r]['paper']['NDCG@20'] for r in runs)
                print(f'  vs the TokenRec paper ({label}, 3-seed mean): {hr:.4f} / {nd:.4f} against TokenRec '
                      f'{t_hr} / {t_nd} ({hr / t_hr - 1:+.0%} / {nd / t_nd - 1:+.0%}) and best baseline '
                      f'{b_hr} / {b_nd} ({hr / b_hr - 1:+.0%} / {nd / b_nd - 1:+.0%})')
