#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks of statements in the paper's running text that no table carries (review 20). Archive-only, post hoc, descriptive.

    python3 code/paper/prose_checks.py [--root <extracted archive>]      (about one minute; writes nothing, prints a report)

It reads per_user/*.npz, grids/, logs/ and results/x/aa/aa7_numbers.json of the archive and takes select, select_wp and boot unchanged
from code/paper/make_tables_v4.py. Sections:
  1. share of >=365d reporting users whose preceding popularity window lies entirely after the cut T, per window length
     (Section 3: counting only before T would leave these windows empty);
  2. training length of every backbone behind the tables: selected (best) epoch, last epoch, whether the 25-epoch cap was reached, and the
     selection-half Hit@10 of users with gaps <30 days at the selected epoch against its maximum over the run;
  3. selected hyperparameters that lie on a boundary of their grid;
  4. WindowPop with the window that is best for the >=365d reporting users (an oracle no method may use) against TRIP;
  5. identities: the z(c) score form against no popularity, DG-zero against the ID-only backbone;
  6. balance of the two halves and the Toys selection objective.
None of this was registered; it documents the reviewer's checks and the sources of the corresponding sentences.
"""
import os, re, ast, sys, json, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(os.path.dirname(HERE))); ap.add_argument('--json', default='')
args = ap.parse_args(); A = args.root
tree = ast.parse(open(os.path.join(A, 'code/paper/make_tables_v4.py')).read())
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ('boot', 'as4', 'select', 'select_wp'))
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in ('BUCKETS', 'NS', 'B') for t in n.targets))]
ns = {'np': np}; exec(compile(ast.Module(body=keep, type_ignores=[]), 'v4', 'exec'), ns)
boot, as4, select, select_wp, BUCKETS, NS = (ns[k] for k in ('boot', 'as4', 'select', 'select_wp', 'BUCKETS', 'NS'))
DS = ['video_games', 'cds_vinyl', 'movies_tv', 'kindle_store', 'grocery', 'toys_games', 'sports_outdoors']
BL = ['office_products', 'pet_supplies', 'cell_phones', 'electronics']
L = lambda rel: dict(np.load(os.path.join(A, rel), allow_pickle=False))
OUT = {}


def P(*a):
    print(*a)


# ---------------- 1. windows that would be empty when counting only before T ----------------
P('# 1. Share (%) of >=365d reporting users whose preceding window starts at or after the cut T')
a7 = json.load(open(os.path.join(A, 'results/x/aa/aa7_numbers.json'))); OUT['empty_window_share'] = {}
for Ld in (7, 14, 30, 60, 90, 180):
    row = []
    for t in DS:
        z = L(f'per_user/{t}.npz'); m = z['bucket'] == '>365d'; rt = z['return_time'][m].astype(float); t0 = float(z['block_origin'])
        p = (rt - t0) // (Ld * 86400); row.append(100 * float(((t0 + (p - 1) * Ld * 86400) >= a7[t]['T']).mean()))
    OUT['empty_window_share'][Ld] = dict(zip(DS, row))
    P(f'  L={Ld:3d} days: ' + ' '.join(f'{x:5.1f}' for x in row) + f'   range {min(row):.1f}-{max(row):.1f}')

# ---------------- 2. training lengths ----------------
P('\n# 2. Training length (cap 25 epochs, patience 5): selected epoch / last epoch / cap reached; <30d selection-half Hit@10 at the selected epoch vs its maximum')


def run(rel):
    p = os.path.join(A, 'logs', rel)
    if not os.path.exists(p):
        return None
    s = open(p, errors='ignore').read()
    sel = [int(m.group(1)) for m in re.finditer(r'VALSEL ep(\d+)', s)]; eps = [int(m.group(1)) for m in re.finditer(r'Epoch\s+(\d+)/', s)]
    cap = re.search(r'Epoch\s+\d+/(\d+)', s); sh = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r'PERBUCKET ep(\d+) .*?short=([\d.]+)', s)}
    if not sel or not eps:
        return None
    b = sel[-1]
    return dict(best=b, last=max(eps), cap=int(cap.group(1)), cap_reached=max(eps) >= int(cap.group(1)) and 'Early stopping' not in s,
                short_at_best=sh.get(b), short_max=max(sh.values()) if sh else None)


def blind_dir(t):
    return {'office_products': 'w', 'pet_supplies': 'w', 'cell_phones': 'x/xb', 'electronics': 'x/y'}[t]


RUNS = {}
for t in DS:
    RUNS[f'{t} | ID-only SASRec'] = f'final/{t}_vs_bb.log'; RUNS[f'{t} | hybrid SASRec'] = f'final/{t}_vs_bbtext.log'
    RUNS[f'{t} | text-only SASRec seed 1'] = f'rev/{t}_textonly.log'
    RUNS[f'{t} | ID-only GRU4Rec'] = f'w/{t}_gru_bb_train.log'; RUNS[f'{t} | hybrid GRU4Rec'] = f'w/{t}_gru_bbtext_train.log'
for t in ('cds_vinyl', 'video_games', 'movies_tv'):
    for sd in (2, 3):
        RUNS[f'{t} | text-only SASRec seed {sd}'] = f'x/ab/{t}_textonly_seed{sd}.log'
for t in BL:
    RUNS[f'{t} | ID-only SASRec'] = f'{blind_dir(t)}/{t}_vs_bb_train.log'; RUNS[f'{t} | hybrid SASRec'] = f'{blind_dir(t)}/{t}_vs_bbtext_train.log'
    RUNS[f'{t} | text-only SASRec seed 1'] = f'x/ac/{t}_textonly.log'
OUT['training'] = {}
for kind in ('ID-only SASRec', 'hybrid SASRec', 'text-only SASRec', 'ID-only GRU4Rec', 'hybrid GRU4Rec'):
    rs = {k: run(v) for k, v in RUNS.items() if kind in k}; rs = {k: v for k, v in rs.items() if v}
    OUT['training'].update(rs)
    capped = [k.split(' | ')[0] + (' ' + k.split('seed ')[1] if 'seed' in k and not k.endswith('seed 1') else '') for k, v in rs.items() if v['cap_reached']]
    P(f"  {kind}: {len(rs)} runs, selected epoch {min(v['best'] for v in rs.values())}-{max(v['best'] for v in rs.values())}, "
      f"last epoch {min(v['last'] for v in rs.values())}-{max(v['last'] for v in rs.values())}, cap reached in {len(capped)}: {capped}")
    for k, v in rs.items():
        g = (v['short_max'] / v['short_at_best'] - 1) * 100 if v['short_at_best'] else float('nan')
        P(f"      {k:44s} selected {v['best']:2d}, last {v['last']:2d}{' (cap)' if v['cap_reached'] else ''}; <30d Hit@10 {v['short_at_best']:.4f} at the selected epoch, max {v['short_max']:.4f} (+{g:.0f}%)")

# ---------------- 3. grid boundaries ----------------
P('\n# 3. Selected hyperparameters on a boundary of their grid (extended grid unless stated)')
OUT['grid_edges'] = {}
for nm, pat in (('TRIP, extended grid', 'grids/tripshort/{t}_tripshort.npz'), ('TRIP-text, extended grid', 'grids/trip_text/{t}_textcal1s.npz'),
                ('TRIP, original grid', 'grids/trip_original_grid/{t}_trip1.npz')):
    rows = []
    for t in DS + BL:
        z = L(pat.format(t=t)); _, s_, W_, ws = select(z); rows.append((t, s_, W_, ws['short'], ws['>365d']))
    g = L(pat.format(t=DS[0])); smax, Lmin, wpos = float(g['scales'].max()), int(g['windows'].min()), float(sorted(g['grid'])[1])
    e = dict(s_at_max=[r[0] for r in rows if r[1] == smax], L_at_min=[r[0] for r in rows if r[2] == Lmin], wlong_smallest_positive=[r[0] for r in rows if r[4] == wpos])
    OUT['grid_edges'][nm] = e
    P(f"  {nm}: s={smax:g} (largest) on {len(e['s_at_max'])} of 11 ({sum(x in DS for x in e['s_at_max'])} of the 7 development categories); "
      f"L={Lmin} (shortest) on {len(e['L_at_min'])} ({sum(x in DS for x in e['L_at_min'])}); w_long={wpos:g} (smallest positive) on {len(e['wlong_smallest_positive'])} ({sum(x in DS for x in e['wlong_smallest_positive'])})")
wp = {t: int(select_wp(L(f'grids/windowpop/{t}_windowpop_short_hits.npz'), L(f'per_user/{t}.npz')['target'])[1]) for t in DS + BL}
OUT['grid_edges']['WindowPop, extended grid'] = wp
P(f"  WindowPop, extended grid: 7 days (shortest) on {sum(v == 7 for v in wp.values())} of 11 ({sum(wp[t] == 7 for t in DS)} of 7)")

# ---------------- 4. oracle-window WindowPop ----------------
P('\n# 4. WindowPop at the window that is best for the >=365d reporting users (oracle) vs TRIP at its selected configuration (x1e-3, paired 95% interval)')
OUT['oracle_windowpop'] = {}
for t in DS + BL:
    z = L(f'grids/windowpop/{t}_windowpop_short_hits.npz'); m = L(f'per_user/{t}.npz'); k = m['bucket'] == '>365d'; assert (z['rep_target'] == m['target']).all()
    per = [float(z['rep_hit'][k, i].mean()) for i in range(len(z['windows']))]; io = int(np.argmax(per)); d = boot(m['trip'][k].astype(float) - z['rep_hit'][k, io].astype(float))
    OUT['oracle_windowpop'][t] = dict(by_window=dict(zip(map(int, z['windows']), per)), oracle_L=int(z['windows'][io]), oracle=per[io], selected=float(m['windowpop'][k].mean()),
                                      trip=float(m['trip'][k].mean()), trip_minus_oracle=[1000 * x for x in d[:3]])
    P(f"  {t:16s} WindowPop by window " + ' '.join(f'{int(w)}:{p:.4f}' for w, p in zip(z['windows'], per)) + f" | oracle L={int(z['windows'][io])} {per[io]:.4f} | TRIP {m['trip'][k].mean():.4f} | "
      f"TRIP - oracle {1000 * d[0]:+.1f} [{1000 * d[1]:+.1f},{1000 * d[2]:+.1f}]")
P(f"  TRIP above the oracle-window WindowPop with an interval excluding zero on {sum(v['trip_minus_oracle'][1] > 0 for v in OUT['oracle_windowpop'].values())} of 11 categories")

# ---------------- 5. identities ----------------
P('\n# 5. Identities among per-user outcomes (all reporting users)')
same_z = [t for t in DS if (L(f'per_user/{t}_extra.npz')['trip_raw_z_original_grid'] == L(f'per_user/{t}_extra.npz')['trip_no_pop_original_grid']).all()]
same_dg = [t for t in DS if (L(f'per_user/{t}_extra.npz')['final_dgzero'][L(f'per_user/{t}.npz')['bucket'] == '>365d'] == L(f'per_user/{t}.npz')['id_backbone'][L(f'per_user/{t}.npz')['bucket'] == '>365d']).all()]
OUT['identities'] = dict(rawz_equals_no_pop=same_z, dgzero_equals_backbone_ge365=same_dg)
P(f'  z(c) score form identical to no popularity (the selection sets every weight to 0) on: {same_z}')
P(f'  DG-zero identical to the ID-only backbone for >=365d users on: {same_dg}')

# ---------------- 6. halves and the Toys objective ----------------
P('\n# 6. Halves and the Toys selection objective')
bal = {t: 100 * max(abs(float((L(f'grids/tripshort/{t}_tripshort.npz')['val_bucket'] == b).mean()) - float((L(f'grids/tripshort/{t}_tripshort.npz')['rep_bucket'] == b).mean())) for b in BUCKETS) for t in DS + BL}
OUT['halves_max_bucket_share_gap_pp'] = bal
P(f'  largest difference of a gap-bucket share between the halves: {max(bal.values()):.2f} percentage points ({max(bal, key=bal.get)})')
z = L('grids/tripshort/toys_games_tripshort.npz'); vh, rh, vb, rb = as4(z['val_hit']), as4(z['rep_hit']), z['val_bucket'], z['rep_bucket']
first = lambda acc: int(np.flatnonzero(np.asarray(acc) >= np.max(acc) - 1e-12)[0]); toys = {}
for wi, W_ in enumerate(z['windows']):
    best = None
    for si in range(len(z['scales'])):
        g = first([np.mean([vh[vb == b, si, wi, g_].mean() for b in NS]) for g_ in range(len(z['grid']))])
        sc = float(np.mean([vh[vb == b, si, wi, g].mean() for b in NS]))
        if best is None or sc > best[0]:
            best = (sc, float(rh[rb == '>365d', si, wi, g].mean()))
    toys[int(W_)] = best
OUT['toys_objective'] = toys
P('  Toys: selection objective / >=365d reporting Hit@10 per window: ' + '; '.join(f'{w}d {a:.5f} / {b:.4f}' for w, (a, b) in toys.items()))
if args.json:
    json.dump(OUT, open(args.json, 'w'), indent=1)
