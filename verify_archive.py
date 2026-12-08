#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Archive-only verification of the TRIP paper's tables.

    python3 verify_archive.py           point estimates, hit counts, n, block counts, selected hyperparameters, McNemar and B=5,000 p-values
    python3 verify_archive.py --ci      additionally every printed 95% interval, every bold mark and significance star, every Holm dagger
                                        (re-computing each declared Holm family), the printed Holm-adjusted p-values and the B=50,000 and
                                        block p-values (about 10 minutes)
    python3 verify_archive.py --index   runs the default checks and prints the column-by-column table-to-array index (TABLES.md)

Only files inside this archive are read: per_user/*.npz (per-user outcomes), grids/ (selection grids), tables/*.tex (the table
bodies exactly as printed in the paper; tables/HEADERS.json holds their captions and headers) and code/paper/make_tables_v4.py,
code/paper/make_tables_w.py and code/paper/cluster_boot.py, from which select, select_wp, val_score, boot, holm and cboot are taken
unchanged (no other code of those scripts is executed).

Scope and what makes the script fail (exit status 1):
  * every table of the paper is listed in SPEC with its macros, the rows each macro must contain and its number of columns; a missing
    or unexpected row, a row with the wrong number of cells, a missing macro or a missing array is an error;
  * every number printed in a table body must be either checked or declared unchecked with a reason (SPEC 'skip'); an undeclared
    unchecked number is an error. With --ci, every bold mark, star and dagger must be verified; an unverified one is an error;
  * hyperparameters, counts and numbers of users and blocks are compared exactly; rates, differences, intervals and p-values at the
    printed precision; a difference printed without the interval its column promises is an error;
  * re-applying the selection rule to the packaged grids must reproduce the corresponding exported outcomes (SELCHECK: TRIP on both
    window grids in its four weight modes, TRIP-text, WindowPop on both grids, the median-calibration and the two dropout variants);
    the selection grids of the other systems are not packaged, so their exported outcomes are checked only through the tables;
  * tab:mult must declare, row by row, the sizes of the Holm families checked here, and list every table.
Not covered: numbers in the running text, the captions and the figure, except three statements (the joint Holm over 14 in the caption
of tab:main, DecayPop7 vs WindowPop after Holm, TRIP above DecayPop7 on all seven); the data statistics of tab:data taken from the
training logs. tab:cand is checked against results/x/blind_select.json, not against per-user outcomes.
Units: Hit@10 and NDCG as printed (4 decimals); differences in 1e-3; shares in percent.
"""
import os, re, ast, sys, glob, math, json, argparse
import numpy as np

A = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--ci', action='store_true'); ap.add_argument('--index', action='store_true')
ap.add_argument('--root', default=A); ap.add_argument('--only', default='', help='comma-separated table labels (for testing; skips the rest)')
args = ap.parse_args(); A = args.root; ONLY = set(x for x in args.only.split(',') if x)


def _funcs(path, names, consts=(), base=None):
    """Take functions/constants verbatim from a packaged script (no execution of the rest of the script)."""
    tree = ast.parse(open(path).read()); keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
                                                  or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in consts for t in n.targets))]
    ns = dict(base or {}); ns['np'] = np; exec(compile(ast.Module(body=keep, type_ignores=[]), path, 'exec'), ns); return ns


V4 = _funcs(os.path.join(A, 'code/paper/make_tables_v4.py'), ('boot', 'holm', 'as4', 'select', 'select_wp'), ('BUCKETS', 'NS', 'B'))
WF = _funcs(os.path.join(A, 'code/paper/make_tables_w.py'), ('val_score',), (), base=V4)
CB = _funcs(os.path.join(A, 'code/paper/cluster_boot.py'), ('cboot',), ('NB',))
boot, holm, select, select_wp, val_score, cboot = V4['boot'], V4['holm'], V4['select'], V4['select_wp'], WF['val_score'], CB['cboot']
BUCKETS = V4['BUCKETS']; NS_ = V4['NS']

NAME = {'Video Games': 'video_games', 'CDs & Vinyl': 'cds_vinyl', 'Movies & TV': 'movies_tv', 'Kindle Store': 'kindle_store', 'Grocery': 'grocery',
        'Toys & Games': 'toys_games', 'Sports': 'sports_outdoors', 'Sports & Outdoors': 'sports_outdoors', 'Office Products': 'office_products',
        'Pet Supplies': 'pet_supplies', 'Cell Phones': 'cell_phones', 'Electronics': 'electronics'}
VG, CD, MO, KI, GR, TO, SP = DS = ['video_games', 'cds_vinyl', 'movies_tv', 'kindle_store', 'grocery', 'toys_games', 'sports_outdoors']
OF, PE, CP, EL = BL = ['office_products', 'pet_supplies', 'cell_phones', 'electronics']
OP = [OF, PE]
BLIND = set(BL)
FILES = {'m': '{t}.npz', 'x': '{t}_extra.npz', 'r': '{t}_robustness.npz', 's': '{t}_seeds23.npz', 'k': '{t}_ranks.npz', 'c': '{t}_calibration.npz'}
OG = '_original_grid'
_cache = {}


class Missing(Exception):
    pass


def npz(rel):
    if rel not in _cache:
        p = os.path.join(A, rel)
        if not os.path.exists(p):
            raise Missing(rel)
        _cache[rel] = dict(np.load(p, allow_pickle=False))
    return _cache[rel]


def arr(t, ref):
    """ref = '<file>:<key>' (file codes in FILES); returns (values, bucket, new_item) aligned on the same users."""
    f, k = ref.split(':'); z = npz('per_user/' + FILES[f].format(t=t)); m = npz('per_user/' + FILES['m'].format(t=t))
    if k not in z:
        raise Missing(f'per_user/{FILES[f].format(t=t)}:{k}')
    if f == 'r':
        cfg = k.split('_')[0]; return z[k], z[f'{cfg}_bucket'], None
    if f != 'm':
        assert (z['target'] == m['target']).all(), (t, ref)
    return z[k], m['bucket'], m['new_item']


def mask(t, ref, sub):
    v_, b, new = arr(t, ref)
    if sub == 'all':
        return v_, np.ones(len(v_), bool)
    if sub in ('new', 'seen'):
        return v_, (b == '>365d') & (new if sub == 'new' else ~new)
    return v_, b == sub


class Val(float):
    def __new__(cls, x, src, exact=False):
        o = float.__new__(cls, x); o.src = src; o.exact = exact; return o


def H(t, ref, sub='>365d'):
    v_, m = mask(t, ref, sub); return Val(v_[m].mean(), f'mean {ref} [{sub}]')


def C(t, ref, sub='>365d'):
    v_, m = mask(t, ref, sub); return Val(int(v_[m].sum()), f'hits {ref} [{sub}]', True)


def N(t, ref='m:trip', sub='>365d'):
    return Val(int(mask(t, ref, sub)[1].sum()), f'n [{sub}]', True)


def Dv(t, a, b, sub='>365d'):
    va, m = mask(t, a, sub); vb, m2 = mask(t, b, sub); assert (m == m2).all(); return va[m].astype(float) - vb[m].astype(float)


def blocks(t, sub, L, off=0):
    z = npz(f'per_user/{t}.npz'); m = z['bucket'] == sub
    return ((z['return_time'][m] - int(z['block_origin']) + off * 86400) // (L * 86400)).astype(int)


def K(t, L, off=0):
    return Val(len(set(blocks(t, '>365d', L, off))), f'number of {L}-day blocks' + (f' (origin +{off} d)' if off else '') + ' [>365d]', True)


def metric(rank, met):
    rank = rank.astype(float); k_ = int(met.split('@')[1])
    return (rank <= k_).astype(float) if met.startswith('Hit') else np.where(rank <= k_, 1 / np.log2(rank + 1), 0.0)


GRIDS = {'ext': 'grids/tripshort/{t}_tripshort.npz', 'orig': 'grids/trip_original_grid/{t}_trip1.npz', 'text': 'grids/trip_text/{t}_textcal1s.npz',
         'median': 'grids/calibration_median/{t}_median1.npz', 'drop0.1': 'grids/dropout/{t}_drop0.1_trip.npz', 'drop0.5': 'grids/dropout/{t}_drop0.5_trip.npz',
         'wp_ext': 'grids/windowpop/{t}_windowpop_short_hits.npz', 'wp_orig': 'grids/windowpop_original_grid/{t}_windowpop_hits.npz'}


def grid_sel(t, which, mode='two'):
    key = ('grid', t, which, mode)
    if key not in _cache:
        z = npz(GRIDS[which].format(t=t))
        if which.startswith('wp'):
            _cache[key] = select_wp(z, npz(f'per_user/{t}.npz')['target'])     # asserts that the grid's reporting users are the exported ones
        else:
            assert (z['rep_target'] == npz(f'per_user/{t}.npz')['target']).all(), (t, which)
            _cache[key] = select(z, mode=mode)
    return _cache[key]


# ---------- checks ----------
def v(c, x, i=0, src=None, exact=None, ci_only=False):
    return dict(c=c, i=i, kind='v', val=float(x), exact=getattr(x, 'exact', False) if exact is None else exact,
                src=src or getattr(x, 'src', 'derived'), ci_only=ci_only)


def d(c, t, a, b, sub='>365d', ci='user', i=0):
    """Difference a - b (x1e3). ci: 'user' / ('block', L, offset) = printed interval; 'bold' = interval not printed, bold mark only;
    'star' = star instead of bold; None = nothing beyond the point estimate."""
    return dict(c=c, i=i, kind='d', vec=Dv(t, a, b, sub), ci=ci, t=t, sub=sub, src=f'{a} - {b} [{sub}]' + (f', {ci[1]}-day block bootstrap' if isinstance(ci, tuple) else ''))


def hyp(c, t, which, field, mode='two'):
    r = grid_sel(t, which, mode)
    if which.startswith('wp'):
        return v(c, r[1], exact=True, src=f'select_wp(grid {which}).L')
    _, s_, W_, ws = r
    val = {'s': s_, 'L': W_, 'ws': ws['short'], 'wl': ws['>365d']}.get(field, ws.get(field))
    return v(c, val, exact=True, src=f'select(grid {which}, {mode}).{field}')


SPEC = {}


def spec(label, rows, ncols, note='', skip=None, rowkey=None, labels=(0,)):
    """rows: {macro: expected row keys (None: not fixed)}; ncols: cells per row; skip: {column: reason} for printed numbers not checked."""
    def deco(fn):
        SPEC[label] = dict(fn=fn, rows=rows, ncols=ncols, note=note, skip=skip or {}, rowkey=rowkey, labels=labels); return fn
    return deco


def rel(c, i, t, a, b, floor=False):
    ha, hb = round(H(t, a), 4), round(H(t, b), 4)
    return v(c, 100 * (ha / (max(1e-9, hb) if floor else hb) - 1), i=i, src=f'relative gain of rounded mean {a} over rounded mean {b}, %')


SG = lambda ts: [(t, s) for t in ts for s in ('new', 'seen')]
SEEDS = lambda ts: [(t, s) for t in ts for s in ('1', '2', '3')]
LOGS = 'data statistics from the training logs (logs/)'


@spec('tab:data', {'FtabData': DS, 'YtabNewdata': OP, 'ZtabXBdata': [CP], 'ZtabYdata': [EL]}, 8,
      skip={1: LOGS, 2: LOGS, 5: LOGS, 6: LOGS, 7: LOGS})
def _(t, c):
    nv, b, _ = arr(t, 'm:new_item'); m = b == '>365d'
    return [v(3, N(t)), v(4, 100 * float(nv[m].mean()), src='share of new_item [>365d], %')]


@spec('tab:main', {'ZtabZmain': DS}, 10)
def _(t, c):
    return [v(1, H(t, 'm:id_backbone')), v(2, H(t, 'x:final_dgzero')), v(3, H(t, 'm:windowpop')), v(4, H(t, 'm:id_pop')), v(5, H(t, 'x:trip_no_pop' + OG)),
            v(6, H(t, 'm:trip')), v(7, H(t, 'm:trip_text')), d(8, t, 'm:trip', 'm:id_backbone'), rel(8, 3, t, 'm:trip', 'm:id_backbone'), d(9, t, 'm:trip', 'm:windowpop')]


@spec('tab:ablation', {'AAtabAbl': DS}, 6)
def _(t, c):
    return [d(1, t, 'm:trip', 'm:id_pop'), d(2, t, 'm:trip', 'm:trip_no_calibration'), d(3, t, 'm:trip', 'm:trip_no_pop'), d(4, t, 'm:trip', 'm:trip_static_pop'),
            d(5, t, 'm:trip', 'm:trip_per_bucket')]


@spec('tab:subgroup', {'XtabSubgroup': SG(DS), 'ZtabXBsub': SG([CP]), 'ZtabYsub': SG([EL])}, 9,
      rowkey=lambda t, c: (t, 'new' if c[1].startswith('new') else 'seen'))
def _(t, c):
    sub = 'new' if c[1].startswith('new') else 'seen'; f = 'm' if t in BLIND else 'x'
    out = [v(2, N(t, 'm:trip', sub)), v(3, H(t, 'm:id_backbone', sub)), v(5, H(t, f'{f}:id_pop' + OG, sub)),
           v(6, H(t, 'm:windowpop' + OG, sub)), v(7, H(t, f'{f}:trip_no_pop' + OG, sub)), v(8, H(t, 'm:trip' + OG, sub))]
    if t not in BLIND:
        out.append(v(4, max(H(t, f'x:final_{k}', sub) for k in ('dgzero', 'static', 'tvfix')), src='max of mean x:final_dgzero/static/tvfix [' + sub + ']'))
    return out


@spec('tab:robust', {'XtabRobust': DS, 'AAtabRob': [MO, TO]}, 6, note='XtabRobust: original grid; AAtabRob: extended grid')
def _(t, c, macro):
    ext = macro == 'AAtabRob'; g = '' if ext else OG
    out = [d(1, t, 'm:trip' + g, 'm:id_backbone', ci='star'), d(1, t, 'm:trip' + g, 'm:windowpop' + g, ci='star', i=1)]
    for j, cfg in enumerate(('seed2', 'seed3', 'cut0.6', 'cut0.8')):
        tr = f'r:{cfg}_trip' + g; wp = f'r:{cfg}_windowpop' + g
        out += [d(2 + j, t, tr, f'r:{cfg}_id_backbone', ci='star'), d(2 + j, t, tr, wp, ci='star', i=1)]
    return out


@spec('tab:base', {'AAtabBase': DS}, 10)
def _(t, c):
    return [v(1, H(t, 'm:trip')), v(2, H(t, 'm:textknn_pop')), d(3, t, 'm:trip', 'm:textknn_pop'), v(4, H(t, 'm:dropoutnet_pop')), d(5, t, 'm:trip', 'm:dropoutnet_pop'),
            v(6, H(t, 'm:decaypop30')), d(7, t, 'm:trip', 'm:decaypop30'), d(8, t, 'm:decaypop30', 'm:windowpop'), d(9, t, 'm:trip', 'm:trip_decay30')]


@spec('tab:blind', {'YtabNewcat': OP, 'ZtabXBcat': [CP], 'ZtabYcat': [EL], 'ZtabZblind': BL}, 9, note='first three blocks original grid, fourth block (ZtabZblind) extended grid')
def _(t, c, macro):
    g = '' if macro == 'ZtabZblind' else OG
    return [v(1, N(t)), v(2, H(t, 'm:id_backbone')), v(3, H(t, 'm:windowpop' + g)), v(4, H(t, 'm:id_pop' + g)), v(5, H(t, 'm:trip_no_pop' + OG)),
            v(6, H(t, 'm:trip' + g)), d(7, t, 'm:trip' + g, 'm:id_backbone'), rel(7, 3, t, 'm:trip' + g, 'm:id_backbone'), d(8, t, 'm:trip' + g, 'm:windowpop' + g)]


@spec('tab:weights', {'XtabHyper': DS}, 6)
def _(t, c):
    return [hyp(1, t, 'orig', 'L'), hyp(2, t, 'orig', 's'), hyp(3, t, 'orig', 'ws'), hyp(4, t, 'orig', 'wl'), hyp(5, t, 'wp_orig', 'L')]


@spec('tab:all', {'XtabAll': DS}, 7)
def _(t, c):
    a = 'all'
    return [v(1, H(t, 'm:id_backbone', a)), v(2, H(t, 'm:windowpop' + OG, a)), v(3, H(t, 'x:trip_no_pop' + OG, a)), v(4, H(t, 'x:trip_single_w' + OG, a)),
            v(5, H(t, 'm:trip' + OG, a)), d(6, t, 'm:trip' + OG, 'x:trip_single_w' + OG, a)]


@spec('tab:gate', {'VtabGate': DS}, 6)
def _(t, c):
    return [d(1, t, 'x:final_dgzero', 'm:id_backbone'), d(2, t, 'x:final_static', 'm:id_backbone'), d(3, t, 'x:final_tvfix', 'm:id_backbone'),
            d(4, t, 'x:final_tvfixtextalign', 'x:gate_hybrid_backbone'), v(5, H(t, 'x:final_tvfixtextalign'))]


@spec('tab:perbucket', {'XtabPerbucket': DS}, 11)
def _(t, c):
    return [hyp(1, t, 'orig', 'L', 'perbucket'), hyp(2, t, 'orig', 's', 'perbucket')] + [hyp(3 + j, t, 'orig', b, 'perbucket') for j, b in enumerate(BUCKETS)] + [
        v(8, H(t, 'x:trip_per_bucket' + OG)), v(9, H(t, 'x:trip_gated_prior_per_bucket' + OG)), d(10, t, 'x:trip_per_bucket' + OG, 'x:trip_gated_prior_per_bucket' + OG)]


@spec('tab:metrics', {'YtabMetrics': DS + OP, 'ZtabXBmet': [CP], 'ZtabYmet': [EL]}, 5)
def _(t, c):
    out = []
    for j, met in enumerate(('Hit@5', 'Hit@20', 'NDCG@10', 'NDCG@20')):
        r, b, _ = arr(t, 'k:trip' + OG); m = b == '>365d'; mt = metric(r, met)[m]
        out.append(v(1 + j, float(mt.mean()), src=f'{met} from rank k:trip{OG} [>365d]'))
        for i, ref in ((1, 'k:id_backbone'), (2, 'k:windowpop' + OG)):
            out.append(dict(c=1 + j, i=i, kind='d', vec=mt - metric(arr(t, ref)[0], met)[m], ci='bold', t=t, sub='>365d', src=f'{met}: k:trip{OG} - {ref} [>365d]'))
    return out


def _orc(t):
    z = npz(f'per_user/{t}_calibration.npz'); m = z['bucket'] == '>365d'
    return max((float(z[k][m].mean()), float(k.split('_s')[-1])) for k in z if re.fullmatch(r'trip_original_grid_calib_s[\d.]+', k))


@spec('tab:calib', {'YtabCalib': DS}, 9)
def _(t, c):
    o = _orc(t)
    return [v(1, H(t, 'x:trip_no_calibration' + OG)), v(2, H(t, 'c:trip_original_grid_calib_s1')), v(3, H(t, 'c:trip_original_grid_calib_median')),
            hyp(3, t, 'median', 's') | {'i': 1}, v(4, H(t, 'm:trip' + OG)), hyp(4, t, 'orig', 's') | {'i': 1},
            v(5, o[0], src='max over s of mean c:trip_original_grid_calib_s<s> [>365d]'), v(5, o[1], i=1, exact=True, src='argmax s of the oracle'),
            d(6, t, 'm:trip' + OG, 'x:trip_no_calibration' + OG), d(7, t, 'm:trip' + OG, 'c:trip_original_grid_calib_s1'), d(8, t, 'm:trip' + OG, 'c:trip_original_grid_calib_median')]


@spec('tab:dropout', {'YtabDropout': DS}, 7)
def _(t, c):
    vs = {0.1: val_score(npz(GRIDS['drop0.1'].format(t=t))), 0.3: val_score(npz(GRIDS['orig'].format(t=t))), 0.5: val_score(npz(GRIDS['drop0.5'].format(t=t)))}
    pick = max(vs, key=lambda p: (round(vs[p], 12), -abs(p - 0.3)))
    return [v(1, H(t, 'x:trip_dropout0.1')), v(2, H(t, 'm:trip' + OG)), v(3, H(t, 'x:trip_dropout0.5')),
            d(4, t, 'm:trip' + OG, 'x:trip_dropout0.1'), d(5, t, 'm:trip' + OG, 'x:trip_dropout0.5'),
            v(6, pick, exact=True, src='rate with the highest val_score on grids dropout/0.1, trip_original_grid (0.3), dropout/0.5')]


@spec('tab:newabl', {'YtabNewabl': OP, 'ZtabXBabl': [CP], 'ZtabYabl': [EL]}, 10)
def _(t, c):
    return [hyp(1, t, 'orig', 'L'), hyp(2, t, 'orig', 's'), hyp(3, t, 'orig', 'ws'), hyp(4, t, 'orig', 'wl'), hyp(5, t, 'wp_orig', 'L'),
            d(6, t, 'm:trip' + OG, 'm:id_pop' + OG), d(7, t, 'm:trip' + OG, 'm:trip_no_calibration' + OG), d(8, t, 'm:trip' + OG, 'm:trip_no_pop' + OG),
            d(9, t, 'm:trip' + OG, 'm:trip_static_pop' + OG)]


@spec('tab:cluster', {'YtabCluster': DS + OP, 'ZtabXBclu': [CP], 'ZtabYclu': [EL]}, 7)
def _(t, c):
    out = [v(1, K(t, 30)), v(2, K(t, 90))]
    for j, (ref, L) in enumerate((('m:id_backbone', 30), ('m:id_backbone', 90), ('m:windowpop' + OG, 30), ('m:windowpop' + OG, 90))):
        out.append(d(3 + j, t, 'm:trip' + OG, ref, ci=('block', L, 0)))
    return out


@spec('tab:content', {'AAtabContent': DS}, 8)
def _(t, c):
    return [v(1, H(t, 'm:trip')), v(2, H(t, 'm:trip', 'all')), v(3, H(t, 'm:trip_text')), d(4, t, 'm:trip', 'm:trip_text'), v(5, H(t, 'm:trip_text', 'all')),
            v(6, H(t, 'm:unisrec_cal_pop')), d(7, t, 'm:trip', 'm:unisrec_cal_pop')]


@spec('tab:form', {'ZtabForm': DS}, 8)
def _(t, c):
    return [d(1, t, 'm:trip' + OG, 'm:trip_decay30'), d(2, t, 'm:trip' + OG, 'x:trip_raw_z' + OG), d(3, t, 'm:trip' + OG, 'x:trip_log1p' + OG),
            d(4, t, 'x:content_text_only_cal' + OG, 'x:content_text_only' + OG), v(5, H(t, 'x:content_text_only_cal' + OG)),
            d(6, t, 'm:trip' + OG, 'x:content_text_only_cal' + OG), d(7, t, 'x:content_unisrec_cal' + OG, 'x:content_unisrec' + OG)]


@spec('tab:secx', {'XtabSec': DS}, 7)
def _(t, c):
    return [d(1, t, 'x:textknn_pop' + OG, 'x:textknn_no_pop' + OG), d(2, t, 'x:dropoutnet_pop' + OG, 'x:dropoutnet_no_pop' + OG),
            v(3, H(t, 'x:dropoutnet_cal_pop' + OG)), d(4, t, 'x:dropoutnet_cal_pop' + OG, 'x:dropoutnet_pop' + OG),
            d(5, t, 'm:trip' + OG, 'x:dropoutnet_cal_pop' + OG), d(6, t, 'm:trip' + OG, 'x:content_unisrec_cal' + OG)]


@spec('tab:xall', {'AAtabAll': DS}, 12)
def _(t, c):
    a = 'all'; out = [v(1, H(t, 'm:trip', a))]
    for j, ref in enumerate(('m:id_backbone', 'm:windowpop', 'm:id_pop', 'm:textknn_pop', 'm:trip_text')):
        out += [v(2 + 2 * j, H(t, ref, a)), d(3 + 2 * j, t, 'm:trip', ref, a, ci='bold')]
    return out


CANDK = {'Cell Phones & Accessories': 'cell_phones', 'Electronics': 'electronics', 'Arts, Crafts & Sewing': 'arts_crafts', 'Patio, Lawn & Garden': 'patio_lawn',
         'Musical Instruments': 'musical_instruments', 'Tools & Home Improvement': 'tools_home', 'Automotive': 'automotive', 'Home & Kitchen': 'home_kitchen'}


@spec('tab:cand', {'ZtabXBcand': list(CANDK)}, 3, note='candidate statistics of the selection half, computed from the raw data before any model was run; '
      'checked against results/x/blind_select.json (not against per-user outcomes)', rowkey=lambda t, c: c[0].replace('\\&', '&'))
def _(t, c):
    r = json.load(open(os.path.join(A, 'results', 'x', 'blind_select.json')))[CANDK[c[0].replace('\\&', '&')]]
    return [v(1, r['n_sel_365'], exact=True, src='results/x/blind_select.json: n_sel_365'), v(2, 100 * r['new_share_sel_365'], src='results/x/blind_select.json: new_share_sel_365, %')]


@spec('tab:mainorig', {'XtabMain': DS}, 10)
def _(t, c):
    return [v(1, H(t, 'm:id_backbone')), v(2, H(t, 'x:final_dgzero')), v(3, H(t, 'x:final_globalpop')), v(4, H(t, 'm:windowpop' + OG)), v(5, H(t, 'x:id_pop' + OG)),
            v(6, H(t, 'x:trip_no_pop' + OG)), v(7, H(t, 'm:trip' + OG)), d(8, t, 'm:trip' + OG, 'm:id_backbone'), rel(8, 3, t, 'm:trip' + OG, 'm:id_backbone'),
            d(9, t, 'm:trip' + OG, 'm:windowpop' + OG)]


@spec('tab:ablorig', {'XtabAblation': DS}, 7)
def _(t, c):
    g = 'm:trip' + OG
    return [d(1, t, g, 'x:id_pop' + OG), d(2, t, g, 'x:trip_no_calibration' + OG), d(3, t, g, 'x:trip_no_pop' + OG), d(4, t, g, 'x:trip_static_pop' + OG),
            d(5, t, g, 'x:trip_per_bucket' + OG), d(6, t, g, 'x:trip_gated_prior' + OG)]


@spec('tab:gru', {'YtabGru': DS}, 10)
def _(t, c):
    return [v(1, H(t, 'x:gru_id_backbone')), v(2, H(t, 'x:gru_id_pop')), v(3, H(t, 'x:gru_trip_no_pop')), v(4, H(t, 'x:gru_trip')), v(5, H(t, 'm:trip' + OG)),
            d(6, t, 'x:gru_trip', 'x:gru_id_backbone', ci='bold'), rel(6, 1, t, 'x:gru_trip', 'x:gru_id_backbone', floor=True),
            d(7, t, 'x:gru_trip', 'm:windowpop' + OG, ci='bold'), d(8, t, 'x:gru_trip', 'x:gru_id_pop', ci='bold'), d(9, t, 'x:gru_trip', 'x:gru_trip_no_pop', ci='bold')]


@spec('tab:grid', {'ZtabZcmp': DS + BL}, 10)
def _(t, c):
    return [hyp(1, t, 'wp_orig', 'L'), v(2, H(t, 'm:windowpop' + OG)), hyp(3, t, 'wp_ext', 'L'), v(4, H(t, 'm:windowpop')), hyp(5, t, 'orig', 'L'),
            v(6, H(t, 'm:trip' + OG)), hyp(7, t, 'ext', 'L'), v(8, H(t, 'm:trip')), d(9, t, 'm:trip', 'm:trip' + OG)]


@spec('tab:hyp', {'ZtabZhyp': DS + BL}, 13)
def _(t, c):
    return [hyp(1, t, 'ext', 's'), hyp(2, t, 'ext', 'L'), hyp(3, t, 'ext', 'ws'), hyp(4, t, 'ext', 'wl'), hyp(5, t, 'wp_ext', 'L'), v(6, N(t)),
            v(7, C(t, 'm:trip')), v(8, C(t, 'm:windowpop')), v(9, C(t, 'm:id_backbone')), v(10, K(t, 30)),
            d(11, t, 'm:trip', 'm:id_backbone', ci=('block', 30, 0)), d(12, t, 'm:trip', 'm:windowpop', ci=('block', 30, 0))]


PVROWS = {'Movies vs WindowPop (ext.)': (MO, 'm:trip', 'm:windowpop'), 'Movies vs WindowPop (orig.)': (MO, 'm:trip' + OG, 'm:windowpop' + OG),
          'Toys vs ID bb. (ext.)': (TO, 'm:trip', 'm:id_backbone'), 'Electronics: no text (orig.)': (EL, 'm:trip' + OG, 'm:id_pop' + OG),
          'Video Games vs TextKNN (ext.)': (VG, 'm:trip', 'm:textknn_pop'), 'Sports vs TextKNN (ext.)': (SP, 'm:trip', 'm:textknn_pop'),
          'Grocery: no text (ext.)': (GR, 'm:trip', 'm:id_pop')}
BLK = ((14, 0), (30, 0), (30, 15), (60, 0), (90, 0))


def mcnemar(dv):
    b, c_ = int((dv > 0).sum()), int((dv < 0).sum()); n = b + c_
    if n == 0:
        return 1.0
    k_ = min(b, c_); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k_ + 1)) / 2 ** n)


def boot_p(dv, Bn):
    rng = np.random.default_rng(42); n = len(dv)
    bs = np.concatenate([dv[rng.integers(0, n, (500, n))].mean(axis=1) for _ in range(Bn // 500)])
    return max(1.0 / Bn, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


_pc = {}


def P(vec, test, t=None, sub='>365d', key=None):
    """p-value of a paired difference vector: 'user' (B=5,000), 'b50k', 'mcnemar' or ('block', L, offset)."""
    k_ = (key, test) if key is not None else None
    if k_ is not None and k_ in _pc:
        return _pc[k_]
    if test == 'user':
        p = boot(vec)[3]
    elif test == 'b50k':
        p = boot_p(vec, 50000)
    elif test == 'mcnemar':
        p = mcnemar(vec)
    else:
        p = cboot(vec, blocks(t, sub, test[1], test[2]))[3]
    if k_ is not None:
        _pc[k_] = p
    return p


@spec('tab:pvals', {'AAtabP': list(PVROWS)[:4], 'ABtabP': list(PVROWS)[4:]}, 11, rowkey=lambda t, c: c[0])
def _(t, c):
    t_, a, b = PVROWS[c[0]]; dv = Dv(t_, a, b); src = f'{a} - {b} [>365d]'
    out = [v(1, 1000 * dv.mean(), src=src), v(2, 0, ci_only=True, src='Holm-adjusted user-bootstrap p in the registered family (FAMILIES)'),
           v(3, mcnemar(dv), src='exact McNemar p of ' + src), v(4, P(dv, 'user', key=('pv', c[0])), src='user bootstrap p, B=5,000')]
    out.append(v(5, P(dv, 'b50k') if args.ci else 0, ci_only=True, src='user bootstrap p, B=50,000'))
    for j, (L, off) in enumerate(BLK):
        out += [v(6 + j, P(dv, ('block', L, off), t_) if args.ci else 0, ci_only=True, src=f'{L}-day block bootstrap p' + (f' (origin +{off} d)' if off else '')),
                v(6 + j, K(t_, L, off), i=1)]
    return out


@spec('tab:seeds', {'ABtabSeeds': SEEDS([CD, VG, MO])}, 6, rowkey=lambda t, c: (t, c[1].strip()))
def _(t, c):
    s_ = c[1].strip(); f, sfx = ('m', '') if s_ == '1' else ('s', f'_seed{s_}')
    return [v(2, H(t, f'{f}:trip{sfx}')), v(3, H(t, f'{f}:trip_text{sfx}')), d(4, t, f'{f}:trip{sfx}', f'{f}:trip_text{sfx}'),
            d(5, t, f'{f}:trip{sfx}', f'{f}:trip_text{sfx}', 'all'), v(1, int(s_), exact=True, src='seed')]


@spec('tab:bucket', {'ABtabBucket': DS}, 6)
def _(t, c):
    return [d(1 + j, t, 'm:trip', 'm:trip_text', b) for j, b in enumerate(BUCKETS)]


@spec('tab:decay', {'ABtabDecay': DS}, 7)
def _(t, c):
    out = [v(1, H(t, 'm:windowpop')), v(2, H(t, 'm:decaypop30')), v(3, H(t, 'm:decaypop7')), d(4, t, 'm:decaypop7', 'm:windowpop'), d(5, t, 'm:trip', 'm:decaypop7')]
    if t in (MO, TO):                                                          # caption: TRIP - TRIP-decay7 for Movies and Toys only
        out.append(d(6, t, 'm:trip', 'x:trip_decay7'))
    elif c[6].strip() != '---':
        out.append(v(6, float('nan'), src='must be --- (caption: Movies and Toys only)'))
    return out


FLIP = {('TextKNN (7 tests)', 'Video Games'): (VG, 'm:trip', 'm:textknn_pop'), ('ablations (35 tests)', 'Grocery, no text'): (GR, 'm:trip', 'm:id_pop')}


@spec('tab:flip', {'ACtabFlip': list(FLIP)}, 6, rowkey=lambda t, c: (c[0], c[1]))
def _(t, c):
    t_, a, b = FLIP[(c[0], c[1])]; fam_n = int(re.search(r'\((\d+) tests\)', c[0]).group(1))
    return [v(2, 1000 * Dv(t_, a, b).mean(), src=f'{a} - {b} [>365d]'), v(0, fam_n, exact=True, src='family size (FAMILIES)', ci_only=True)] + [
        v(3 + j, 0, ci_only=True, src=f'Holm-adjusted {nm} p in the family (FAMILIES)') for j, nm in enumerate(('B=5,000', 'McNemar', 'B=50,000'))]


@spec('tab:bseeds', {'ACtabBucketSeeds': SEEDS([VG, CD, MO])}, 7, rowkey=lambda t, c: (t, c[1].strip()))
def _(t, c):
    s_ = c[1].strip(); f, sfx = ('m', '') if s_ == '1' else ('s', f'_seed{s_}')
    return [d(2 + j, t, f'{f}:trip{sfx}', f'{f}:trip_text{sfx}', b, ci='bold') for j, b in enumerate(BUCKETS)] + [v(1, int(s_), exact=True, src='seed')]


@spec('tab:decay7', {'ACtabDecay': [VG, CD]}, 8)
def _(t, c):
    return [v(1, H(t, 'm:decaypop7')), v(2, H(t, 'm:trip')), v(3, H(t, 'x:trip_decay7')), d(4, t, 'x:trip_decay7', 'm:trip'),
            v(5, H(t, 'm:trip_text')), v(6, H(t, 'x:trip_text_decay7')), d(7, t, 'x:trip_text_decay7', 'm:trip_text')]


@spec('tab:blindtext', {'ACtabBlind': BL}, 9)
def _(t, c):
    return [v(1, N(t)), v(2, H(t, 'm:id_backbone')), v(3, H(t, 'm:windowpop')), v(4, H(t, 'm:trip')), v(5, H(t, 'm:trip_text')),
            d(6, t, 'm:trip_text', 'm:id_backbone'), d(7, t, 'm:trip_text', 'm:windowpop'), d(8, t, 'm:trip', 'm:trip_text')]


@spec('tab:ties', {'ACtabTies': [VG, MO]}, 10)
def _(t, c):
    return [v(1, H(t, 'm:trip')), v(2, H(t, 'x:trip_tie_optimistic')), v(3, H(t, 'x:trip_tie_pessimistic')), v(4, H(t, 'm:windowpop')),
            v(5, H(t, 'x:windowpop_tie_pessimistic')), d(6, t, 'x:trip_tie_pessimistic', 'x:windowpop_tie_pessimistic'),
            v(7, H(t, 'x:trip_full_stream')), v(8, H(t, 'x:windowpop_full_stream')), d(9, t, 'x:trip_full_stream', 'x:windowpop_full_stream')]


B2 = {'TRIP $-$ TRIP-text': ('m:trip', 'm:trip_text'), 'TRIP-text $-$ WindowPop': ('m:trip_text', 'm:windowpop'), 'TRIP $-$ DecayPop7': ('m:trip', 'm:decaypop7')}


def _tie_credit(z, half, rule):
    g, e, r = z[f'{half}_g'].astype(float), z[f'{half}_e'].astype(float), z[f'{half}_rank']   # g is capped at 10, e is given where g < 10, rank is capped at 11
    return (r <= 10).astype(float) if rule == 'index' else (g < 10).astype(float) if rule == 'optimistic' else np.where(g < 10, np.clip((10 - g) / np.maximum(e, 1), 0, 1), 0.0)


def _ties(t):
    """WindowPop under three tie rules (stage AE-0): the window is re-selected on the selection half under each rule by the WindowPop criterion."""
    if ('ties', t) not in _cache:
        z = npz(f'grids/windowpop_ties/{t}_windowpop_ties.npz'); m = npz(f'per_user/{t}.npz'); assert (z['rep_target'] == m['target']).all(), t
        wins = [int(w) for w in z['windows']]; vb = z['val_bucket']; out = {}
        for rule in ('index', 'expected', 'optimistic'):
            cv, cr = _tie_credit(z, 'val', rule), _tie_credit(z, 'rep', rule)
            sc = [np.mean([cv[vb == b, wi].mean() for b in NS_]) for wi in range(len(wins))]
            wi = max(range(len(wins)), key=lambda i: (round(sc[i], 12), -abs(wins[i] - 90) * 1e-9)); out[rule] = (cr[:, wi], wi)
        _cache[('ties', t)] = (z, out)
    return _cache[('ties', t)]


@spec('tab:tiesym', {'AEtabTies': DS + BL}, 8, note='count ties of WindowPop, stage AE-0; arrays grids/windowpop_ties/<category>_windowpop_ties.npz (g = items with a '
      'strictly larger count, e = items with the same count incl. the target, rank = index rule)')
def _(t, c):
    z, o = _ties(t); m = npz(f'per_user/{t}.npz'); k = m['bucket'] == '>365d'; trip = m['trip'][k].astype(float); G = 'grids/windowpop_ties: '
    g0, e0 = z['rep_g'][k, o['index'][1]], z['rep_e'][k, o['index'][1]]
    same = bool((o['index'][0] == m['windowpop']).all())                       # the index rule must reproduce the exported WindowPop outcomes
    mk = lambda col, rule: dict(c=col, i=0, kind='d', vec=trip - o[rule][0][k], ci='user', t=t, sub='>365d', src=f'm:trip - WindowPop under the {rule} tie rule [>365d]')
    return [v(1, 100 * float(((g0 < 10) & (g0 + e0 > 10)).mean()), src=G + 'share with g<10 and g+e>10 at the index-rule window, %'),
            v(2, float(o['index'][0][k].mean()) if same else float('nan'), src=G + 'mean rank<=10 (identical to m:windowpop)'),
            v(3, float(o['expected'][0][k].mean()), src=G + 'mean clip((10-g)/e,0,1)'), v(4, float(o['optimistic'][0][k].mean()), src=G + 'mean g<10'),
            v(5, H(t, 'm:trip')), mk(6, 'expected'), mk(7, 'optimistic')]


@spec('tab:blocks2', {'ADtabBlocks': [(CD, 'TRIP $-$ TRIP-text'), (PE, 'TRIP $-$ TRIP-text'), (MO, 'TRIP-text $-$ WindowPop'), (VG, 'TRIP $-$ DecayPop7'),
                                      (MO, 'TRIP $-$ DecayPop7')]}, 8, rowkey=lambda t, c: (t, c[1].strip()), labels=(0, 1))
def _(t, c):
    a, b = B2[c[1].strip()]; out = [d(2, t, a, b)]
    for j, (L, off) in enumerate(BLK):
        out += [d(3 + j, t, a, b, ci=('block', L, off)), v(3 + j, K(t, L, off), i=3)]
    return out


@spec('tab:diag', {'ZtabYD': [EL, CP, VG, CD]}, 12)
def _(t, c):
    z = npz(f'per_user/diagnosis/{t}_yd_peruser.npz'); za = npz(f'per_user/diagnosis/{t}_aa4_peruser.npz'); pool = int(z['pool_size'])
    th = float((z['text_pool_rank'] <= 10).mean()); D_ = 'per_user/diagnosis/'
    return [v(1, len(z['target']), exact=True, src=D_ + 'yd: number of users'), v(2, pool, exact=True, src=D_ + 'yd: pool_size'),
            v(3, float((z['trip_rank'] <= 10).mean()), src=D_ + 'yd: mean trip_rank<=10'), v(4, th, src=D_ + 'yd: mean text_pool_rank<=10'),
            v(5, th / (10 / pool), src='text Hit@10 / (10/pool)'), v(6, 100 * float((z['near_dup_count'] > 0).mean()), src=D_ + 'yd: share near_dup_count>0, %'),
            v(7, 100 * float((z['windowpop_rank'] <= 100).mean()), src=D_ + 'yd: share windowpop_rank<=100, %'),
            v(8, float(np.median(z['cos_history_target'])), src=D_ + 'yd: median cos_history_target'),
            v(9, float(np.median(z['cos_history_target_seen'])), src=D_ + 'yd: median cos_history_target_seen'),
            v(10, float(za['matched_pool_m2092_20draws'].mean()), src=D_ + 'aa4: mean matched_pool_m2092_20draws'),
            v(11, float((za['cos_target'].astype(float) - za['cos_random100']).mean()), src=D_ + 'aa4: mean (cos_target - cos_random100)')]


@spec('tab:counts', {'ZtabCounts': DS, 'ZtabCountsBlind': BL}, 9)
def _(t, c):
    if t in BLIND:
        return [v(1, N(t)), v(2, C(t, 'm:id_backbone')), v(5, C(t, 'm:windowpop' + OG)), v(6, C(t, 'm:id_pop' + OG)), v(7, C(t, 'm:trip_no_pop' + OG)),
                v(8, C(t, 'm:trip' + OG))]
    return [v(1, N(t)), v(2, C(t, 'm:id_backbone')), v(3, C(t, 'x:final_dgzero')), v(4, C(t, 'x:final_globalpop')), v(5, C(t, 'm:windowpop' + OG)),
            v(6, C(t, 'x:id_pop' + OG)), v(7, C(t, 'x:trip_no_pop' + OG)), v(8, C(t, 'm:trip' + OG))]


# ---------- Holm families behind the daggers (--ci). Members: ('r', macro, row, column[, check dagger]) or ('h', category, a, b) ----------
def R_(mac, rows, cols, chk=True):
    return [('r', mac, r, c, chk) for r in rows for c in cols]


FAMILIES = {
    'tab:main, Delta vs ID bb. (7)': (R_('ZtabZmain', DS, [8]), 'user'),
    'tab:main, Delta vs WindowPop (7)': (R_('ZtabZmain', DS, [9]), 'user'),
    'tab:mainorig, both columns (14)': (R_('XtabMain', DS, [8, 9]), 'user'),
    'tab:blind, first registration (4)': (R_('YtabNewcat', OP, [7, 8]), 'user'),
    'tab:blind+newabl, Cell Phones (4)': (R_('ZtabXBcat', [CP], [7, 8]) + R_('ZtabXBabl', [CP], [6, 7]), 'user'),
    'tab:blind+newabl, Electronics (4)': (R_('ZtabYcat', [EL], [7, 8]) + R_('ZtabYabl', [EL], [6, 7]), 'user'),
    'tab:blind, extended grid, vs ID bb. (4)': (R_('ZtabZblind', BL, [7]), 'user'),
    'tab:blind, extended grid, vs WindowPop (4)': (R_('ZtabZblind', BL, [8]), 'user'),
    'tab:newabl, Office/Pet (8)': (R_('YtabNewabl', OP, [6, 7, 8, 9]), 'user'),
    'tab:ablation (35)': (R_('AAtabAbl', DS, [1, 2, 3, 4, 5]), 'user'),
    'tab:base, TextKNN (7)': (R_('AAtabBase', DS, [3]), 'user'),
    'tab:base, DropoutNet (7)': (R_('AAtabBase', DS, [5]), 'user'),
    'tab:base, decay contrasts (21)': (R_('AAtabBase', DS, [7, 8, 9]), 'user'),
    'tab:content, text-only (7)': (R_('AAtabContent', DS, [4]), 'user'),
    'tab:content, UniSRec-style (7)': (R_('AAtabContent', DS, [7]), 'user'),
    'tab:form, decay contrasts (21)': (R_('ZtabForm', DS, [1]) + [('h', t, a, b) for t in DS for a, b in (('m:decaypop30', 'm:windowpop' + OG), ('m:trip' + OG, 'm:decaypop30'))], 'user'),
    'tab:form, score forms (14)': (R_('ZtabForm', DS, [2, 3]), 'user'),
    'tab:form, calibration effects (14)': (R_('ZtabForm', DS, [4, 7]), 'user'),
    'tab:ablorig (42)': (R_('XtabAblation', DS, [1, 2, 3, 4, 5, 6]), 'user'),
    'tab:gate (28)': (R_('VtabGate', DS, [1, 2, 3, 4]), 'user'),
    'tab:gru, comparisons (14)': (R_('YtabGru', DS, [6, 7]), 'user'),
    'tab:gru, ablations (14)': (R_('YtabGru', DS, [8, 9]), 'user'),
    'tab:blindtext, vs ID bb. (4)': (R_('ACtabBlind', BL, [6]), 'user'),
    'tab:blindtext, vs WindowPop (4)': (R_('ACtabBlind', BL, [7]), 'user'),
    'tab:ties, pessimistic with the other five (7)': (R_('ACtabTies', [VG, MO], [6]) + R_('ZtabZmain', [t for t in DS if t not in (VG, MO)], [9], False), 'user'),
    'tab:ties, full stream with the other five (7)': (R_('ACtabTies', [VG, MO], [9]) + R_('ZtabZmain', [t for t in DS if t not in (VG, MO)], [9], False), 'user'),
    'tab:hyp, vs ID bb., main (7)': (R_('ZtabZhyp', DS, [11]), ('block', 30, 0)),
    'tab:hyp, vs WindowPop, main (7)': (R_('ZtabZhyp', DS, [12]), ('block', 30, 0)),
    'tab:hyp, vs ID bb., blind (4)': (R_('ZtabZhyp', BL, [11]), ('block', 30, 0)),
    'tab:hyp, vs WindowPop, blind (4)': (R_('ZtabZhyp', BL, [12]), ('block', 30, 0)),
}
FAMILIES['tab:tiesym, expected rule, development (7)'] = (R_('AEtabTies', DS, [6]), 'user')
FAMILIES['tab:tiesym, expected rule, blind (4)'] = (R_('AEtabTies', BL, [6]), 'user')
FAMILIES['tab:main, both columns jointly (14)'] = (R_('ZtabZmain', DS, [8, 9], False), 'user')          # caption of tab:main (no daggers)
FAMILIES['DecayPop7 vs WindowPop (7)'] = (R_('ABtabDecay', DS, [4], False), 'user')                     # text and caption of tab:decay (no daggers)
for L, cb, cw in ((30, 3, 5), (90, 4, 6)):
    FAMILIES[f'tab:cluster, main, {L}-day blocks (14)'] = (R_('YtabCluster', DS, [cb, cw]), ('block', L, 0))
    FAMILIES[f'tab:cluster, Office/Pet, {L}-day blocks (4)'] = (R_('YtabCluster', OP, [cb, cw]), ('block', L, 0))
    for mac, t in (('ZtabXBclu', CP), ('ZtabYclu', EL)):
        FAMILIES[f'tab:cluster, {t}, {L}-day blocks (4)'] = (R_(mac, [t], [cb, cw]) + [('h', t, 'm:trip' + OG, 'm:id_pop' + OG), ('h', t, 'm:trip' + OG, 'm:trip_no_calibration' + OG)],
                                                             ('block', L, 0))
# printed Holm-adjusted p-values: (macro, row, column) -> (family, member, test)
HOLMP = {('AAtabP', 'Movies vs WindowPop (ext.)', 2): ('tab:main, Delta vs WindowPop (7)', ('ZtabZmain', MO, 9), 'user'),
         ('AAtabP', 'Movies vs WindowPop (orig.)', 2): ('tab:mainorig, both columns (14)', ('XtabMain', MO, 9), 'user'),
         ('AAtabP', 'Toys vs ID bb. (ext.)', 2): ('tab:main, Delta vs ID bb. (7)', ('ZtabZmain', TO, 8), 'user'),
         ('AAtabP', 'Electronics: no text (orig.)', 2): ('tab:blind+newabl, Electronics (4)', ('ZtabYabl', EL, 6), 'user'),
         ('ABtabP', 'Video Games vs TextKNN (ext.)', 2): ('tab:base, TextKNN (7)', ('AAtabBase', VG, 3), 'user'),
         ('ABtabP', 'Sports vs TextKNN (ext.)', 2): ('tab:base, TextKNN (7)', ('AAtabBase', SP, 3), 'user'),
         ('ABtabP', 'Grocery: no text (ext.)', 2): ('tab:ablation (35)', ('AAtabAbl', GR, 1), 'user')}
for (fl, ct), (fam, mem) in {('TextKNN (7 tests)', 'Video Games'): ('tab:base, TextKNN (7)', ('AAtabBase', VG, 3)),
                             ('ablations (35 tests)', 'Grocery, no text'): ('tab:ablation (35)', ('AAtabAbl', GR, 1))}.items():
    for col, test in ((3, 'user'), (4, 'mcnemar'), (5, 'ac1')):
        HOLMP[('ACtabFlip', (fl, ct), col)] = (fam, mem, test)
    HOLMP[('ACtabFlip', (fl, ct), 0)] = (fam, None, 'size')

def ac1_b50k():
    """B=50,000 p-values of tab:flip exactly as code/paper/ac1_cpu.py draws them: multinomial counts of the two kinds of discordant users
    (equivalent to resampling users), one generator seeded 7 consumed family by family in the order of that script."""
    rng = np.random.default_rng(7); fams = {}
    def pb(dv):
        n = len(dv); n10, n01 = int((dv > 0).sum()), int((dv < 0).sum())
        c_ = rng.multinomial(n, [n10 / n, n01 / n, 1 - (n10 + n01) / n], size=50000); mu = (c_[:, 0] - c_[:, 1]) / n
        return max(1 / 50000, min(1.0, 2 * min((mu <= 0).mean(), (mu >= 0).mean())))
    order = [('zwp', [(t, 'm:trip', 'm:windowpop') for t in DS]), ('zbb', [(t, 'm:trip', 'm:id_backbone') for t in DS]),
             ('v14', [(t, 'm:trip' + OG, r) for t in DS for r in ('m:id_backbone', 'm:windowpop' + OG)]), ('knn', [(t, 'm:trip', 'm:textknn_pop') for t in DS]),
             ('abl', [(t, 'm:trip', r) for t in DS for r in ('m:id_pop', 'm:trip_no_calibration', 'm:trip_no_pop', 'm:trip_static_pop', 'm:trip_per_bucket')]),
             ('el', [(EL, 'm:trip' + OG, r) for r in ('m:id_backbone', 'm:windowpop' + OG, 'm:id_pop' + OG, 'm:trip_no_calibration' + OG)])]
    for nm, mem in order:
        fams[nm] = [pb(Dv(t, a, b)) for t, a, b in mem]
    return fams


# ---------- tab:mult: declared family sizes and coverage of every table ----------
F_ = lambda *names: list(names)
MULT = {'Main comparison, extended grid': [F_('tab:main, Delta vs WindowPop (7)'), F_('tab:main, Delta vs ID bb. (7)'), F_('tab:main, both columns jointly (14)')],
        'Main comparison, original grid': [F_('tab:mainorig, both columns (14)')],
        'Blind confirmations': [F_('tab:blind, first registration (4)', 'tab:blind+newabl, Cell Phones (4)', 'tab:blind+newabl, Electronics (4)')],
        'Office and Pet secondary ablations': [F_('tab:newabl, Office/Pet (8)')],
        'extended grid': [F_('tab:blind, extended grid, vs WindowPop (4)'), F_('tab:blind, extended grid, vs ID bb. (4)')],
        'Ablations': [F_('tab:ablation (35)'), F_('tab:ablorig (42)')],
        'Further baselines': [F_('tab:base, TextKNN (7)'), F_('tab:base, DropoutNet (7)'), F_('tab:base, decay contrasts (21)')],
        'Content encoders': [F_('tab:content, text-only (7)', 'tab:content, UniSRec-style (7)')],
        'Score form, calibration of other encoders': [F_('tab:form, decay contrasts (21)'), F_('tab:form, calibration effects (14)'), F_('tab:form, score forms (14)')],
        'Gated priors': [F_('tab:gate (28)')],
        'GRU4Rec': [F_('tab:gru, comparisons (14)'), F_('tab:gru, ablations (14)')],
        'Block bootstrap, original grid': [F_('tab:cluster, main, 30-day blocks (14)', 'tab:cluster, main, 90-day blocks (14)'),
                                           F_(*[f'tab:cluster, {x}, {L}-day blocks (4)' for x in ('Office/Pet', CP, EL) for L in (30, 90)])],
        'Block bootstrap, extended grid': [F_('tab:hyp, vs ID bb., main (7)', 'tab:hyp, vs WindowPop, main (7)'), F_('tab:hyp, vs ID bb., blind (4)', 'tab:hyp, vs WindowPop, blind (4)')],
        'TRIP-text on blind categories (post hoc)': [F_('tab:blindtext, vs ID bb. (4)', 'tab:blindtext, vs WindowPop (4)')],
        'DecayPop7 vs. WindowPop': [F_('DecayPop7 vs WindowPop (7)')],
        'Count ties of WindowPop in expectation': [F_('tab:tiesym, expected rule, development (7)'), F_('tab:tiesym, expected rule, blind (4)')],
        'Tie rule; full event stream': [F_('tab:ties, pessimistic with the other five (7)', 'tab:ties, full stream with the other five (7)')]}
def check_mult(bad):
    p = os.path.join(A, 'tables', 'tab_mult_inline.tex')
    if not os.path.exists(p):
        bad.append('tab:mult: tables/tab_mult_inline.tex missing'); return 0
    body = open(p).read(); upper, rest = body.split('\\midrule', 2)[1], body.split('\\midrule', 2)[2]; n_ok = 0; seen = set()
    for line in upper.split('\\\\'):
        cells = [x.strip() for x in re.split(r'(?<!\\)&', line.strip())]
        if len(cells) < 5:
            continue
        name = re.sub(r'\\quad\s*', '', cells[0]).replace('\\ ', ' ').strip(); sizes = [int(x) for x in re.findall(r'\d+', cells[2])]
        if name.startswith('Registered user-bootstrap tests'):
            got = sorted(sizes); fams = sorted({f for (m, _, _), (f, _, t) in HOLMP.items() if m in ('AAtabP', 'ABtabP')}); want = sorted(len(FAMILIES[f][0]) for f in fams)
            # the row lists the six original families of the seven rows of tab:pvals (TextKNN shared by two rows)
            ok_ = got == want
        elif name.startswith('Alternative'):
            ok_ = sorted(sizes) == sorted([7, 7, 14, 7, 35, 4]) and sorted(sizes) == sorted(len(v_) for v_ in ac1_sizes().values())
        elif name in MULT:
            groups = MULT[name]; ok_ = len(sizes) == len(groups) and all(len(FAMILIES[f][0]) == n_ for n_, g in zip(sizes, groups) for f in g)
        else:
            bad.append(f'tab:mult: row "{name}" not in the verifier\'s family map'); continue
        seen.add(name)
        if ok_:
            n_ok += 1
        else:
            bad.append(f'tab:mult: row "{name}" declares {sizes} tests')
    for name in MULT:
        if name not in seen:
            bad.append(f'tab:mult: expected row "{name}" missing')
    refs_up = set(re.findall(r'\\ref\{(tab:[^}]+)\}', upper)); refs_all = set(re.findall(r'\\ref\{(tab:[^}]+)\}', upper + rest))
    for label in SPEC:
        if label not in refs_all:
            bad.append(f'tab:mult: {label} is not listed in the inventory')
    for fam, (members, _) in FAMILIES.items():
        for m_ in members:
            if m_[0] == 'r' and m_[4]:
                lab = next(l_ for l_, S_ in SPEC.items() if m_[1] in S_['rows'])
                if lab not in refs_up:
                    bad.append(f'tab:mult: {lab} carries daggers ({fam}) but is not in the upper block')
    return n_ok


def ac1_sizes():
    return {'zwp': DS, 'zbb': DS, 'v14': DS * 2, 'knn': DS, 'abl': DS * 5, 'el': [0] * 4}


# ---------- selection checks: re-applying the rule to the packaged grids reproduces the exported outcomes ----------
SELCHECK = [('m:trip', 'ext', 'two', DS + BL), ('m:trip_no_pop', 'ext', 'g0', DS + BL), ('m:trip_per_bucket', 'ext', 'perbucket', DS),
            ('m:trip' + OG, 'orig', 'two', DS + BL), ('x:trip_no_pop' + OG, 'orig', 'g0', DS), ('m:trip_no_pop' + OG, 'orig', 'g0', BL),
            ('x:trip_single_w' + OG, 'orig', 'single', DS), ('x:trip_per_bucket' + OG, 'orig', 'perbucket', DS), ('m:trip_text', 'text', 'two', DS + BL),
            ('m:windowpop', 'wp_ext', None, DS + BL), ('m:windowpop' + OG, 'wp_orig', None, DS + BL), ('c:trip_original_grid_calib_median', 'median', 'two', DS),
            ('x:trip_dropout0.1', 'drop0.1', 'two', DS), ('x:trip_dropout0.5', 'drop0.5', 'two', DS)]


# ---------- parsing ----------
def macros():
    out = {}
    for f in sorted(glob.glob(os.path.join(A, 'tables', 'tab_*.tex'))):
        for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{%\n(.*?)\}\n(?=\\newcommand|$)', open(f).read(), re.S):
            out[m.group(1)] = m.group(2)
    return out


NUM = re.compile(r'[+-]?\d[\d,]*(?:\.\d+)?')


def nums(cell):
    s = re.sub(r'\\[a-zA-Z]+', ' ', cell).replace('\\%', '').replace('{', ' ').replace('}', ' ')
    return NUM.findall(s)


def spans(cell):
    """(start, end) of the i-th printed number in the raw cell (same order as nums(); asserted)."""
    sp = [(m.start(), m.end()) for m in NUM.finditer(cell)]; assert [cell[a:b] for a, b in sp] == nums(cell), cell; return sp


def is_bold(cell, i):
    a, b = spans(cell)[i]; return cell[:a].endswith('\\textbf{') and cell[b:b + 1] == '}'


def is_star(cell, i):
    a, b = spans(cell)[i]; return cell[b:b + 1] == '*'


def close(tok, x, exact=False):
    p = float(tok.replace(',', ''))
    if exact:
        return abs(p - x) <= 1e-9, p
    dec = len(tok.split('.')[1]) if '.' in tok else 0
    return abs(p - x) <= 0.5 * 10 ** -dec + 1e-9 + 1e-12 * abs(x), p


def ci_of(chk):
    kind = chk['ci']
    r = cboot(chk['vec'], blocks(chk['t'], chk['sub'], kind[1], kind[2])) if isinstance(kind, tuple) else boot(chk['vec'])
    return 1000 * r[1], 1000 * r[2]


def getd(REG, k):
    return [c for c in REG.get(k, []) if c['kind'] == 'd' and c['i'] == 0][0]


def row_cells(line):
    cells = [x.strip() for x in re.split(r'(?<!\\)&', line.rstrip('}').rstrip().rstrip('\\'))]
    return [x.replace('\\ ', ' ') for x in cells]


def resolve(cur, cells):
    return NAME.get(cur) or NAME.get(cur.split(',')[0]) or PVROWS.get(cur, (None,))[0] or (FLIP.get((cells[0], cells[1]), (None,))[0] if len(cells) > 1 else None)


def main():
    M = macros(); bad, missing, deferred = [], [], 0; ok = 0
    REG, INDEX, MARKS = {}, {}, {}                 # REG: (macro, row, col) -> check dicts; MARKS: (macro, row, col) -> cell text
    VERIFIED = set()
    for label, S in SPEC.items():
        if ONLY and label not in ONLY:
            continue
        for mac, expected in S['rows'].items():
            if mac not in M:
                missing.append(f'{label}: table macro {mac}'); continue
            cur, seen = None, []
            for line in M[mac].split('\n'):
                line = line.strip()
                if not line or line.startswith('\\midrule'):
                    continue
                cells = row_cells(line); first = cells[0].replace('\\&', '&').strip()
                if first:
                    cur = first
                t = resolve(cur, cells)
                key = S['rowkey'](t, cells) if S['rowkey'] else (t if t else cur)
                seen.append(key); where = f'{label} [{mac}] {key}'
                if len(cells) != S['ncols']:
                    bad.append(f'{where}: {len(cells)} cells, expected {S["ncols"]}'); continue
                try:
                    kw = {'macro': mac} if 'macro' in S['fn'].__code__.co_varnames else {}
                    checks = S['fn'](t, cells, **kw)
                except Missing as e:
                    missing.append(f'{where}: {e}'); continue
                covered = set()
                for chk in checks:
                    c_, i_ = chk['c'], chk['i']; toks = nums(cells[c_]); w = f'{where} | col {c_}'
                    INDEX.setdefault(label, {}).setdefault((mac, c_), {}).setdefault(chk['src'], None)
                    if i_ >= len(toks):
                        bad.append(f'{w}: no printed number #{i_} in "{cells[c_]}"'); continue
                    covered.add((c_, i_))
                    if chk['kind'] == 'v':
                        if chk['ci_only']:
                            REG.setdefault((mac, key, c_), []).append(chk | {'tok': toks[i_]})
                            if not args.ci or (mac, key, c_) in HOLMP:
                                deferred += not args.ci; continue
                        good, p = close(toks[i_], chk['val'], chk['exact'])
                        if i_ == 0 and '$<$' in cells[c_]:                      # printed as "<0.001"
                            good = chk['val'] < p
                        if good:
                            ok += 1
                        else:
                            bad.append(f'{w}: printed {toks[i_]} vs recomputed {chk["val"]:.6g}')
                        continue
                    x = 1000 * float(chk['vec'].mean()); good, _ = close(toks[i_], x)
                    REG.setdefault((mac, key, c_), []).append(chk)
                    if not good:
                        bad.append(f'{w}: printed {toks[i_]} vs recomputed {x:+.3f}'); continue
                    ok += 1
                    has_int = chk['ci'] == 'user' or isinstance(chk['ci'], tuple)
                    if has_int:
                        if len(toks) < i_ + 3 or '[' not in cells[c_]:
                            bad.append(f'{w}: interval missing in "{cells[c_]}"'); continue
                        covered |= {(c_, i_ + 1), (c_, i_ + 2)}
                    if not args.ci or chk['ci'] is None:
                        deferred += (chk['ci'] is not None); continue
                    lo, hi = ci_of(chk); sig = lo > 0 or hi < 0
                    if has_int:
                        g1, _ = close(toks[i_ + 1], lo); g2, _ = close(toks[i_ + 2], hi)
                        if g1 and g2:
                            ok += 2
                        else:
                            bad.append(f'{w}: printed [{toks[i_ + 1]},{toks[i_ + 2]}] vs recomputed [{lo:+.2f},{hi:+.2f}]')
                    mark = is_star(cells[c_], i_) if chk['ci'] == 'star' else is_bold(cells[c_], i_)   # mark at this number's position
                    if mark == sig:
                        ok += 1; VERIFIED.add(('mark', mac, key, c_, i_))
                    else:
                        bad.append(f'{w}: {"star" if chk["ci"] == "star" else "bold"} {mark} but interval [{lo:+.2f},{hi:+.2f}]')
                for c_, cell in enumerate(cells):                              # every printed number is checked or declared unchecked
                    MARKS[(mac, key, c_)] = cell
                    for i_, tok in enumerate(nums(cell)):
                        if (c_, i_) not in covered and c_ not in S['skip'] and not (c_ in S['labels'] and label != 'tab:flip'):
                            bad.append(f'{where} | col {c_}: printed number {tok} is neither checked nor declared unchecked')
            if expected is not None:
                if sorted(map(str, seen)) != sorted(map(str, expected)):
                    bad.append(f'{label} [{mac}]: rows {seen} differ from the expected {list(expected)}')
    ok += check_mult(bad) if not ONLY or 'tab:mult' in ONLY else 0             # tab:mult family sizes and coverage
    d7 = [getd(REG, ('ABtabDecay', t, 5))['vec'].mean() for t in DS] if not ONLY or 'tab:decay' in ONLY else [1]   # text: TRIP stays above DecayPop7 on all seven
    if all(x > 0 for x in d7):
        ok += 1
    else:
        bad.append('text claim "TRIP stays above DecayPop7 on all seven" fails')
    # ----- Holm daggers and printed Holm-adjusted p-values (--ci) -----
    if args.ci:
        adj = {}
        live = {m_ for l_, S_ in SPEC.items() if not ONLY or l_ in ONLY for m_ in S_['rows']}
        for fam, (members, test) in FAMILIES.items():
            if any(m_[0] == 'r' and m_[1] not in live for m_ in members):
                continue
            ps = []
            for m_ in members:
                if m_[0] == 'r':
                    chks = [c for c in REG.get((m_[1], m_[2], m_[3]), []) if c['kind'] == 'd' and c['i'] == 0]
                    if not chks:
                        bad.append(f'Holm family {fam}: member {m_[1:4]} not found'); ps.append(1.0); continue
                    ch = chks[0]; ps.append(P(ch['vec'], test, ch['t'], ch['sub'], key=m_[1:4]))
                else:
                    ps.append(P(Dv(m_[1], m_[2], m_[3]), test, m_[1], '>365d', key=m_))
            a_ = holm(ps); adj[fam] = (members, a_)
            for m_, pa in zip(members, a_):
                if m_[0] == 'r' and m_[4]:
                    dag = '\\dagger' in MARKS.get((m_[1], m_[2], m_[3]), '')
                    if dag == (pa < 0.05):
                        ok += 1; VERIFIED.add(('dagger', m_[1], m_[2], m_[3]))
                    else:
                        bad.append(f'{fam}: {m_[1]} {m_[2]} col {m_[3]} dagger {dag} but Holm-adjusted p {pa:.4f}')
        mj, aj = adj.get('tab:main, both columns jointly (14)', ([], [0.048]))                     # caption of tab:main: every test stays significant, largest adjusted p=0.048
        if max(aj) < 0.05 and round(max(aj), 3) == 0.048:
            ok += 1
        else:
            bad.append(f'tab:main caption: joint Holm over 14 gives max adjusted p {max(aj):.4f}')
        md, ad = adj.get('DecayPop7 vs WindowPop (7)', ([('r', 'ABtabDecay', t, 4, False) for t in (VG, CD)], [0.0, 0.0])) if not ONLY or 'tab:decay' in ONLY else ([], [])                              # text: DecayPop7 better than WindowPop after Holm on Video Games and CDs only
        sig = sorted(m_[2] for m_, pa in zip(md, ad) if pa < 0.05 and getd(REG, m_[1:4])['vec'].mean() > 0)
        if (ONLY and 'tab:decay' not in ONLY) or sig == sorted([VG, CD]) and all(pa >= 0.05 or getd(REG, m_[1:4])['vec'].mean() > 0 for m_, pa in zip(md, ad)):
            ok += 1
        else:
            bad.append(f'text claim on DecayPop7 vs WindowPop after Holm: significant on {sig}')
        for (mac, key, col), (fam, mem, test) in HOLMP.items():
            if fam not in adj and test != 'size' or (ONLY and not any(l_ in SPEC and mac in SPEC[l_]['rows'] for l_ in ONLY)):
                continue
            chks = REG.get((mac, key, col), [])
            if not chks:
                bad.append(f'printed Holm p {mac} {key} col {col}: cell not found'); continue
            members = FAMILIES[fam][0]
            if test == 'size':
                good, _ = close(chks[0]['tok'], len(members), True); val = len(members)
            elif test == 'ac1':
                if 'ac1' not in _cache:
                    _cache['ac1'] = ac1_b50k()
                AC1 = _cache['ac1']
                nm, idx = ('knn', DS.index(mem[1])) if fam.startswith('tab:base') else ('abl', DS.index(mem[1]) * 5)
                val = holm(AC1[nm])[idx]; good, _ = close(chks[0]['tok'], val)
            else:
                if test == 'user':
                    pa = adj[fam][1]
                else:
                    pa = holm([P(getd(REG, m_[1:4])['vec'], test, key=m_[1:4]) if m_[0] == 'r' else P(Dv(m_[1], m_[2], m_[3]), test, key=m_) for m_ in members])
                val = pa[[m_[1:4] for m_ in members].index(mem)]; good, _ = close(chks[0]['tok'], val)
            if good:
                ok += 1
            else:
                bad.append(f'printed Holm p {mac} {key} col {col}: printed {chks[0]["tok"]} vs recomputed {val:.4f} ({fam}, {test})')
        for (mac, key, c_), cell in MARKS.items():                             # no mark left unverified
            if '\\dagger' in cell and ('dagger', mac, key, c_) not in VERIFIED:
                bad.append(f'unverified dagger: {mac} {key} col {c_}')
            for i_, tok in enumerate(nums(cell)):
                if (is_bold(cell, i_) or is_star(cell, i_)) and ('mark', mac, key, c_, i_) not in VERIFIED:
                    bad.append(f'unverified bold mark or star: {mac} {key} col {c_} ({tok})')
            if cell.count('\\textbf{') != sum(is_bold(cell, i_) for i_ in range(len(nums(cell)))) or cell.count('*') != sum(is_star(cell, i_) for i_ in range(len(nums(cell)))):
                bad.append(f'bold mark or star not attached to a number: {mac} {key} col {c_}')
    # ----- selection -----
    sel_bad = []
    for ref, which, mode, cats in ([] if ONLY else SELCHECK):
        for t in cats:
            try:
                sel = grid_sel(t, which, mode)[0]; v_, _, _ = arr(t, ref)
                if (np.asarray(sel).astype(int) == v_.astype(int)).all():
                    ok += 1
                else:
                    sel_bad.append(f'{t} {ref} (grid {which}, {mode})')
            except Missing as e:
                missing.append(f'selection {t} {ref}: {e}')
            except AssertionError as e:
                sel_bad.append(f'{t} {ref}: reporting users of grid {which} differ from the exported ones ({e})')
    if args.index:
        print(index_md(INDEX)); return 0
    print(f'checked numbers and marks that match: {ok}' + (f'  (another {deferred} intervals, marks and p-values are checked with --ci)' if deferred else ''))
    print(f'mismatches: {len(bad)}'); [print('  ' + b) for b in bad]
    print(f'selection rule re-applied to the packaged grids, mismatching exports: {len(sel_bad)}'); [print('  ' + b) for b in sel_bad]
    print(f'missing arrays / tables: {len(missing)}'); [print('  ' + m) for m in missing]
    print('declared unchecked (printed numbers this script does not recompute, and where they come from):')
    for label, S in SPEC.items():
        for c_, why in S['skip'].items():
            print(f'  {label} column {c_}: {why}')
    print('  numbers in the running text, captions and Figure 2: not covered (see results/*SUMMARY*.md), except three statements checked here:')
    print('    the joint Holm over 14 in the caption of tab:main (--ci), DecayPop7 vs WindowPop after Holm and TRIP above DecayPop7 on all seven (text)')
    return 1 if (bad or sel_bad or missing) else 0


def index_md(INDEX):
    H_ = json.load(open(os.path.join(A, 'tables', 'HEADERS.json'))) if os.path.exists(os.path.join(A, 'tables', 'HEADERS.json')) else {}
    L = ['# Table-to-array index', '', 'Generated by `verify_archive.py --index` from the checks it actually runs. For each table: its LaTeX label,',
         'header, the macros holding its rows (`tables/`), and for each column (0 = row label) what each printed number is computed from.',
         'Array references are `<file>:<key>`: `m` = `per_user/<category>.npz`, `x` = `_extra.npz`, `r` = `_robustness.npz`, `s` = `_seeds23.npz`,',
         '`k` = `_ranks.npz`, `c` = `_calibration.npz`; `[sub]` is the user subset (`>365d`, `all`, a gap bucket, or new/seen targets among >=365d',
         'users); `a - b` is the paired difference (x1e3) with the interval named in the caption; `select(grid ...)` re-applies the selection rule to',
         '`grids/`. Holm families behind the daggers are listed at the end.', '']
    for label, S in SPEC.items():
        hd = H_.get(label, {}).get('header', '')
        L.append(f"## {label}"); L.append(''); L.append(f"Macros: {', '.join('`' + m + '`' for m in S['rows'])}. Header: `{hd}`" if hd else f"Macros: {', '.join(S['rows'])}.")
        if S['note']:
            L.append(f"Note: {S['note']}.")
        cols = {}
        for (mac, c_), srcs in INDEX.get(label, {}).items():
            cols.setdefault(c_, {}).update(srcs)
        L.append('')
        for c_ in sorted(set(cols) | set(S['skip'])):
            items = list(cols.get(c_, {})) or [f'not checked: {S["skip"][c_]}']
            L.append(f"- column {c_}: " + '; '.join(f'`{x}`' for x in items[:6]) + (f' (and {len(items) - 6} more)' if len(items) > 6 else ''))
        L.append('')
    L.append('## Holm families (checked with --ci)'); L.append('')
    for fam, (members, test) in FAMILIES.items():
        L.append(f"- {fam}, test {test}: " + ', '.join(f'{m_[1]}/{m_[2]}/col {m_[3]}' if m_[0] == 'r' else f'hidden {m_[1]}: {m_[2]} - {m_[3]}' for m_ in members))
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    sys.exit(main())
