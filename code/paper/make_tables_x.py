#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 X 汇总（PREREG 阶段 X，2026-11-21 17:05 UTC 推送到 HF 后运行）：评审 09 要求的补充基线。
每个方法在自己的超参上用 V2 规则（make_tables_v4.select，只在选择半边选）选择；报告半边 ≥365d Hit@10，配对用户 bootstrap B=5000，族内 Holm。
  F1（14）：TRIP − TextKNN+pop、TRIP − DropoutNet+pop
  F2（21）：TRIP − TRIP-decay、DecayPop − WindowPop、TRIP − DecayPop
  F3（14）：纯文本+校准+pop − 纯文本+pop、UniSRec+校准+pop − UniSRec+pop
  F4（14）：TRIP − z(c)（不取 log）、TRIP − log(1+c)（不做逐块 z 标准化）
次要：TextKNN（无热门项）、DropoutNet+校准+pop、DropoutNet（无热门项）；30 天回流时间块聚类 bootstrap（同族 Holm）。
DecayPop 的 h 按 WindowPop 的准则选（选择半边非 short 四桶均值最大，并列取 h 最接近 90）。TRIP-decay 网格的 windows 存为 −h，选择时取 |·|。
输入：results/v（TRIP、纯文本、UniSRec 风格、WindowPop）、results/x（新作业 npz、decaypop_rank）。
输出：results/x/X_SUMMARY.md、results/x/x_numbers.json、paper/tab_x_*.tex
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read()
ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot, holm, as4, DS, NS = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'as4', 'DS', 'NS'))
csrc = open(os.path.join(HERE, 'cluster_boot.py')).read()
cns = {'__file__': os.path.join(HERE, 'cluster_boot.py')}
exec(compile(csrc[:csrc.index('OUT, rows, L =')], 'cbhead', 'exec'), cns)
rep_times, cboot = cns['rep_times'], cns['cboot']
V, X = os.path.join(ROOT, 'results', 'v'), os.path.join(ROOT, 'results', 'x')
ONLY = sys.argv[1:]  # 可只跑部分类目（调试）


def absw(z):
    d = {k: z[k] for k in z.files}; d['windows'] = np.abs(d['windows']); return d


def select_decay(z, half_target):
    vh, rh, vb = z['val_hit'], z['rep_hit'], z['val_bucket']; hs = -z['windows']
    sc = [np.mean([vh[vb == b, i].mean() for b in NS]) for i in range(len(hs))]
    i = max(range(len(hs)), key=lambda j: (round(sc[j], 12), -abs(int(hs[j]) - 90) * 1e-9))
    assert (z['rep_target'] == half_target).all()
    return rh[:, i].astype(np.int8), int(hs[i])


FAM = {'F1': [('trip', 'knn'), ('trip', 'dn')],
       'F2': [('trip', 'tripdec'), ('decaypop', 'windowpop'), ('trip', 'decaypop')],
       'F3': [('textcal', 'textonly'), ('unical', 'unisrec')],
       'F4': [('trip', 'rawz'), ('trip', 'logn')]}
SEC = [('knn', 'knn0'), ('dncal', 'dn'), ('dn', 'dn0'), ('trip', 'dncal'), ('trip', 'textcal'), ('trip', 'unical')]
OUT, L = {}, ['# 阶段 X 汇总（报告半边 ≥365d Hit@10；Δ ×1e-3；* = 95% 区间不含 0；† = 族内 Holm 显著；c30 = 30 天回流块聚类 bootstrap）', '']
for tag, name, short in DS:
    if ONLY and tag not in ONLY:
        continue
    need = ['knn1', 'dn1', 'dncal1', 'tripdec1', 'textcal1', 'unical1', 'rawz1', 'logn1']
    zx = {k: (np.load(os.path.join(X, f'{tag}_{k}.npz')) if os.path.exists(os.path.join(X, f'{tag}_{k}.npz')) else None) for k in need}
    if any(v is None for v in zx.values()):
        print('缺', tag, [k for k, v in zx.items() if v is None]); continue
    zt = np.load(os.path.join(V, f'{tag}_trip1.npz')); tgt = zt['rep_target']; rb = zt['rep_bucket']; m = rb == '>365d'
    for k, z in zx.items():
        assert (z['rep_target'] == tgt).all(), (tag, k)
    S, info = {}, {}
    S['trip'], *info['trip'] = select(zt)
    for nm, k, mode in (('knn', 'knn1', 'two'), ('knn0', 'knn1', 'g0'), ('dn', 'dn1', 'two'), ('dn0', 'dn1', 'g0'), ('dncal', 'dncal1', 'two'),
                        ('textcal', 'textcal1', 'two'), ('unical', 'unical1', 'two'), ('rawz', 'rawz1', 'two'), ('logn', 'logn1', 'two')):
        S[nm], *info[nm] = select(zx[k], mode=mode)
    S['tripdec'], *info['tripdec'] = select(absw(zx['tripdec1']))
    for nm, k in (('textonly', 'textonly1'), ('unisrec', 'unisrec1')):
        z = np.load(os.path.join(V, f'{tag}_{k}.npz')); assert (z['rep_target'] == tgt).all(); S[nm], *info[nm] = select(z)
    S['windowpop'], info['windowpop'] = select_wp(np.load(os.path.join(V, f'{tag}_windowpop_q0.7.npz')), tgt)
    zd = np.load(os.path.join(X, f'{tag}_decaypop_rank.npz'))
    S['decaypop'], info['decaypop'] = select_decay(zd, tgt)
    reg = os.path.join(X, f'{tag}_reg_trip1.npz')
    regdiff = float((np.load(reg)['rep_hit'] != as4(zt['rep_hit'])).mean()) if os.path.exists(reg) else None
    t, tg2, t0 = rep_times(tag); assert (tg2 == tgt).all()
    cl = ((t[m] - t0) // (30 * 86400)).astype(int)
    hit = {k: float(v[m].mean()) for k, v in S.items()}
    tests = {}
    for fam, pairs in list(FAM.items()) + [('SEC', SEC)]:
        for a, b in pairs:
            d = (S[a][m] - S[b][m]).astype(float)
            tests[f'{a}-{b}'] = dict(fam=fam, user=boot(d), c30=cboot(d, cl))
    allu = {k: float(S[k].mean()) for k in ('trip', 'knn', 'textcal', 'textonly')}
    allt = {k: boot((S['trip'] - S[k]).astype(float)) for k in ('knn', 'textcal')}
    OUT[short] = dict(all_users=allu, all_tests=allt, hit=hit, info={k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in info.items()}, tests=tests, regdiff=regdiff,
                      n365=int(m.sum()))
# 族内 Holm（用户 bootstrap 与 c30 各自校正）
for fam in list(FAM) + ['SEC']:
    for kind, pi in (('user', 3), ('c30', 3)):
        keys = [(s, k) for s in OUT for k, v in OUT[s]['tests'].items() if v['fam'] == fam]
        hp = holm([OUT[s]['tests'][k][kind][pi] for s, k in keys]) if fam != 'SEC' else [None] * len(keys)
        for (s, k), h in zip(keys, hp):
            OUT[s]['tests'][k][kind] = list(OUT[s]['tests'][k][kind])[:5 if kind == 'c30' else 4] + [h]


def fmt(t, kind='user'):
    mu, lo, hi = (1000 * x for x in t[:3]); h = t[-1]
    return f"{mu:+.1f}{'*' if lo > 0 or hi < 0 else ''}{'†' if h is not None and h < 0.05 else ''} [{lo:+.1f},{hi:+.1f}]"


for s, o in OUT.items():
    h, inf = o['hit'], o['info']
    L.append(f"## {s}（n≥365d={o['n365']}；回归 TRIP 与阶段 V 逐用户差异 {o['regdiff']}）")
    L.append('  Hit@10: ' + ' | '.join(f"{k} {v:.4f}" for k, v in h.items()))
    L.append('  选择: ' + ' | '.join(f"{k} {v}" for k, v in inf.items()))
    for k, v in o['tests'].items():
        L.append(f"  {v['fam']} {k}: 用户 {fmt(v['user'])} p={v['user'][3]:.4f} | c30(k={v['c30'][4]}) {fmt(v['c30'], 'c30')}")
    L.append('')
# 预注册解读规则
cnt = {k: sum(1 for s in OUT if OUT[s]['tests'][k]['user'][0] < 0 and (OUT[s]['tests'][k]['user'][-1] or 1) < 0.05) for k in ('trip-knn', 'trip-dn', 'trip-tripdec')}
L.append(f"解读规则：基线 Holm 显著优于 TRIP 的类目数 TextKNN+pop {cnt['trip-knn']}、DropoutNet+pop {cnt['trip-dn']}（≥2 → 列入主表并改写'强基线'表述）；TRIP-decay {cnt['trip-tripdec']}（≥2 → 报告但不改方法）")
json.dump(OUT, open(os.path.join(X, 'x_numbers.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(X, 'X_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


# ---------------- LaTeX 表（宏 \ZtabBase、\ZtabForm）----------------
def cell(t, unit=True):
    mu, lo, hi = (1000 * x for x in t[:3]); h = t[-1]
    s = f'{mu:+.1f}'
    if lo > 0 or hi < 0:
        s = f'\\textbf{{{s}}}'
    if h is not None and h < 0.05:
        s += '$^\\dagger$'
    return s + f'\\,{{\\scriptsize[{lo:+.1f},{hi:+.1f}]}}'


NAME = {short: name for _, name, short in DS}
rb, rf = [], []
for s, o in OUT.items():
    h, T = o['hit'], o['tests']
    rb.append(f"{NAME[s]} & {h['trip']:.4f} & {h['knn']:.4f} & {cell(T['trip-knn']['user'])} & {h['dn']:.4f} & {cell(T['trip-dn']['user'])} & "
              f"{h['decaypop']:.4f} & {cell(T['trip-decaypop']['user'])} & {cell(T['decaypop-windowpop']['user'])} \\\\")
    rf.append(f"{NAME[s]} & {cell(T['trip-tripdec']['user'])} & {cell(T['trip-rawz']['user'])} & {cell(T['trip-logn']['user'])} & "
              f"{cell(T['textcal-textonly']['user'])} & {h['textcal']:.4f} & {cell(T['trip-textcal']['user'])} & {cell(T['unical-unisrec']['user'])} \\\\")
open(os.path.join(HERE, 'tab_x_base.tex'), 'w').write('\\newcommand{\\ZtabBase}{%\n' + '\n'.join(rb) + '}\n')
open(os.path.join(HERE, 'tab_x_form.tex'), 'w').write('\\newcommand{\\ZtabForm}{%\n' + '\n'.join(rf) + '}\n')

rx = []
for s_, o in OUT.items():
    a, at = o['all_users'], o['all_tests']
    rx.append(f"{NAME[s_]} & {a['trip']:.4f} & {a['knn']:.4f} & {cell(list(at['knn']) + [None])} & {a['textcal']:.4f} & {cell(list(at['textcal']) + [None])} \\\\")
open(os.path.join(HERE, 'tab_x_all.tex'), 'w').write('\\newcommand{\\ZtabXall}{%\n' + '\n'.join(rx) + '}\n')
