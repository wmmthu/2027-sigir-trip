#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AA 汇总（PREREG 阶段 AA，约 20:56 UTC 推送后运行）：第 11 轮评审要求的扩大网格补充。
窗口网格 {7,14,30,60,90,180}；V2 选择规则（make_tables_v4.select / select_wp，只在选择半边选）；报告半边 ≥365d Hit@10，配对用户 bootstrap B=5000。
  AA-1：TRIP-short − {TextKNN+pop, DropoutNet+pop, 纯文本+校准+pop, UniSRec 风格+校准+pop}，每个基线一族 Holm 7（另报 TextKNN+DropoutNet 合族 14，与阶段 X 可比）。
  AA-2：TRIP-short − {ID+pop-short（去文本）, 去校准-short, 去热门项, 静态热门, 5 档每桶权重-short}，Holm 35。
  AA-3：Movies、Toys 的种子 2/3、切分 0.6/0.8：TRIP-short − ID bb、− WindowPop-short（未校正区间）。
  AA-6：全体报告用户 Hit@10（描述）。
  另（重算，描述）：DecayPop / TRIP-decay 与扩大网格 TRIP、WindowPop 的对比（衰减网格本就含 7、14 天，未重跑）。
回归：每个新作业的 L∈{30,60,90,180} 切片须与原网格同名作业逐用户一致。
输入：results/x/aa（新 GPU 作业）、results/x/z（TRIP-short、ID+pop-short）、results/x/explore（WindowPop-short 名次）、results/v、results/x、results/final、results/rev。
输出：results/x/aa/AA_SUMMARY.md、aa_numbers.json、paper/tab_aa.tex（宏 \\AAtabBase \\AAtabAbl \\AAtabContent \\AAtabAll \\AAtabRob）
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot, holm, as4, DS, NS = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'as4', 'DS', 'NS'))
xsrc = open(os.path.join(HERE, 'make_tables_x.py')).read(); xns = {'__file__': os.path.join(HERE, 'make_tables_x.py')}
exec(compile(xsrc[:xsrc.index('FAM = {')], 'xhead', 'exec'), xns)
select_decay, absw = xns['select_decay'], xns['absw']
V, X, Z, E, AA = (os.path.join(RES, *p) for p in (('v',), ('x',), ('x', 'z'), ('x', 'explore'), ('x', 'aa')))
FIN, REV = os.path.join(RES, 'final'), os.path.join(RES, 'rev')
ld = lambda *p: np.load(os.path.join(*p))


def regress(znew, zold):
    a, b = as4(znew['rep_hit']), as4(zold['rep_hit'])
    ws = list(znew['windows']); idx = [ws.index(w) for w in zold['windows']]
    return float((a[:, :, idx, :] != b).mean())


AA1 = [('knn', 'TextKNN+pop'), ('dn', 'DropoutNet+pop'), ('textcal', '纯文本+校准+pop'), ('unical', 'UniSRec 风格+校准+pop')]
AA2 = [('idpop', '去文本（ID+pop）'), ('nocalib', '去校准'), ('nopop', '去热门项'), ('static', '静态热门'), ('perbucket', '5 档每桶权重')]
F2 = [('trip', 'tripdec'), ('decaypop', 'windowpop'), ('trip', 'decaypop')]
OUT, L = {}, ['# 阶段 AA 汇总（扩大网格 {7,14,30,60,90,180}；报告半边 ≥365d Hit@10；Δ×1e-3；* = 未校正区间不含 0；† = 族内 Holm 显著）', '']
for tag, name, short in DS:
    if not all(os.path.exists(os.path.join(AA, f'{tag}_{k}.npz')) for k in ('knn1s', 'dn1s', 'textcal1s', 'unical1s', 'nocalib1s')):
        print('缺', tag); continue
    zs = ld(Z, f'{tag}_tripshort.npz'); tgt = zs['rep_target']; m = zs['rep_bucket'] == '>365d'
    new = {k: ld(AA, f'{tag}_{k}.npz') for k in ('knn1s', 'dn1s', 'textcal1s', 'unical1s', 'nocalib1s')}
    old = {'knn1s': ld(X, f'{tag}_knn1.npz'), 'dn1s': ld(X, f'{tag}_dn1.npz'), 'textcal1s': ld(X, f'{tag}_textcal1.npz'),
           'unical1s': ld(X, f'{tag}_unical1.npz'), 'nocalib1s': ld(V, f'{tag}_nocalib1.npz')}
    reg = {k: regress(new[k], old[k]) for k in new}
    for k, z in new.items():
        assert (z['rep_target'] == tgt).all(), (tag, k)
    S, info = {}, {}
    S['trip'], *info['trip'] = select(zs)
    for nm, k, mode in (('knn', 'knn1s', 'two'), ('dn', 'dn1s', 'two'), ('textcal', 'textcal1s', 'two'), ('unical', 'unical1s', 'two'), ('nocalib', 'nocalib1s', 'two')):
        S[nm], *info[nm] = select(new[k], mode=mode)
    S['idpop'], *info['idpop'] = select(ld(Z, f'{tag}_idpopshort.npz'))
    S['nopop'], *info['nopop'] = select(zs, mode='g0')
    S['perbucket'], *info['perbucket'] = select(zs, mode='perbucket')
    zst = ld(V, f'{tag}_static1.npz'); assert (zst['rep_target'] == tgt).all(); S['static'], *info['static'] = select(zst)
    S['windowpop'], info['windowpop'] = select_wp(ld(E, f'{tag}_windowpop_short_rank.npz'), tgt)
    S['decaypop'], info['decaypop'] = select_decay(ld(X, f'{tag}_decaypop_rank.npz'), tgt)
    ztd = ld(X, f'{tag}_tripdec1.npz'); assert (ztd['rep_target'] == tgt).all(); S['tripdec'], *info['tripdec'] = select(absw(ztd))
    S['bb'] = ld(FIN, f'{tag}_vs_bb.npz')['hit']
    H = {k: v[m].astype(float) for k, v in S.items()}
    T = {}
    for k, _ in AA1 + AA2:
        T[f'trip-{k}'] = dict(fam='AA1-' + k if (k, _) in AA1 else 'AA2', user=list(boot(H['trip'] - H[k])))
    for a, b in F2:
        T[f'{a}-{b}'] = dict(fam='F2', user=list(boot(H[a] - H[b])))
    allu = {k: float(S[k].mean()) for k in ('trip', 'bb', 'windowpop', 'idpop', 'knn', 'textcal')}
    allt = {k: list(boot((S['trip'] - S[k]).astype(float))) for k in ('bb', 'windowpop', 'idpop', 'knn', 'textcal')}
    OUT[short] = dict(name=name, n365=int(m.sum()), regress=reg, hit={k: float(v.mean()) for k, v in H.items()},
                      info={k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in info.items()}, tests=T, all_users=allu, all_tests=allt)
# Holm
fams = sorted({v['fam'] for o in OUT.values() for v in o['tests'].values()})
for fam in fams + ['F1x14']:
    keys = [(s, k) for s in OUT for k, v in OUT[s]['tests'].items() if (v['fam'] == fam if fam != 'F1x14' else v['fam'] in ('AA1-knn', 'AA1-dn'))]
    hp = holm([OUT[s]['tests'][k]['user'][3] for s, k in keys])
    for (s, k), h in zip(keys, hp):
        OUT[s]['tests'][k]['holm14' if fam == 'F1x14' else 'holm'] = h
# AA-3 稳健性（Movies、Toys）
ROB = {}
for tag, short in (('movies_tv', 'Movies'), ('toys_games', 'Toys')):
    ROB[short] = {}
    for cfg, q in (('seed1', 0.7), ('seed2', 0.7), ('seed3', 0.7), ('cut0.6', 0.6), ('cut0.8', 0.8)):
        if cfg == 'seed1':
            zt = ld(Z, f'{tag}_tripshort.npz'); b_ = ld(FIN, f'{tag}_vs_bb.npz')['hit']; reg = 0.0
        elif not os.path.exists(os.path.join(AA, f'{tag}_{cfg}_trips.npz')):
            continue
        else:
            zt = ld(AA, f'{tag}_{cfg}_trips.npz'); zb = ld(REV, f'{tag}_{cfg}_bb_pop.npz'); assert (zb['rep_target'] == zt['rep_target']).all(); b_ = zb['rep_hit'][:, 0]
            reg = regress(zt, ld(V, f'{tag}_trip_{cfg}.npz'))
        t_, *inf = select(zt)
        wz = ld(E, f'{tag}_windowpop_short_rank.npz' if q == 0.7 else f'{tag}_windowpop_short_rank_q{q}.npz')
        w_, wl = select_wp(wz, zt['rep_target'])
        mm = zt['rep_bucket'] == '>365d'
        ROB[short][cfg] = dict(n=int(mm.sum()), trip=float(t_[mm].mean()), bb=float(b_[mm].mean()), wp=float(w_[mm].mean()), L=int(inf[1]), wpL=int(wl), regress=reg,
                               d_bb=list(boot((t_[mm] - b_[mm]).astype(float))), d_wp=list(boot((t_[mm] - w_[mm]).astype(float))))
# 预注册解读规则
better = {k: [s for s in OUT if OUT[s]['tests'][f'trip-{k}']['user'][0] < 0 and OUT[s]['tests'][f'trip-{k}']['holm'] < 0.05] for k, _ in AA1}
noise = {k: [s for s in OUT if not (OUT[s]['tests'][f'trip-{k}']['user'][1] > 0 or OUT[s]['tests'][f'trip-{k}']['user'][2] < 0)] for k, _ in AA1}
tcge = [s for s in OUT if OUT[s]['tests']['trip-textcal']['user'][0] <= 0]
abl = {k: dict(nominal=[s for s in OUT if OUT[s]['tests'][f'trip-{k}']['user'][1] > 0], holm=[s for s in OUT if OUT[s]['tests'][f'trip-{k}']['user'][1] > 0 and OUT[s]['tests'][f'trip-{k}']['holm'] < 0.05],
           neg=[s for s in OUT if OUT[s]['tests'][f'trip-{k}']['user'][2] < 0]) for k, _ in AA2}
robc = {s: sum(1 for c in ROB[s].values() if c['d_wp'][1] > 0) for s in ROB}
RULE = dict(better=better, within_noise=noise, textcal_ge_trip=tcge, ablation=abl, robust_wp_sig_of5=robc,
            rule1='任一基线 ≥2 类目 Holm 显著优于 TRIP-short → 摘要点名并改定位' + ('：触发' if any(len(v) >= 2 for v in better.values()) else '：未触发'),
            rule3={s: ('不稳健（≤2/5）' if c <= 2 else f'{c}/5 显著') for s, c in robc.items()})
json.dump(dict(OUT=OUT, ROB=ROB, RULE=RULE), open(os.path.join(AA, 'aa_numbers.json'), 'w'), indent=1, ensure_ascii=False)


def fmt(t, h=None):
    mu, lo, hi = (1000 * x for x in t[:3])
    return f"{mu:+.1f}{'*' if lo > 0 or hi < 0 else ''}{'†' if h is not None and h < 0.05 else ''} [{lo:+.1f},{hi:+.1f}]"


for s, o in OUT.items():
    L.append(f"## {s}（n={o['n365']}；回归差异 {o['regress']}）")
    L.append('  Hit@10: ' + ' | '.join(f"{k} {v:.4f}" for k, v in o['hit'].items()))
    L.append('  选择: ' + ' | '.join(f"{k} {v}" for k, v in o['info'].items() if k in ('trip', 'knn', 'dn', 'textcal', 'unical', 'nocalib', 'idpop', 'windowpop', 'decaypop')))
    for k, v in o['tests'].items():
        L.append(f"  {v['fam']} {k}: {fmt(v['user'], v.get('holm'))} p={v['user'][3]:.4f} Holm={v.get('holm', float('nan')):.4f}" + (f" Holm14={v['holm14']:.4f}" if 'holm14' in v else ''))
    L.append('  全体用户: ' + ' | '.join(f"{k} {v:.4f}" for k, v in o['all_users'].items()) + ' ; TRIP−: ' + ' | '.join(f"{k} {fmt(v)}" for k, v in o['all_tests'].items()))
    L.append('')
L.append('## AA-3 稳健性（扩大网格）')
for s, r in ROB.items():
    for c, x in r.items():
        L.append(f"- {s} {c}（n={x['n']}，L={x['L']}，WP L={x['wpL']}，回归 {x['regress']}）：TRIP {x['trip']:.4f} bb {x['bb']:.4f} WP {x['wp']:.4f}；Δbb {fmt(x['d_bb'])}；ΔWP {fmt(x['d_wp'])}")
L += ['', '## 预注册解读规则', f"- 规则 1：{RULE['rule1']}；Holm 显著优于 TRIP-short 的类目：{better}",
      f"- 无显著差异（未校正区间含 0）的类目：{noise}；纯文本+校准点估计 ≥ TRIP-short：{tcge}",
      f"- 规则 2（消融，Holm 35）：{abl}", f"- 规则 3：Movies/Toys 对 WindowPop-short 显著的配置数 {robc} → {RULE['rule3']}"]
open(os.path.join(AA, 'AA_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


# ---------------- LaTeX ----------------
def cell(t, h=None):
    mu, lo, hi = (1000 * x for x in t[:3]); s = f'{mu:+.1f}'
    if lo > 0 or hi < 0: s = f'\\textbf{{{s}}}'
    if h is not None and h < 0.05: s += '$^\\dagger$'
    _fb = (lambda x, b: f'{x:+.2f}' if b and x != 0 and abs(x) < 0.05 else f'{x:+.1f}'); _b = lo > 0 or hi < 0  # 评审 17：加粗时近 0 端点印两位小数
    return s + f'\\,{{\\scriptsize[{_fb(lo, _b)},{_fb(hi, _b)}]}}'


NAME = {short: name for _, name, short in DS}; M = {}
M['Base'] = [f"{NAME[s]} & {o['hit']['trip']:.4f} & {o['hit']['knn']:.4f} & {cell(o['tests']['trip-knn']['user'], o['tests']['trip-knn']['holm'])} & "
             f"{o['hit']['dn']:.4f} & {cell(o['tests']['trip-dn']['user'], o['tests']['trip-dn']['holm'])} & {o['hit']['decaypop']:.4f} & "
             f"{cell(o['tests']['trip-decaypop']['user'], o['tests']['trip-decaypop']['holm'])} & {cell(o['tests']['decaypop-windowpop']['user'], o['tests']['decaypop-windowpop']['holm'])} & "
             f"{cell(o['tests']['trip-tripdec']['user'], o['tests']['trip-tripdec']['holm'])} \\\\" for s, o in OUT.items()]
M['Abl'] = [f"{NAME[s]} & " + ' & '.join(cell(o['tests'][f'trip-{k}']['user'], o['tests'][f'trip-{k}']['holm']) for k, _ in AA2) + ' \\\\' for s, o in OUT.items()]
M['Content'] = [f"{NAME[s]} & {o['hit']['trip']:.4f} & {o['all_users']['trip']:.4f} & {o['hit']['textcal']:.4f} & {cell(o['tests']['trip-textcal']['user'], o['tests']['trip-textcal']['holm'])} & "
                f"{o['all_users']['textcal']:.4f} & {o['hit']['unical']:.4f} & {cell(o['tests']['trip-unical']['user'], o['tests']['trip-unical']['holm'])} \\\\" for s, o in OUT.items()]
def cellb(t):
    mu, lo, hi = (1000 * x for x in t[:3]); v = f'{mu:+.1f}'
    return f'\\textbf{{{v}}}' if lo > 0 or hi < 0 else v
M['All'] = [f"{NAME[s]} & {o['all_users']['trip']:.4f} & " + ' & '.join(f"{o['all_users'][k]:.4f} & {cellb(o['all_tests'][k])}" for k in ('bb', 'windowpop', 'idpop', 'knn', 'textcal')) + ' \\\\' for s, o in OUT.items()]
st = lambda t: f"{1000 * t[0]:+.1f}{'*' if t[1] > 0 or t[2] < 0 else ''}"
M['Rob'] = [f"{NAME[s]} & " + ' & '.join(f"{st(x['d_bb'])} / {st(x['d_wp'])}" for x in r.values()) + ' \\\\' for s, r in ROB.items()]
open(os.path.join(HERE, 'tab_aa.tex'), 'w').write(''.join(f'\\newcommand{{\\AAtab{k}}}{{%\n' + '\n'.join(v) + '}\n' for k, v in M.items()))
print(open(os.path.join(HERE, 'tab_aa.tex')).read()[:3000])
