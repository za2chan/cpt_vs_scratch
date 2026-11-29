#!/usr/bin/env python3
"""Build the results report (HTML).

Inputs (all in this folder): report_data.json (build_data.py), bootstrap_main.json (bootstrap_ci.py
--ext ...), naive_baselines.json (naive_baselines.py), naive_vs_models_fc_ci.json (naive_ci.py),
report_style.css.html. Main analysis: 6 tasks; turning_chatter and samyang only in the appendix.
--no-1e-4 writes cpt_vs_scratch_results_no1e4.html without the A1 1e-4 arm (its section, rows and counts removed,
sections renumbered). Template text that exists only with / without that arm is wrapped in <!--1e4-->...<!--/1e4--> /
<!--no1e4-->...<!--/no1e4-->.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
S = HERE.parent
D = json.loads((HERE/'report_data.json').read_text())
CI = json.loads((HERE/'bootstrap_main.json').read_text())
NV = json.loads((HERE/'naive_baselines.json').read_text())
NVC = json.loads((HERE/'naive_vs_models_fc_ci.json').read_text())
CSS = (HERE/'report_style.css.html').read_text()
NO1E4 = '--no-1e-4' in sys.argv
T7 = pd.read_csv(S/'eval_tuned/results/fb14112cabd84c55/condition_budget_summary.csv')
B = D['budgets']; BL = [f'{b//1000}k' for b in B]; TASKS = D['tasks']
CLS = ['tep', 'sk_chemical', 'hydraulic_system', 'turning_chatter']
NAME = {'tep': 'TEP', 'sk_chemical': 'SK Chemical', 'turning_chatter': 'Turning Chatter', 'hydraulic_system': 'Hydraulic System',
        'samyang': 'Samyang', 'appliances_energy': 'Appliances Energy', 'tetouan_power': 'Tetouan Power', 'coal_fired_boiler': 'Coal-Fired Boiler'}
KIND = {t: ('분류', 'macro-F1', '높을수록 좋음') if t in CLS else ('예측', 'MSE', '낮을수록 좋음') for t in NAME}
CONDS = [('A1 1e-3', 'A1 CPT, LR 1e-3', 's1'), ('A2 1e-3', 'A2 scratch, LR 1e-3', 's2'), ('A1 1e-4', 'A1 CPT, LR 1e-4 (민감도)', 's3')][:2 if NO1E4 else 3]
NT = len(TASKS)
SGN = {t: 1 if t in CLS else -1 for t in NAME}
BX = [76700, 96000, 128000]; BXL = ['76.7k', '96k', '128k']    # seed-0 extension budgets (one training seed)
LS = json.loads((HERE/'loss_summary.json').read_text())          # loss_data.py


def fmt(t, v):
    return f'{v:.{4 if t == "tetouan_power" else 3}f}'


def sfmt(t, v):
    return ('+' if v > 0 else '−' if v < 0 else '±') + f'{abs(v):.{4 if t == "tetouan_power" else 3}f}'


def sig_counts(comp, tasks=TASKS):
    rows = CI['comparisons'][comp]
    return ([sum(rows[t][i]['lo'] > 0 for t in tasks) for i in range(len(B))],
            [sum(rows[t][i]['hi'] < 0 for t in tasks) for i in range(len(B))])


def sig_cells(comp, side):
    rows = CI['comparisons'][comp]
    key = (lambda r: r['lo'] > 0) if side > 0 else (lambda r: r['hi'] < 0)
    return {t: [f'{r["N"]//1000}k' for r in rows[t] if key(r)] for t in TASKS}


def model_keys(c):
    return [k for k in c if k not in ('naive', 'source') and not (NO1E4 and 'A1 1e-4' in k)]


def panel(t):
    W, H, L, R, T, Bm = 300, 190, 48, 12, 26, 30
    tab, ref = D['table'][t], D['refs'][t]
    vals = [tab[c][str(n)][0] for c, _, _ in CONDS for n in B + BX] + [ref['A0']]
    lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.12 or 0.01; lo, hi = lo - pad, hi + pad
    x = lambda n: L + np.log(n / B[0]) / np.log(BX[-1] / B[0]) * (W - L - R)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - Bm)
    d = 4 if t == 'tetouan_power' else 3
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{NAME[t]} {KIND[t][1]} by budget">',
         f'<text class="ct" x="{L}" y="14">{NAME[t]}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">{KIND[t][1]} · {KIND[t][2]}</text>']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        s.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tk" x="{L-6}" y="{y(v)+3:.1f}" text-anchor="end">{v:.{d}f}</text>')
    for n, b in zip(B + BX[-1:], BL + BXL[-1:]):                 # 76.7k and 96k sit close to 64k: points only, no tick label
        s.append(f'<text class="tk" x="{x(n):.1f}" y="{H-12}" text-anchor="middle">{b}</text>')
    s.append(f'<line class="vmark" x1="{x(BX[0]):.1f}" x2="{x(BX[0]):.1f}" y1="{T}" y2="{H-Bm}"><title>N=76.7k (A0 학습량 추정치)</title></line>')
    s.append(f'<line class="ref" x1="{L}" x2="{W-R}" y1="{y(ref["A0"]):.1f}" y2="{y(ref["A0"]):.1f}"><title>A0 (공개 MOMENT-small) {ref["A0"]:.{d}f}</title></line>')
    for c, label, cls in CONDS:
        pts = [(x(n), y(tab[c][str(n)][0]), tab[c][str(n)]) for n in B]
        ext = [(x(n), y(tab[c][str(n)][0]), tab[c][str(n)][0]) for n in BX]
        s.append(f'<polyline class="ln {cls}" points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_, _ in pts)}"/>')
        s.append(f'<polyline class="ln ext {cls}" points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_, *_ in pts[-1:] + ext)}"/>')
        for (a, b_, (m, sd)), bl in zip(pts, BL):
            s.append(f'<circle class="pt {cls}" cx="{a:.1f}" cy="{b_:.1f}" r="3.2"><title>{label} · N={bl} · {m:.{d}f} (seed sd {sd:.{d}f})</title></circle>')
        for (a, b_, m), bl in zip(ext, BXL):
            s.append(f'<circle class="pt ext {cls}" cx="{a:.1f}" cy="{b_:.1f}" r="3"><title>{label} · N={bl} · {m:.{d}f} (학습 seed 0만)</title></circle>')
    return ''.join(s) + '</svg>'


def head_row():
    return f'<thead><tr><th>조건</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead>'


def results_table(t):
    tab, ref = D['table'][t], D['refs'][t]
    rows = [f'<tr><th scope="row">{label}</th>' + ''.join(f'<td class="num">{fmt(t, tab[c][str(n)][0])}<span class="sd">±{fmt(t, tab[c][str(n)][1])}</span></td>' for n in B) +
            ''.join(f'<td class="num{" ext" if i == 0 else ""}">{fmt(t, tab[c][str(n)][0])}<span class="sd">seed 0</span></td>' for i, n in enumerate(BX)) + '</tr>'
            for c, label, _ in CONDS]
    hd = (f'<thead><tr><th>조건</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}'
          + ''.join(f'<th class="num{" ext" if i == 0 else ""}">{b}</th>' for i, b in enumerate(BXL)) + '</tr></thead>')
    src = ' · 넓힌 LR 범위로 재평가한 결과' if t == 'appliances_energy' else ''
    return (f'<h3>{NAME[t]} <span class="muted">· {KIND[t][0]} · {KIND[t][1]} ({KIND[t][2]}){src}</span></h3>'
            f'<p class="small">기준 모델: A0 {fmt(t, ref["A0"])} · v3_small {fmt(t, ref["v3_small"])} · R {fmt(t, ref["R"])} (±{fmt(t, ref["R_sd"])})</p>'
            f'<div class="table-wrap"><table>{hd}<tbody>{"".join(rows)}</tbody></table></div>')


def delta_table():
    ci = CI['comparisons']['A1 1e-3 vs A2 1e-3']; rows = []
    for t in TASKS:
        cells = []
        for i, n in enumerate(B):
            r, sd, ag = ci[t][i], D['delta_sd'][t][i], D['delta_seed_agree'][t][i]
            sig = r['lo'] > 0 or r['hi'] < 0
            cls = ('pos' if r['delta'] > 0 else 'neg') if sig else ''
            v = f'<strong>{sfmt(t, r["delta"])} ●</strong>' if sig else sfmt(t, r['delta'])
            cells.append(f'<td class="num {cls}">{v}<span class="sd">[{sfmt(t, r["lo"])}, {sfmt(t, r["hi"])}]</span><span class="sd">seed ±{fmt(t, sd)} · {ag}/3</span></td>')
        nb = CI['blocks'].get(t, CI['blocks'].get(t + '_zone1'))
        rows.append(f'<tr><th scope="row">{NAME[t]}<span class="sd">블록 {nb:,}개</span></th>{"".join(cells)}</tr>')
    pos, neg = sig_counts('A1 1e-3 vs A2 1e-3')
    rows.append('<tr class="sum"><th scope="row">A1이 이긴 task (점추정)</th>' + ''.join(f'<td class="num"><strong>{D["wins"][str(n)]}/{NT}</strong></td>' for n in B) + '</tr>')
    rows.append('<tr class="sum"><th scope="row">유의: A1 우위 · A2 우위</th>' + ''.join(f'<td class="num">{a}/{NT} · {b}/{NT}</td>' for a, b in zip(pos, neg)) + '</tr>')
    rows.append('<tr class="sum2"><th scope="row">참고: 이전 평가 (MLP, 고정)의 A1 승수</th>' + ''.join(f'<td class="num">{w}/{NT}</td>' for w in D['wins_old']) + '</tr>')
    return f'<div class="table-wrap"><table><thead><tr><th>task</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def ci_count_table(comps):
    rows = []
    for comp, label in comps:
        pos, neg = sig_counts(comp)
        rows.append(f'<tr><th scope="row">{label}</th>' + ''.join(f'<td class="num">{a}/{NT} · {b}/{NT}</td>' for a, b in zip(pos, neg)) +
                    f'<td class="num"><strong>{sum(pos)}</strong> · <strong>{sum(neg)}</strong></td></tr>')
    return (f'<div class="table-wrap"><table><thead><tr><th>비교 (앞 · 뒤가 유의하게 나은 task 수)</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}'
            f'<th class=num>{NT*len(B)}칸 합</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def sens_detail():
    rows = []
    for key, label in [('vs_A1', 'A1 1e-4 − A1 1e-3'), ('vs_A2', 'A1 1e-4 − A2 1e-3')]:
        for t in TASKS:
            rows.append(f'<tr><th scope="row">{label}</th><td>{NAME[t]}</td>' + ''.join(f'<td class="num {"pos" if v > 0 else "neg"}">{sfmt(t, v)}</td>' for v in D['sens'][t][key]) + '</tr>')
    return f'<div class="table-wrap"><table><thead><tr><th>비교</th><th>task</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def loss_table(key, dg=5):
    """Budget-N rows from loss_summary.json: 2k–64k mean ± training-seed SD, 76.7k–128k seed 0."""
    T = LS[key]; rows = []
    for c, label, _ in CONDS:
        v = T[c]
        rows.append(f'<tr><th scope="row">{label}</th>' +
                    ''.join(f'<td class="num">{np.mean(v[str(n)]):.{dg}f}<span class="sd">±{np.std(v[str(n)], ddof=1):.{dg}f}</span></td>' for n in B) +
                    ''.join(f'<td class="num{" ext" if i == 0 else ""}">{v[str(n)][0]:.{dg}f}<span class="sd">seed 0</span></td>' for i, n in enumerate(BX)) + '</tr>')
    a, b = T['A1 1e-3'], T['A2 1e-3']
    rows.append('<tr class="sum"><th scope="row">A1 1e-3 − A2 1e-3</th>' +
                ''.join(f'<td class="num">{np.mean(a[str(n)]) - np.mean(b[str(n)]):+.{dg}f}</td>' for n in B) +
                ''.join(f'<td class="num{" ext" if i == 0 else ""}">{a[str(n)][0] - b[str(n)][0]:+.{dg}f}</td>' for i, n in enumerate(BX)) + '</tr>')
    rows.append('<tr class="sum2"><th scope="row">참고: 같은 차이, seed 0만</th>' +
                ''.join(f'<td class="num">{a[str(n)][0] - b[str(n)][0]:+.{dg}f}</td>' for n in B) + f'<td colspan="{len(BX)}"></td></tr>')
    hd = (f'<thead><tr><th>조건</th>{"".join(f"<th class=num>{b_}</th>" for b_ in BL)}'
          + ''.join(f'<th class="num{" ext" if i == 0 else ""}">{b_}</th>' for i, b_ in enumerate(BXL)) + '</tr></thead>')
    return f'<div class="table-wrap"><table>{hd}<tbody>{"".join(rows)}</tbody></table></div>'


def val_stable_table():
    """Validation loss of the saved stable states (constant peak LR, before any decay)."""
    steps_ = sorted(LS['val_stable']['A1 1e-3'], key=int); rows = []
    for c, label, _ in CONDS:
        v = LS['val_stable'][c]
        cells = []
        for k in steps_:
            xs = [x for x in v[k] if x is not None]
            cells.append(f'<td class="num">{np.mean(xs):.5f}<span class="sd">{"±" + format(np.std(xs, ddof=1), ".5f") if len(xs) > 1 else "seed 0"}</span></td>')
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return (f'<div class="table-wrap"><table><thead><tr><th>stable 상태 (step)</th>{"".join(f"<th class=num>{int(k):,}</th>" for k in steps_)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def line_chart(title, sub, series, xmin, xmax, ticks, d=3, zero=False, aria=''):
    """series: (cls, label, [(x, y)], ext). Log x axis. ext series are dashed with hollow markers."""
    W, H, L, R, T, Bm = 300, 190, 52, 12, 26, 30
    ys = [y for *_, pts, _ in series for _, y in pts] + ([0.0] if zero else [])
    lo, hi = min(ys), max(ys); pad = (hi - lo) * 0.08 or 0.01; lo, hi = lo - pad, hi + pad
    x = lambda v: L + np.log(v / xmin) / np.log(xmax / xmin) * (W - L - R)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - Bm)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{aria or title}">',
         f'<text class="ct" x="{L}" y="14">{title}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">{sub}</text>']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        s.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tk" x="{L-6}" y="{y(v)+3:.1f}" text-anchor="end">{v:{"+" if zero else ""}.{d}f}</text>')
    if zero:
        s.append(f'<line class="zero" x1="{L}" x2="{W-R}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    for v, b in ticks:
        s.append(f'<text class="tk" x="{x(v):.1f}" y="{H-12}" text-anchor="middle">{b}</text>')
    for cls, label, pts, ext in series:
        s.append(f'<polyline class="ln{" ext" if ext else ""} {cls}" points="{" ".join(f"{x(a):.1f},{y(b_):.1f}" for a, b_ in pts)}"/>')
    for cls, label, pts, ext in series:
        if len(pts) <= 12:
            for i, (a, b_) in enumerate(pts):
                if ext and i == 0:
                    continue
                s.append(f'<circle class="pt{" ext" if ext else ""} {cls}" cx="{x(a):.1f}" cy="{y(b_):.1f}" r="{3 if ext else 3.2}"><title>{label} · {kfmt(int(a))} · {b_:.{d+2}f}</title></circle>')
    return ''.join(s) + '</svg>'


def loss_charts():
    C = LS['bins']['center']; xmn, xmx = 300, LS['end']
    st_ticks = [(1000, '1k'), (4000, '4k'), (16000, '16k'), (64000, '64k'), (LS['end'], '115k')]
    cur, gap = [], []
    for c, label, cls in CONDS:
        m = [(a, b_) for a, b_ in zip(C, LS['curve'][c]) if b_ is not None and a >= xmn]
        e = [(a, b_) for a, b_ in zip(C, LS['curve_s0'][c]) if b_ is not None]
        cur += [(cls, label, m, False), (cls, label + ' (seed 0)', m[-1:] + e, True)]
    for c, label, cls in [x for x in CONDS if x[0] != 'A2 1e-3']:
        m = [(a, b_) for a, b_ in zip(C, LS['gap'][c]) if b_ is not None and a >= 1000]
        e = [(a, b_) for a, b_ in zip(C, LS['gap_s0'][c]) if b_ is not None]
        lab = f'A2 − {c.split()[0]} {c.split()[1]}'
        gap += [(cls, lab, m, False), (cls, lab + ' (seed 0)', m[-1:] + e, True)]
    bud_ticks = list(zip(B, BL)) + [(BX[-1], BXL[-1])]
    vb, vg = [], []
    for c, label, cls in CONDS:
        v = LS['val'][c]; m = [(n, float(np.mean(v[str(n)]))) for n in B]
        vb += [(cls, label, m, False), (cls, label + ' (seed 0)', m[-1:] + [(n, v[str(n)][0]) for n in BX], True)]
    for c, label, cls in [x for x in CONDS if x[0] != 'A2 1e-3']:
        a, b = LS['val'][c], LS['val']['A2 1e-3']; lab = f'A2 − {c.split()[0]} {c.split()[1]}'
        m = [(n, float(np.mean(b[str(n)]) - np.mean(a[str(n)]))) for n in B]
        vg += [(cls, lab, m, False), (cls, lab + ' (seed 0)', m[-1:] + [(n, b[str(n)][0] - a[str(n)][0]) for n in BX], True)]
    return ''.join(f'<figure class="chart">{f}</figure>' for f in [
        line_chart('(a) train loss', '학습 step · stable 구간', cur, xmn, xmx, st_ticks, 3),
        line_chart('(b) val 복원 loss', '예산 N 모델', vb, B[0], BX[-1], bud_ticks, 3),
        line_chart('(c) train loss 차이 (A2 − A1)', '+면 A1이 낮음 · 같은 seed 짝', gap, 1000, xmx, st_ticks, 3, zero=True),
        line_chart('(d) val 복원 loss 차이 (A2 − A1)', '+면 A1이 낮음', vg, B[0], BX[-1], bud_ticks, 4, zero=True)])


def reach_s0(a_key='A1 1e-3'):
    """Seed 0: for each A1 budget, the first A2 budget whose val loss is at or below it."""
    a, b = LS['val'][a_key], LS['val']['A2 1e-3']; NN = B + BX
    return {n: next((m for m in NN if b[str(m)][0] <= a[str(n)][0]), None) for n in NN}


def saving_table():
    a1 = np.array(D['val']['A1_sS_lr1e-3']['mean']); a2 = np.array(D['val']['A2_sS_lr1e-3']['mean']); lb = np.log(np.array(B, float))
    cells = ['64k 안에서 도달 못 함' if v < a2.min() else f'약 {np.exp(np.interp(v, a2[::-1], lb[::-1]))/1000:.1f}k' for v in a1]
    return (f'<div class="table-wrap"><table><thead><tr><th>A1 1e-3 예산</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead>'
            f'<tbody><tr><th scope="row">A2가 같은 val 복원 loss에 도달하는 step</th>{"".join(f"<td class=num>{c}</td>" for c in cells)}</tr></tbody></table></div>')


def ref_table():
    rows = []
    for t in TASKS:
        n, r = NV[t], D['refs'][t]
        if t in CLS:
            nv = f"{n['stratified_macro_f1']:.3f}<span class=sd>acc {n['stratified_accuracy']:.3f}</span>"
            note = f"균등 무작위 {n['uniform_macro_f1']:.3f} · 최빈 클래스 {n['majority_macro_f1']:.3f}"
        else:
            nv = f"{fmt(t, n['persistence_mse'])}<span class=sd>MAE {fmt(t, n['persistence_mae'])}</span>"
            c = NVC[t]; keys = model_keys(c)
            note = (f"모델 {len(keys)}개 모두 persistence보다 유의하게 나음" if all(c[k][2] < 0 for k in keys)
                    else f"유의하게 나음 {sum(c[k][2] < 0 for k in keys)}/{len(keys)}")
        rows.append(f"<tr><th scope=row>{NAME[t]}</th><td class=num>{nv}</td><td class=num>{fmt(t, r['R'])}<span class=sd>±{fmt(t, r['R_sd'])}</span></td>"
                    f"<td class=num>{fmt(t, r['A0'])}</td><td class=num>{fmt(t, r['v3_small'])}</td><td>{note}</td></tr>")
    return ('<div class="table-wrap"><table><thead><tr><th>task</th><th class=num>naive</th><th class=num>R</th><th class=num>A0</th><th class=num>v3_small</th><th>비고</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def tuning_table():
    rows = []
    for t in TASKS:
        g = D['tuning']['per_task'][t]
        rows.append(f'<tr><th scope="row">{NAME[t]}</th><td>{", ".join(f"{k} ({v})" for k, v in g["lrs"].items())}</td>'
                    f'<td class="num">{100*g["edge"]:.0f}%</td><td class="num">{100*g["hit"]:.0f}%</td><td class="num">{g["ep_med"]:.0f}</td></tr>')
    return ('<div class="table-wrap"><table><thead><tr><th>task</th><th>선택된 LR (기록 수)</th><th class=num>범위 끝</th><th class=num>최대 epoch 도달</th>'
            f'<th class=num>best epoch 중앙값</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def rank_table():
    b = lambda x: x[0] + ('' if x[1] == 0 else f' · {x[1]//1000}k')
    rows = [f'<tr><th scope="row">{NAME[t]}</th><td class="num">{RK[t]["rho"]:+.2f}</td><td>{b(RK[t]["best_old"])}</td><td>{b(RK[t]["best_new"])}</td></tr>' for t in TASKS]
    return ('<div class="table-wrap"><table><thead><tr><th>task</th><th class=num>순위 상관 (Spearman)</th><th>이전 1위</th><th>현재 1위</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def steps_table():
    a0 = CI['comparisons']['A2 1e-3 vs A0']; rows = []
    for t in TASKS:
        tab = D['table'][t]['A2 1e-3']; r = a0[t][-1]
        sig = 'A2 우위' if r['lo'] > 0 else 'A0 우위' if r['hi'] < 0 else '차이 없음'
        rows.append(f'<tr><th scope="row">{NAME[t]}</th><td class=num>{fmt(t, D["refs"][t]["A0"])}</td><td class=num>{fmt(t, tab["32000"][0])}</td>'
                    f'<td class=num>{fmt(t, tab["64000"][0])}</td><td class=num>{sfmt(t, r["delta"])}<span class=sd>[{sfmt(t, r["lo"])}, {sfmt(t, r["hi"])}]</span></td><td>{sig}</td></tr>')
    return ('<div class="table-wrap"><table><thead><tr><th>task</th><th class=num>A0 (Pile 약 76.7k step)</th><th class=num>A2 32k</th><th class=num>A2 64k</th>'
            f'<th class=num>A2 64k − A0 (+면 A2 나음)</th><th>95% 신뢰구간 기준</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def turning_table():
    t7 = T7[T7.task == 'turning_chatter'].set_index(['cond', 'N']).p_mean
    ex = D['table']['turning_chatter']; rows = []
    for c, label, _ in CONDS:
        rows.append(f'<tr><th scope="row">{label}</th>' + ''.join(
            f'<td class="num">{ex[c][str(n)][0]:.3f}<span class="sd">Table 7 범위: {t7[(c, n)]:.3f}</span></td>' for n in B) + '</tr>')
    return (f'<div class="table-wrap"><table>{head_row()}<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="small">macro-F1, 위: 넓힌 LR 범위 재평가 · 아래: Table 7 범위. A0: 넓힌 범위 {D["refs"]["turning_chatter"]["A0"]:.3f} · Table 7 범위 {t7[("A0", 0)]:.3f}</p>')


def sy_key(c, n):
    return f"('{c}', {n})"


def samyang_panel():
    """Samyang MSE by budget with the A0 and persistence references."""
    t = 'samyang'; W, H, L, R, T, Bm = 300, 190, 48, 12, 26, 30
    tab, ref, nv = D['table'][t], D['refs'][t], SY['naive']
    vals = [tab[c][str(n)][0] for c, _, _ in CONDS for n in B] + [ref['A0'], nv]
    lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.12; lo, hi = lo - pad, hi + pad
    x = lambda i: L + i * (W - L - R) / (len(B) - 1)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - Bm)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Samyang MSE by budget">',
         f'<text class="ct" x="{L}" y="14">Samyang</text><text class="cs" x="{W-R}" y="14" text-anchor="end">MSE · 낮을수록 좋음</text>']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        s.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tk" x="{L-6}" y="{y(v)+3:.1f}" text-anchor="end">{v:.3f}</text>')
    for i, b in enumerate(BL):
        s.append(f'<text class="tk" x="{x(i):.1f}" y="{H-12}" text-anchor="middle">{b}</text>')
    s.append(f'<line class="ref" x1="{L}" x2="{W-R}" y1="{y(ref["A0"]):.1f}" y2="{y(ref["A0"]):.1f}"><title>A0 (공개 MOMENT-small) {ref["A0"]:.3f}</title></line>')
    s.append(f'<line class="naive" x1="{L}" x2="{W-R}" y1="{y(nv):.1f}" y2="{y(nv):.1f}"><title>persistence (마지막 값 유지) {nv:.3f}</title></line>'
             f'<text class="tk" x="{W-R}" y="{y(nv)+13:.1f}" text-anchor="end">persistence {nv:.3f}</text>')
    for c, label, cls in CONDS:
        pts = [(x(i), y(tab[c][str(n)][0]), tab[c][str(n)]) for i, n in enumerate(B)]
        s.append(f'<polyline class="ln {cls}" points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_, _ in pts)}"/>')
        for (a, b_, (m, sd)), bl in zip(pts, BL):
            s.append(f'<circle class="pt {cls}" cx="{a:.1f}" cy="{b_:.1f}" r="3.2"><title>{label} · N={bl} · {m:.3f} (seed sd {sd:.3f})</title></circle>')
    return ''.join(s) + '</svg>'


def samyang_naive_chart():
    """(model - persistence) MSE with the block-bootstrap 95% interval; 0 = persistence."""
    W, H, L, R, T, Bm = 300, 190, 52, 12, 26, 30
    nv = SY['naive']
    rows = {c: [(SY[sy_key(c, n)][0] - nv, SY[sy_key(c, n)][1], SY[sy_key(c, n)][2]) for n in B] for c, _, _ in CONDS}
    a0 = (SY['A0'][0] - nv, SY['A0'][1], SY['A0'][2])
    vals = [v for r in rows.values() for x_ in r for v in x_] + list(a0) + [0.0]
    lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.06; lo, hi = lo - pad, hi + pad
    x = lambda i: L + i * (W - L - R) / (len(B) - 1)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - Bm)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Samyang model minus persistence MSE">',
         f'<text class="ct" x="{L}" y="14">모델 − persistence</text><text class="cs" x="{W-R}" y="14" text-anchor="end">MSE 차이 · −면 모델이 나음</text>']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        s.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tk" x="{L-6}" y="{y(v)+3:.1f}" text-anchor="end">{v:+.2f}</text>')
    for i, b in enumerate(BL):
        s.append(f'<text class="tk" x="{x(i):.1f}" y="{H-12}" text-anchor="middle">{b}</text>')
    s.append(f'<line class="naive" x1="{L}" x2="{W-R}" y1="{y(0):.1f}" y2="{y(0):.1f}"><title>persistence 기준 (0)</title></line>')
    s.append(f'<line class="ref" x1="{L}" x2="{W-R}" y1="{y(a0[0]):.1f}" y2="{y(a0[0]):.1f}"><title>A0 − persistence {a0[0]:+.3f} [95% {a0[1]:+.3f}, {a0[2]:+.3f}]</title></line>')
    for c, label, cls in CONDS:
        r = rows[c]
        band = [f'{x(i):.1f},{y(v[2]):.1f}' for i, v in enumerate(r)] + [f'{x(i):.1f},{y(v[1]):.1f}' for i, v in reversed(list(enumerate(r)))]
        s.append(f'<polygon class="band {cls}" points="{" ".join(band)}"/>')
    for c, label, cls in CONDS:
        r = rows[c]
        s.append(f'<polyline class="ln {cls}" points="{" ".join(f"{x(i):.1f},{y(v[0]):.1f}" for i, v in enumerate(r))}"/>')
        for i, v in enumerate(r):
            s.append(f'<circle class="pt {cls}" cx="{x(i):.1f}" cy="{y(v[0]):.1f}" r="3.2"><title>{label} · N={BL[i]} · {v[0]:+.3f} [95% {v[1]:+.3f}, {v[2]:+.3f}]</title></circle>')
    return ''.join(s) + '</svg>'


def samyang_table():
    nv = SY['naive']; rows = []
    for c, label, _ in CONDS:
        rows.append(f'<tr><th scope="row">{label}</th>' + ''.join(
            f'<td class="num">{SY[sy_key(c, n)][0]:.3f}<span class="sd">[{SY[sy_key(c, n)][1]:+.2f}, {SY[sy_key(c, n)][2]:+.2f}]</span></td>' for n in B) + '</tr>')
    return (f'<div class="table-wrap"><table>{head_row()}<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="small">MSE (seed 3개 × head seed 3개 평균). 괄호는 모델 − persistence 차이의 block bootstrap 95% 구간이고, 모든 칸이 0을 포함합니다. '
            f'persistence {nv:.3f} · A0 {SY["A0"][0]:.3f} [{SY["A0"][1]:+.2f}, {SY["A0"][2]:+.2f}] · v3 small {D["refs"]["samyang"]["v3_small"]:.3f} · 무작위 초기화 R {D["refs"]["samyang"]["R"]:.3f}</p>')


EXT0 = json.loads((HERE/'ext_seed0_ci.json').read_text())
EXT_T = ['tep', 'sk_chemical', 'hydraulic_system', 'appliances_energy', 'tetouan_power', 'coal_fired_boiler']
EXT_N = [(64000, '64k'), (76700, '76.7k'), (96000, '96k'), (128000, '128k')]


EXT_COMPS = [('A2_lr1e-3_s0_N{n}|A0', 'A2 1e-3 − A0'), ('A1_lr1e-3_s0_N{n}|A0', 'A1 1e-3 − A0'), ('A1_lr1e-4_s0_N{n}|A0', 'A1 1e-4 − A0'),
             ('A1_lr1e-3_s0_N{n}|A2_lr1e-3_s0_N{n}', 'A1 1e-3 − A2 1e-3'), ('A1_lr1e-4_s0_N{n}|A2_lr1e-3_s0_N{n}', 'A1 1e-4 − A2 1e-3')]
EXT_COMPS = [c for c in EXT_COMPS if not (NO1E4 and 'lr1e-4' in c[0])]


def ext_ci_table():
    rows = []
    for key, lab in EXT_COMPS:
        rows.append(f'<tr class="grp"><th scope="rowgroup" colspan="{len(EXT_T)+1}">{lab}</th></tr>')
        for n, b in EXT_N:
            cells = []
            for t in EXT_T:
                d, lo, hi = EXT0['ci'][t][key.format(n=n)]
                cls = 'pos' if lo > 0 else 'neg' if hi < 0 else ''
                cells.append(f'<td class="num {cls}">{sfmt(t, d)}{" ●" if cls else ""}</td>')
            rows.append(f'<tr><th scope="row">{b}</th>{"".join(cells)}</tr>')
    return ('<div class="table-wrap"><table><thead><tr><th>+면 앞쪽이 나음</th>' + ''.join(f'<th class=num>{NAME[t]}</th>' for t in EXT_T) +
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def ext_counts(key, n):
    v = [EXT0['ci'][t][key.format(n=n)] for t in EXT_T]
    return sum(x[1] > 0 for x in v), sum(x[2] < 0 for x in v)


CB = json.loads((HERE/'cross_budget.json').read_text())
CBN = B + CB['ext_budgets']; CBL = BL + BXL


def kfmt(n):
    return '—' if n is None else f'{n//1000}k' if n % 1000 == 0 else f'{n/1000:.1f}k'


def cross_heatmap(t, row='A1 1e-3'):
    """A1(N1) − A2(N2) for every budget pair; + (blue) = A1 better. Opacity ∝ |difference| / task max."""
    M = CB['matrix'][row][t]; d = 4 if t == 'tetouan_power' else 3
    W, L, R, T, ch, gap = 300, 40, 8, 44, 17, 6
    cw = (W - L - R - gap) / len(CBN); H = T + ch * len(B) + 24
    x = lambda j: L + j * cw + (gap if j >= len(B) else 0)
    m = max(abs(c['d']) for r in M for c in r) or 1
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{NAME[t]} cross-budget differences">',
         f'<text class="ct" x="{L}" y="14">{NAME[t]}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">+면 A1이 나음 · {KIND[t][1]}</text>',
         f'<text class="tk" x="{L}" y="{T-17}">A2 예산 →</text><text class="tk" x="{x(len(B)):.1f}" y="{T-17}">seed 0</text>']
    for j, b in enumerate(CBL):
        s.append(f'<text class="tk" x="{x(j)+cw/2:.1f}" y="{T-5}" text-anchor="middle">{b.replace("76.7k", "77k")}</text>')
    for i, b in enumerate(BL):
        y = T + i * ch
        s.append(f'<text class="tk" x="{L-5}" y="{y+ch/2+3.5:.1f}" text-anchor="end">{b}</text>')
        for j, c in enumerate(M[i]):
            cls = 's1' if c['d'] > 0 else 's2'; op = 0.08 + 0.82 * abs(c['d']) / m; sig = c['lo'] > 0 or c['hi'] < 0
            s.append(f'<rect class="hm {cls}" x="{x(j)+0.5:.1f}" y="{y+0.5:.1f}" width="{cw-1:.1f}" height="{ch-1}" fill-opacity="{op:.2f}">'
                     f'<title>{row.split()[0]} {b} − A2 {CBL[j]}: {sfmt(t, c["d"])} [{sfmt(t, c["lo"])}, {sfmt(t, c["hi"])}] · 학습 seed 조합 {c["agree"]}/{c["n_pairs"]} 같은 방향</title></rect>')
            if sig:
                s.append(f'<circle class="hmdot" cx="{x(j)+cw/2:.1f}" cy="{y+ch/2:.1f}" r="2.4"/>')
        s.append(f'<rect class="hmdiag" x="{x(i)+0.5:.1f}" y="{y+0.5:.1f}" width="{cw-1:.1f}" height="{ch-1}"/>')
    s.append(f'<text class="tk" x="{L-5}" y="{T-5}" text-anchor="end">A1</text>'
             f'<text class="tk" x="{W-R}" y="{H-6}" text-anchor="end">가장 진한 칸 |차이| {m:.{d}f}</text>')
    return ''.join(s) + '</svg>'


def pooled_heatmap(kind, row='A1 1e-3'):
    """Mean over the kind's 3 tasks of (A1(N1) − A2(N2)) / task seed SD; + (blue) = A1 better."""
    M = CB['pooled'][row][kind]; ts = TASKS[:3] if kind == 'classification' else TASKS[3:]
    W, L, R, T, ch, gap = 300, 40, 8, 44, 17, 6
    cw = (W - L - R - gap) / len(CBN); H = T + ch * len(B) + 24
    x = lambda j: L + j * cw + (gap if j >= len(B) else 0)
    m = max(abs(c['z']) for k in CB['pooled'][row].values() for r in k for c in r)     # one scale for both kinds
    title = '분류 3개 (macro-F1)' if kind == 'classification' else '예측 3개 (MSE)'
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title} pooled cross-budget differences">',
         f'<text class="ct" x="{L}" y="14">{title}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">+면 A1이 나음 · seed 표준편차 단위</text>',
         f'<text class="tk" x="{L}" y="{T-17}">A2 예산 →</text><text class="tk" x="{x(len(B)):.1f}" y="{T-17}">seed 0</text>']
    for j, b in enumerate(CBL):
        s.append(f'<text class="tk" x="{x(j)+cw/2:.1f}" y="{T-5}" text-anchor="middle">{b.replace("76.7k", "77k")}</text>')
    for i, b in enumerate(BL):
        y = T + i * ch
        s.append(f'<text class="tk" x="{L-5}" y="{y+ch/2+3.5:.1f}" text-anchor="end">{b}</text>')
        for j, c in enumerate(M[i]):
            cls = 's1' if c['z'] > 0 else 's2'; sig = c['lo'] > 0 or c['hi'] < 0
            s.append(f'<rect class="hm {cls}" x="{x(j)+0.5:.1f}" y="{y+0.5:.1f}" width="{cw-1:.1f}" height="{ch-1}" fill-opacity="{0.08 + 0.72 * abs(c["z"]) / m:.2f}">'
                     f'<title>{row.split()[0]} {b} − A2 {CBL[j]}: {c["z"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] · 유의한 task: A1 {c["n_a1"]} · A2 {c["n_a2"]} (3개 중)</title></rect>'
                     f'<text class="hmv{" sig" if sig else ""}" x="{x(j)+cw/2:.1f}" y="{y+ch/2+3:.1f}" text-anchor="middle">{c["z"]:+.1f}</text>')
        s.append(f'<rect class="hmdiag" x="{x(i)+0.5:.1f}" y="{y+0.5:.1f}" width="{cw-1:.1f}" height="{ch-1}"/>')
    s.append(f'<text class="tk" x="{L-5}" y="{T-5}" text-anchor="end">A1</text>')
    return ''.join(s) + '</svg>'


def cross_summary(row='A1 1e-3'):
    rows = []
    for t in TASKS:
        cells = []
        for r in CB['summary'][row][t]:
            main_ = '64k 안에서 못 따라잡음' if r['ci'] is None else f"A2 {kfmt(r['ci'])}"
            pt = (f"점추정 A2 {kfmt(r['point'])}" if r['point'] is not None else
                  '점추정: 64k 안에서 못 따라잡음' + (f" (seed 0 {kfmt(r['ext_point'])})" if r['ext_point'] else ' (seed 0 128k도 못 미침)'))
            cells.append(f'<td class="num{" neg" if r["ci"] is None else ""}"><strong>{main_}</strong><span class="sd">{pt}</span></td>')
        rows.append(f'<tr><th scope="row">{NAME[t]}</th>{"".join(cells)}</tr>')
    if row == 'A1 1e-3':
        a1 = np.array(D['val']['A1_sS_lr1e-3']['mean']); a2 = np.array(D['val']['A2_sS_lr1e-3']['mean']); lb = np.log(np.array(B, float))
        v = ['64k 안에서 못 따라잡음' if u < a2.min() else f'A2 약 {np.exp(np.interp(u, a2[::-1], lb[::-1]))/1000:.1f}k' for u in a1]
        rows.append('<tr class="sum2"><th scope="row">참고: val 복원 loss (§2)</th>' + ''.join(f'<td class="num">{c}</td>' for c in v) + '</tr>')
    return (f'<div class="table-wrap"><table><thead><tr><th>{row} 예산</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


COMPS = [('A1-A2', 'A1 1e-3 vs A2 1e-3', 'A1 − A2 (H1·H2)', 's1'), ('A1-A0', 'A1 1e-3 vs A0', 'A1 − A0 (추가 학습의 가치)', 's4')]
COMPS_B = [('A1b-A2', 'A1 1e-4 vs A2 1e-3', 'A1(1e-4) − A2', 's3'), ('A1b-A0', 'A1 1e-4 vs A0', 'A1(1e-4) − A0', 's4')]


def seed_chart(t, comps=None):
    comps = comps or COMPS
    W, H, L, R, T, Bm = 300, 190, 52, 12, 26, 30
    sd = D['seed_delta'][t]
    vals = [v for k, _, _, _ in comps for n in B for v in sd[k][str(n)]] + [0.0]
    lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.12 or 0.01; lo, hi = lo - pad, hi + pad
    x = lambda i: L + i * (W - L - R) / (len(B) - 1)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - Bm)
    d = 4 if t == 'tetouan_power' else 3
    s_ = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{NAME[t]} paired differences by budget">',
          f'<text class="ct" x="{L}" y="14">{NAME[t]}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">+면 A1이 나음 · {KIND[t][1]}</text>']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        s_.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tk" x="{L-6}" y="{y(v)+3:.1f}" text-anchor="end">{v:+.{d}f}</text>')
    s_.append(f'<line class="zero" x1="{L}" x2="{W-R}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    for i, b in enumerate(BL):
        s_.append(f'<text class="tk" x="{x(i):.1f}" y="{H-12}" text-anchor="middle">{b}</text>')
    for k, _, label, cls in comps:
        means = [sum(sd[k][str(n)])/3 for n in B]
        s_.append(f'<polyline class="ln {cls}" points="{" ".join(f"{x(i):.1f},{y(m):.1f}" for i, m in enumerate(means))}"/>')
        for i, n in enumerate(B):
            for j, v in enumerate(sd[k][str(n)]):
                s_.append(f'<circle class="pt {cls} sd1" cx="{x(i)+(j-1)*3.2:.1f}" cy="{y(v):.1f}" r="2.3"><title>{label} · seed {j} · N={BL[i]} · {v:+.{d}f}</title></circle>')
            s_.append(f'<circle class="pt {cls}" cx="{x(i):.1f}" cy="{y(means[i]):.1f}" r="3.2"><title>{label} · seed 평균 · N={BL[i]} · {means[i]:+.{d}f}</title></circle>')
    return ''.join(s_) + '</svg>'


def seed_table(t, comps=None):
    rows = []
    for k, ckey, label, _ in (comps or COMPS):
        sd = D['seed_delta'][t][k]; ci = CI['comparisons'][ckey][t]
        rows.append(f'<tr class="grp"><th scope="rowgroup" colspan="{len(B)+1}">{label}</th></tr>')
        for j in range(3):
            rows.append(f'<tr><th scope="row">학습 seed {j}</th>' + ''.join(
                f'<td class="num {"pos" if sd[str(n)][j] > 0 else "neg"}">{sfmt(t, sd[str(n)][j])}</td>' for n in B) + '</tr>')
        rows.append('<tr><th scope="row">seed 평균 · A1 쪽 seed 수</th>' + ''.join(
            f'<td class="num"><strong>{sfmt(t, sum(sd[str(n)])/3)}</strong><span class="sd">{sum(v > 0 for v in sd[str(n)])}/3</span></td>' for n in B) + '</tr>')
        rows.append('<tr class="ci"><th scope="row">테스트 bootstrap 95% 구간 (seed 평균 기준)</th>' + ''.join(
            f'<td class="num">[{sfmt(t, r["lo"])}, {sfmt(t, r["hi"])}]{" ●" if (r["lo"] > 0 or r["hi"] < 0) else ""}</td>' for r in ci) + '</tr>')
    nb = CI['blocks'].get(t, CI['blocks'].get(t + '_zone1'))
    return (f'<h3>{NAME[t]} <span class="muted">· {KIND[t][1]} · 테스트 블록 {nb:,}개</span></h3>'
            f'<div class="table-wrap"><table><thead><tr><th>+면 A1이 나음</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def consistency_table(comps=None):
    rows = []
    for k, ckey, label, _ in (comps or COMPS):
        allp = [sum(all(v > 0 for v in D['seed_delta'][t][k][str(n)]) for t in TASKS) for n in B]
        alln = [sum(all(v < 0 for v in D['seed_delta'][t][k][str(n)]) for t in TASKS) for n in B]
        pos, neg = sig_counts(ckey)
        other = 'A2' if k in ('A1-A2', 'A1b-A2') else 'A0'
        rows.append(f'<tr class="grp"><th scope="rowgroup" colspan="{len(B)+1}">{label}</th></tr>')
        rows.append(f'<tr><th scope="row">seed 3개 모두 A1 쪽 · 모두 {other} 쪽</th>' + ''.join(f'<td class="num"><strong>{a}</strong> · {b}</td>' for a, b in zip(allp, alln)) + '</tr>')
        rows.append(f'<tr class="ci"><th scope="row">테스트 bootstrap 유의: A1 · {other}</th>' + ''.join(f'<td class="num">{a} · {b}</td>' for a, b in zip(pos, neg)) + '</tr>')
    return (f'<div class="table-wrap"><table><thead><tr><th>task 수 (6개 중)</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


ALLP = {k: [sum(all(v > 0 for v in D['seed_delta'][t][k][str(n)]) for t in TASKS) for n in B] for k, *_ in COMPS}
ALLN = {k: [sum(all(v < 0 for v in D['seed_delta'][t][k][str(n)]) for t in TASKS) for n in B] for k, *_ in COMPS}
pos_m, neg_m = sig_counts('A1 1e-3 vs A2 1e-3')
pos_s1, neg_s1 = sig_counts('A1 1e-4 vs A1 1e-3'); pos_s2, neg_s2 = sig_counts('A1 1e-4 vs A2 1e-3')
A1s, A2s = sig_cells('A1 1e-3 vs A2 1e-3', +1), sig_cells('A1 1e-3 vs A2 1e-3', -1)
a0_best = [NAME[t] for t in TASKS if SGN[t]*D['refs'][t]['A0'] > max(SGN[t]*D['table'][t][c][str(n)][0] for c, *_ in CONDS for n in B)]
agree3 = sum(a == 3 for t in TASKS for a in D['delta_seed_agree'][t])
TU = D['tuning_no1e4' if NO1E4 else 'tuning']; RK = D['rank_no1e4' if NO1E4 else 'rank']; U = D['units']; w = D['wins']
rho_rest = max(RK[t]['rho'] for t in TASKS if t != 'hydraulic_system')
SY = NVC['samyang']; SYK = model_keys(SY); SYB = min((SY[k][0], k) for k in SYK)
lst = lambda d: ', '.join(f'{NAME[t]} ({"·".join(v)})' for t, v in d.items() if v)
_C = np.array(LS['bins']['center'])
def _near(arr, target, src=None):
    i = min((i for i, v in enumerate(arr) if v is not None), key=lambda i: abs(np.log(_C[i] / target))); return _C[i], arr[i]
_g1, _g1s = LS['gap']['A1 1e-3'], LS['gap_s0']['A1 1e-3']
_last = max(i for i, v in enumerate(_g1s) if v is not None)
GC1 = [_near(_g1, 1000)[0], _near(_g1, 30000)[0], _C[_last]]; GV1 = [_near(_g1, 1000)[1], _near(_g1, 30000)[1], _g1s[_last]]
assert all(v > 0 for v in _g1 + _g1s if v is not None)
_g4, _g4s = LS['gap']['A1 1e-4'], LS['gap_s0']['A1 1e-4']
X4 = next(_C[i] for i, v in enumerate(_g4) if v is not None and _C[i] > 300 and v < 0 and all(w is None or w < 0 for w in _g4[i:]))
GV4 = [_near(_g4, 50000)[1], _g4s[max(i for i, v in enumerate(_g4s) if v is not None)]]
VS = {c: {int(n): v[0] for n, v in LS['val'][c].items()} for c in LS['val']}
VD = {int(n): (np.mean(LS['val']['A1 1e-3'][n]) - np.mean(LS['val']['A2 1e-3'][n])) if int(n) in B else LS['val']['A1 1e-3'][n][0] - LS['val']['A2 1e-3'][n][0] for n in LS['val']['A1 1e-3']}
RS = reach_s0()
charts = ''.join(f'<figure class="chart">{panel(t)}</figure>' for t in TASKS)
tables = ''.join(results_table(t) for t in TASKS)
CSV_ = lambda t: ', '.join(t)

html = f'''<title>CPT 대 Scratch 중간 결과<!--no1e4--> (LR 1e-4 제외)<!--/no1e4--></title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+KR:wght@400;500;600;700&family=Noto+Serif+KR:wght@600;700&display=swap">
{CSS}
<div class="page">
<nav class="toc" aria-label="목차"><div class="toc-title">목차</div><ol>
  <li><a href="#s0">0. 요약</a></li><li><a href="#s1">1. 실험 구성</a></li><li><a href="#s2">2. 학습: train loss와 val 복원 loss</a></li>
  <li><a href="#s3">3. Downstream 결과</a></li><li><a href="#s4">4. A1 − A2와 A1 − A0</a></li><li><a href="#sx">NEWSEC. CPT 저예산 대 scratch 고예산</a></li><!--1e4--><li><a href="#s5">5. LR 민감도 (A1 1e-4)</a></li><!--/1e4-->
  <li><a href="#s6">6. 기준 모델과 naive</a></li><li><a href="#s7">7. scratch 학습량은 충분했나</a></li><li><a href="#s8">8. decoder 튜닝 기록</a></li>
  <li><a href="#s9">9. 이전 평가와 비교</a></li><li><a href="#s10">10. 한계</a></li><li><a href="#s11">11. 다음 단계</a></li>
  <li><a href="#appA">부록 A. 제외한 task</a></li><li><a href="#appB">부록 B. 파일 위치</a></li></ol></nav>
<main>
<header class="doc">
  <div class="eyebrow">결과 보고 · Table 7 decoder 평가 (11/2 09:51 KST) + Appliances 재평가 (11/2 14:06 KST) + seed 0 76.7k·96k·128k 연장 (128k 11/4)<!--1e4--> (A1 1e-4 포함)<!--/1e4--><!--no1e4--> · CPT LR 1e-4 조건 제외판<!--/no1e4--> · 블록 bootstrap 신뢰구간 · POSTECH LST</div>
  <h1>공개 사전학습 가중치는 제조 시계열 표현 학습에 얼마나 도움이 되는가: 중간 결과</h1>
  <p class="subtitle">MOMENT-Small, 동일 추가 학습 예산에서 CPT(A1)와 scratch(A2)를 6개 downstream task로 비교</p>
</header><!--no1e4-->
<div class="callout"><p>이 판은 CPT를 LR 1e-4로 학습한 민감도 조건(A1 1e-4)을 모든 그림, 표, 집계에서 뺀 보고서입니다. 나머지 조건의 수치와 신뢰구간은 전체판과 같고, 전체판의 6절(LR 민감도)은 없앴습니다. decoder 튜닝 통계(§8)와 이전 평가와의 순위 비교(§9)는 A1 1e-4 모델을 빼고 다시 계산했습니다.</p></div><!--/no1e4-->

<section id="s0"><h2><span class="num">0</span>요약</h2>
<ul>
  <li><strong>분석 대상:</strong> 6개 task입니다. 분류는 TEP, SK Chemical, Hydraulic System, 예측은 Appliances Energy, Tetouan Power, Coal-Fired Boiler입니다. Turning Chatter(decoder 튜닝 결과가 불안정)와 Samyang(어떤 모델도 persistence 예측을 넘지 못함)은 제외했고, 근거는 부록 A에 있습니다.</li>
  <li><strong>H1 (저예산에서 A1 우위), A1 − A2 기준:</strong> 4k에서 학습 seed 3개가 모두 A1 쪽인 task가 {ALLP['A1-A2'][1]}/{NT}개이고, 모두 A2 쪽인 task는 0개입니다. 테스트 bootstrap으로는 4k에서 A1 우위가 {pos_m[1]}개 task, A2 우위가 {neg_m[1]}개입니다.</li>
  <li><strong>H2 (예산이 커지면 차이가 줄어듦), A1 − A2 기준:</strong> seed 3개 모두 A1 쪽인 task가 2k {ALLP['A1-A2'][0]}개에서 32k·64k {ALLP['A1-A2'][5]}개로 줄고, seed 3개 모두 A2 쪽인 task가 8k부터 나타납니다.</li>
  <li><strong>복원 loss 기준으로는 공개 가중치의 가치가 줄지 않습니다.</strong> A2가 A1과 같은 val 복원 loss에 도달하려면 2k에서 약 5.4k step, 32k에서 약 53k step이 필요하고, 64k에서는 64k 안에 도달하지 못합니다(§2). 반면 downstream 차이는 예산이 커질수록 줄어듭니다.</li>
  <li><strong>예산을 엇갈려 비교하면 저예산 CPT의 가치가 step으로 보입니다.</strong> A1 2k와 유의하게 다르지 않은 수준이 되려면 A2는 TEP, Hydraulic System, Appliances Energy에서 8k(4배)가 필요합니다. TEP의 A1 32k·64k와 Tetouan Power의 A1 16k는 A2 64k로도 따라잡지 못했습니다. 나머지 task에서 A1 32k 이상은 A2 2k–8k와 구분되지 않습니다(§NEWSEC).</li>
  <li><strong>추가 학습의 실용적 가치, A1 − A0 기준:</strong> 공개 MOMENT에 제조 코퍼스로 64k step을 더 학습하면 TEP, Hydraulic System, Coal-Fired Boiler에서는 seed 3개 모두 A0보다 낫습니다. SK Chemical, Appliances Energy, Tetouan Power에서는 seed 3개 모두 A0보다 나쁩니다. 이 세 task에서는 어느 조건과 예산도 A0를 넘지 못했고, A2를 64k까지 학습해도 A0와 비슷하고, 학습 seed 0을 MOMENT 학습량(76.7k), 96k, 128k까지 늘려도 마찬가지입니다. 예외로 Tetouan Power의 A2 128k가 점수로 A0를 처음 넘었지만 구간 기준 차이는 없습니다(§3, §7).</li>
  <li><strong>128k 연장 (학습 seed 0):</strong> val 복원 loss는 128k까지 계속 줄고 A1 1e-3이 A2보다 낮습니다(§2). downstream에서 128k의 A1 1e-3 − A2가 유의한 task는 Hydraulic System 하나이고 A2가 낫습니다. 96k와 같은 결론입니다(§3).</li>
  <!--1e4--><li><strong>LR 민감도:</strong> CPT를 LR 1e-4로 하면 A2 대비 우위가 사라집니다(유의 칸 {sum(pos_s2)} · {sum(neg_s2)}). 공개 가중치의 이점은 CPT LR을 잘 골랐을 때만 나타납니다.</li><!--/1e4-->
  <li><strong>decoder 설정이 결론을 크게 바꿉니다.</strong> 이전 평가(MLP head, 고정 설정)와 비교하면 6개 task 중 {sum(RK[t]["best_old"] != RK[t]["best_new"] for t in TASKS)}개에서 1위가 바뀌었습니다.</li>
</ul>
<div class="callout"><p>신뢰구간은 테스트 데이터 표집의 불확실성만 반영합니다. 학습 seed와 head seed는 재표본마다 평균했습니다. SK Chemical(독립 단위 8개)과 Appliances Energy(시간 블록 14개)는 구간이 넓고 불안정합니다.</p></div>
</section>

<section id="s1"><h2><span class="num">1</span>실험 구성</h2>
<div class="table-wrap"><table><thead><tr><th>조건</th><th>시작 가중치</th><th>학습</th></tr></thead><tbody>
<tr><th scope="row">A1 1e-3 (CPT)</th><td>공개 MOMENT-1-small (HF rev 411e288)</td><td>제조 코퍼스, peak LR 1e-3 (파일럿에서 val 복원 loss로 선택)</td></tr>
<tr><th scope="row">A2 1e-3 (scratch)</th><td>같은 config, 무작위 초기화</td><td>제조 코퍼스, peak LR 1e-3 (파일럿 선택)</td></tr>
<!--1e4--><tr><th scope="row">A1 1e-4 (민감도)</th><td>공개 MOMENT-1-small</td><td>A1과 같고 peak LR만 1e-4</td></tr><!--/1e4-->
<tr><th scope="row">A0 / v3_small / R</th><td colspan="2">공개 가중치 그대로 / 이전 v3 CPT (cosine, LR 1e-5, 11,780 step) / A2의 step 0 무작위 가중치</td></tr>
</tbody></table></div>
<ul>
  <li><strong>학습:</strong> WSD 스케줄(warmup 500 step, peak 유지, 0.9N에서 분기해 0.1N 동안 peak의 10%까지 cosine decay), 예산 N ∈ {{2k, 4k, 8k, 16k, 32k, 64k}}(학습 seed 0만 76.7k·96k·128k 추가), 배치 2048, AdamW(weight decay 0.01, clip 1.0), 학습 seed 3개입니다. 같은 seed의 A1과 A2는 윈도우 순서와 마스크가 완전히 같습니다.</li>
  <li><strong>평가 (Table 7):</strong> frozen encoder 위에 dropout 0.1과 선형 decoder를 붙였습니다.
    <ul>
      <li>공통: AdamW(weight decay 0.01, clip 0.5), LR 후보 {{1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1}}, early stopping patience 3</li>
      <li>예측: one-cycle(30% 지점 peak), 20 epoch, 배치 {{128, 256}}, validation MSE</li>
      <li>분류: LR 일정, 10 epoch, 배치 {{64, 128}}, validation macro-F1</li>
      <li>encoder와 subtask마다 head seed 42로 (LR, 배치)를 고르고 가장 좋았던 epoch의 head를 씁니다. 그 설정으로 head seed 42·43·44를 학습해 보고하고, test는 고른 설정에서만 계산했습니다.</li>
      <li>Appliances Energy는 Table 7 범위에서 고른 LR이 아래쪽 끝에 몰려서, 아래로 1e-6과 5e-6을 더한 범위로 다시 평가한 결과를 씁니다.</li>
    </ul>
  </li>
  <li><strong>집계:</strong> head seed 3개 평균을 학습 seed 3개로 다시 평균했습니다(A0와 v3_small은 head seed 3개 평균). ±는 학습 seed 간 표준편차입니다. Tetouan Power는 구역 3개 평균입니다. 주 지표는 분류 macro-F1, 예측 MSE(train 기준 표준화 단위)입니다.</li>
</ul>
</section>

<section id="s2"><h2><span class="num">2</span>학습: train loss와 제조 val 복원 loss</h2>
<p>두 가지 loss를 기록했습니다. 둘 다 30% 마스킹한 patch의 복원 오차(masked MSE)이고 낮을수록 좋습니다.</p>
<ul>
  <li><strong>train loss:</strong> 매 step 학습 배치(2,048 윈도우)에서 계산한 값입니다. dropout이 켜져 있고 배치마다 윈도우가 달라서 val 복원 loss와 수준이 다르므로, 두 값을 직접 비교하지 않습니다. 같은 학습 seed의 A1과 A2는 step마다 같은 윈도우와 마스크를 보므로, 같은 step의 차이는 짝지은 비교입니다.</li>
  <li><strong>val 복원 loss:</strong> val 윈도우 750,923개 전체를 고정 마스크로, dropout 없이 계산했습니다. 예산 N 모델마다 한 번, stable 상태를 저장한 step마다 한 번 계산했습니다.</li>
</ul>
<div class="legend" aria-hidden="true"><span><span class="sw" style="background:var(--s1)"></span>A1 CPT, LR 1e-3</span>
<span><span class="sw" style="background:var(--s2)"></span>A2 scratch, LR 1e-3</span><!--1e4--><span><span class="sw" style="background:var(--s3)"></span>A1 CPT, LR 1e-4</span><!--/1e4-->
<span>실선: 학습 seed 3개 평균 · 점선·속 빈 점: 학습 seed 0만</span></div>
<div class="charts">{loss_charts()}</div>
<p class="small">(a)(c)는 stable 구간(warmup 후 peak LR 유지)의 train loss를 로그 간격 구간으로 평균한 값입니다. 가로축은 step(로그 눈금)이고, 57.6k까지는 학습 seed 3개 평균, 그 뒤 115.2k(128k 모델의 분기점)까지는 seed 0만입니다. 첫 step 근처는 값이 커서 (a)는 300 step, (c)는 1k step부터 그렸습니다. (b)(d)는 예산 N 모델(decay를 마친 모델)의 val 복원 loss입니다. 64k까지는 seed 3개 평균이고 76.7k·96k·128k는 seed 0입니다. 점 위에 마우스를 올리면 값이 보입니다.</p>
<h3>train loss</h3>
<ul>
  <li><strong>출발점:</strong> 첫 step의 train loss는 A1(공개 가중치) {np.mean(LS['step1']['A1 1e-3']):.2f}, A2(무작위 초기화) {np.mean(LS['step1']['A2 1e-3']):.2f}입니다(seed 3개 평균).</li>
  <li><strong>A1 1e-3과 A2의 차이는 계속 줄지만 학습 내내 A1이 낮습니다.</strong> 같은 seed끼리 짝지은 A2 − A1 차이는 약 {kfmt(int(round(GC1[0], -2)))} step에서 {GV1[0]:.3f}, 약 {kfmt(int(round(GC1[1], -2)))} step에서 {GV1[1]:.4f}이고, seed 0의 마지막 구간(약 {kfmt(int(round(GC1[2], -3)))} step)에서 {GV1[2]:.4f}입니다. 로그 구간 평균으로 보면 모든 구간에서 0보다 큽니다.</li>
  <!--1e4--><li><strong>A1 1e-4는 약 {kfmt(int(round(X4, -2)))} step부터 A2보다 train loss가 높습니다.</strong> 이후 차이는 커져서 57.6k 근처에서 {GV4[0]:+.4f}, seed 0의 마지막 구간에서 {GV4[1]:+.4f}입니다.</li><!--/1e4-->
</ul>
<p>예산 N 모델의 마지막 {LS['tail']} step(decay 끝, LR = peak의 0.1배) 평균 train loss입니다.</p>
{loss_table('train_end', 4)}
<h3>val 복원 loss</h3>
{loss_table('val', 5)}
<ul>
  <li>A1 1e-3은 모든 예산에서 A2보다 낮고, 차이는 예산이 커질수록 줄어듭니다(2k {VD[2000]:+.4f} → 64k {VD[64000]:+.4f}, seed 0 128k {VD[128000]:+.4f}).<!--1e4--> A1 1e-4는 4k부터 A2보다 높습니다.<!--/1e4--></li>
  <li><strong>128k에서도 val 복원 loss는 수렴하지 않았습니다.</strong> seed 0에서 96k → 128k 사이에 A1 1e-3 {VS['A1 1e-3'][96000]:.5f} → {VS['A1 1e-3'][128000]:.5f}, A2 {VS['A2 1e-3'][96000]:.5f} → {VS['A2 1e-3'][128000]:.5f}<!--1e4-->, A1 1e-4 {VS['A1 1e-4'][96000]:.5f} → {VS['A1 1e-4'][128000]:.5f}<!--/1e4-->로 줄었습니다. 128k는 코퍼스를 약 {128000/5890:.1f} epoch 반복한 지점입니다(epoch당 5,890 step).</li>
</ul>
<p>같은 성능까지 필요한 step으로 바꿔 보면 결과가 반대로 보입니다. 아래 표는 seed 3개 평균 곡선을 로그 step으로 보간한 값입니다.</p>
{saving_table()}
<p>같은 예산에서의 loss 차이(세로 차이)는 줄지만, 같은 loss까지 필요한 step 차이(가로 차이)는 커집니다. seed 0으로 연장한 결과도 같습니다. A2가 A1 1e-3 64k({VS['A1 1e-3'][64000]:.5f})보다 낮아지는 것은 {('A2 ' + kfmt(RS[64000])) if RS[64000] else '128k 안에서 없음'}이고, A1 1e-3 96k({VS['A1 1e-3'][96000]:.5f})에는 {('A2 ' + kfmt(RS[96000]) + '에서 도달합니다') if RS[96000] else 'A2 128k(' + format(VS['A2 1e-3'][128000], '.5f') + ')로도 도달하지 못합니다'}. 복원 loss 기준으로는 공개 가중치의 가치가 예산이 커져도 줄지 않습니다. 다만 이 순서가 downstream에서 그대로 나타나지는 않았습니다(§3).</p>
<details><summary class="small">stable 상태의 val 복원 loss 보기 (decay 전, peak LR 유지 중)</summary>
{val_stable_table()}
<p class="small">예산 N 모델은 0.9N의 stable 상태에서 분기해 decay한 모델입니다. 57.6k까지는 학습 seed 3개 평균, 69,030·86,400·115,200은 seed 0입니다. decay를 마친 모델은 분기한 stable 상태보다 val 복원 loss가 낮습니다(seed 0의 128k: A1 1e-3 {LS['val_stable']['A1 1e-3']['115200'][0]:.5f} → {VS['A1 1e-3'][128000]:.5f}, A2 {LS['val_stable']['A2 1e-3']['115200'][0]:.5f} → {VS['A2 1e-3'][128000]:.5f}).</p></details>
</section>

<section id="s3"><h2><span class="num">3</span>Downstream 결과</h2>
<div class="legend" aria-hidden="true"><span><span class="sw" style="background:var(--s1)"></span>A1 CPT, LR 1e-3</span>
<span><span class="sw" style="background:var(--s2)"></span>A2 scratch, LR 1e-3</span><!--1e4--><span><span class="sw" style="background:var(--s3)"></span>A1 CPT, LR 1e-4</span><!--/1e4-->
<span><span class="sw dash"></span>A0 공개 MOMENT-small</span><span>속 빈 점·점선: 76.7k·96k·128k, 학습 seed 0만</span></div>
<div class="charts">{charts}</div>
<p class="small">가로축은 추가 학습 예산(step, 로그 눈금)입니다. 64k까지는 학습 seed 3개 평균이고, 76.7k, 96k, 128k는 학습 seed 0 하나의 값입니다. 76.7k는 A0의 학습량 추정치로, 세로 점선 위치입니다(76.7k와 96k는 눈금 글자 생략). 점 위에 마우스를 올리면 값과 seed 표준편차가 보입니다. 패널마다 세로축 범위가 다릅니다.</p>
{tables}
<h3>76.7k·96k·128k 연장 (학습 seed 0) <span class="muted">· 76.7k·96k 2026-11-02, 128k 2026-11-04</span></h3>
<p><!--1e4-->세 조건(A1 1e-3, A2 1e-3, A1 1e-4)<!--/1e4--><!--no1e4-->두 조건(A1 1e-3, A2 1e-3)<!--/no1e4-->의 seed 0을 저장해 둔 57.6k stable 상태에서 86.4k까지 이어 학습하고, MOMENT 학습량에 맞춘 N=76.7k와 그보다 25% 더 긴 N=96k 모델을 만들었습니다. 이어서 86.4k 상태에서 115.2k까지 학습해 N=128k 모델을 만들었습니다(코퍼스 약 21.7 epoch). 평가는 Table 7 설정(Appliances는 넓힌 LR 범위)과 같은 코드, 같은 결과 폴더입니다. 학습 seed가 하나뿐이라 위 표의 76.7k·96k·128k 열에는 ±가 없고, 64k까지의 seed 평균과 바로 비교하면 seed 변동만큼 차이가 날 수 있습니다. 아래 표는 64k도 seed 0 값으로 맞춰 짝지은 차이입니다.</p>
{ext_ci_table()}
<p class="small">head seed 3개 평균, Tetouan Power는 구역 3개 평균. 부호는 분류(F1)·예측(MSE) 모두 +면 앞쪽 모델이 낫도록 맞췄습니다. ●는 테스트 블록 bootstrap 95% 구간이 0을 포함하지 않는 칸이고, 파랑은 앞쪽, 주황은 뒤쪽이 유의하게 나은 칸입니다. 학습 seed 변동은 구간에 들어 있지 않습니다.</p>
<ul>
  <li><strong>MOMENT와 같은 학습량(76.7k)에서도 A2는 A0 수준이고, 128k까지 늘려도 같습니다.</strong> 구간 기준으로 A2가 나은 task는 네 예산 모두 TEP와 Hydraulic System입니다. A0가 나은 task는 64k·96k의 Tetouan Power뿐이고, 76.7k와 128k에서는 없습니다(A2가 나은 task · A0가 나은 task: 76.7k {ext_counts('A2_lr1e-3_s0_N{n}|A0', 76700)[0]} · {ext_counts('A2_lr1e-3_s0_N{n}|A0', 76700)[1]}, 96k {ext_counts('A2_lr1e-3_s0_N{n}|A0', 96000)[0]} · {ext_counts('A2_lr1e-3_s0_N{n}|A0', 96000)[1]}, 128k {ext_counts('A2_lr1e-3_s0_N{n}|A0', 128000)[0]} · {ext_counts('A2_lr1e-3_s0_N{n}|A0', 128000)[1]}). Tetouan Power의 A2 128k는 점수로 A0보다 낫지만(0.0309 대 0.0312) 구간이 0을 포함합니다. SK Chemical에서 A2 76.7k가 점수로 A0보다 높지만(0.475 대 0.470) 역시 구간이 넓어 차이가 없습니다.</li>
  <li><strong>A1 1e-3 − A0:</strong> TEP는 96k·128k에서 A1이 유의하게 낫고, Hydraulic System은 네 예산 모두 A1이 낫습니다. Appliances Energy는 128k에서 처음으로 A0가 유의하게 낫습니다(−0.011). SK Chemical과 Appliances Energy에서는 128k에서도 <!--1e4-->세<!--/1e4--><!--no1e4-->두<!--/no1e4--> 조건 모두 A0보다 점수가 낮습니다.</li>
  <li><strong>A1 1e-3 − A2는 128k에서도 Hydraulic System만 유의하고, A2가 낫습니다.</strong> TEP는 64k·76.7k에서 A2가 유의하게 나았지만 96k·128k에서는 차이가 없습니다. 이 수준(0.001)은 학습 seed 사이 변동과 비슷합니다. SK Chemical은 128k에서 처음 A1 쪽(+0.009)이 됐지만, 같은 run에서도 예산마다 ±0.03 정도 흔들리고 구간이 넓습니다.</li>
  <!--1e4--><li><strong>A1 1e-4도 학습량을 늘려 A2를 따라잡지 못했습니다.</strong> A1 1e-4 − A2는 20칸 중 A1 1e-4가 유의하게 나은 칸이 {sum(ext_counts('A1_lr1e-4_s0_N{n}|A2_lr1e-3_s0_N{n}', n)[0] for n, _ in EXT_N)}개, A2가 나은 칸이 {sum(ext_counts('A1_lr1e-4_s0_N{n}|A2_lr1e-3_s0_N{n}', n)[1] for n, _ in EXT_N)}개입니다(TEP는 네 예산 모두, Appliances Energy는 64k–96k, Hydraulic System은 76.7k·96k). Appliances Energy에서 A0와의 차이는 64k −0.023, 96k −0.016, 128k −0.013으로 줄었지만 여전히 유의하게 나쁩니다. Coal-Fired Boiler에서는 64k·76.7k·128k에서 A0보다 유의하게 낫습니다.</li><!--/1e4-->
  <li>val 복원 loss는 128k까지 계속 줄고, seed 0의 A1 1e-3 − A2 차이는 64k {LS['val']['A1 1e-3']['64000'][0] - LS['val']['A2 1e-3']['64000'][0]:+.5f}에서 128k {VD[128000]:+.5f}로 줄었습니다(§2).</li>
</ul>
</section>

<section id="s4"><h2><span class="num">4</span>A1 − A2와 A1 − A0: 학습 seed별 짝 차이</h2>
<p>두 비교를 함께 봅니다. <strong>A1 − A2</strong>(같은 예산의 CPT 대 scratch)로 H1·H2를 판단하고, <strong>A1 − A0</strong>(공개 MOMENT에 제조 코퍼스로 추가 학습한 효과)로 추가 학습의 실용적 가치를 판단합니다. 분류는 F1 차이, 예측은 MSE 차이의 부호를 바꿔서 둘 다 +면 A1이 낫도록 맞췄습니다.</p>
<p>학습 seed가 3개뿐이라 하나의 종합 유의성으로 압축하지 않았습니다. seed마다 같은 seed의 A1과 A2를 짝지은 차이(head seed 3개 평균)를 그대로 보이고, 테스트 데이터 표집에 대한 블록 bootstrap 구간은 별도 줄에 둡니다. A0는 학습 seed가 없어서, A1 − A0는 seed별 A1에서 같은 A0 값(head seed 3개 평균)을 뺀 값입니다.</p>
<div class="legend" aria-hidden="true"><span><span class="sw" style="background:var(--s1)"></span>A1 − A2 (H1·H2)</span>
<span><span class="sw" style="background:var(--s4)"></span>A1 − A0 (추가 학습의 가치)</span><span>큰 점: seed 평균 · 작은 점: 학습 seed 0·1·2</span></div>
<div class="charts">{''.join(f'<figure class="chart">{seed_chart(t)}</figure>' for t in TASKS)}</div>
<h3>요약: seed 일치와 테스트 bootstrap</h3>
{consistency_table()}
<ul>
  <li><strong>H1 (저예산에서 A1 우위):</strong> 2k와 4k에서 학습 seed 3개가 모두 A1 쪽인 task가 각각 {ALLP['A1-A2'][0]}개, {ALLP['A1-A2'][1]}개이고, 모두 A2 쪽인 task는 없습니다. 4k에서 seed 3개 모두 A1 쪽인 task는 {CSV_([NAME[t] for t in TASKS if all(v > 0 for v in D['seed_delta'][t]['A1-A2']['4000'])])}입니다.</li>
  <li><strong>H2 (예산이 커지면 차이가 줄어듦):</strong> seed 3개 모두 A1 쪽인 task가 8k·16k에서 {ALLP['A1-A2'][2]}개, 32k·64k에서 {ALLP['A1-A2'][4]}개로 줄고, 대신 seed 3개 모두 A2 쪽인 task가 8k부터 나타납니다(8k {ALLN['A1-A2'][2]}개, 64k {ALLN['A1-A2'][5]}개).</li>
  <li><strong>추가 학습의 실용적 가치 (A1 − A0):</strong> 64k에서 seed 3개 모두 A1이 A0보다 나은 task는 {CSV_([NAME[t] for t in TASKS if all(v > 0 for v in D['seed_delta'][t]['A1-A0']['64000'])])}이고, seed 3개 모두 A0가 나은 task는 {CSV_([NAME[t] for t in TASKS if all(v < 0 for v in D['seed_delta'][t]['A1-A0']['64000'])])}입니다. Hydraulic System은 2k부터 모든 예산에서 seed 3개 모두 A1이 낫고, TEP는 64k에서야 그렇게 됩니다. SK Chemical, Appliances Energy, Tetouan Power는 seed 평균으로 어느 예산에서도 추가 학습이 A0보다 낫지 않았습니다. seed별로 보면 Tetouan Power의 16k와 32k에서 seed 1개만 A1 쪽이고, 나머지 칸은 seed 3개 모두 A0 쪽입니다.</li>
  <li>테스트 bootstrap 구간은 seed 평균에 대한 것이고, 학습 seed 간 변동은 포함하지 않습니다. 두 기준이 같은 방향을 가리키는지 함께 보십시오. TEP처럼 테스트 블록이 많은 task는 seed가 갈리는데도 구간이 0을 포함하지 않을 수 있습니다.</li>
</ul>
<h3>task별 표</h3>
<p class="small">칸 색은 그 값의 부호입니다(파랑 A1 우위, 주황 상대 우위). ●는 테스트 bootstrap 95% 구간이 0을 포함하지 않는 칸입니다.</p>
{''.join(seed_table(t) for t in TASKS)}
<details><summary class="small">참고: 이전 평가(MLP, 고정)에서 A1이 A2를 이긴 task 수</summary><p class="small">{', '.join(f"{b} {w_}/{NT}" for b, w_ in zip(BL, D['wins_old']))}</p></details>
</section>

<section id="sx"><h2><span class="num">NEWSEC</span>CPT 저예산 대 scratch 고예산</h2>
<p>§4는 같은 예산끼리 비교했습니다. 여기서는 A1 예산 N₁과 A2 예산 N₂의 모든 쌍을 비교해서, A1(N₁)과 맞먹으려면 scratch가 몇 step을 학습해야 하는지 봅니다. 공개 가중치를 이미 가진 사람에게 그 가치가 scratch 몇 step에 해당하는지에 대한 답입니다. 값은 학습 seed 3개 평균이고, 구간은 §4와 같은 블록 bootstrap(같은 재표본)입니다. 같은 예산 칸(테두리)은 §4의 값과 같습니다.</p>
<h3>task 종류별 요약</h3>
<p>분류 3개와 예측 3개를 각각 하나로 모았습니다. 지표 단위가 task마다 달라서 원래 값을 평균하면 분류는 SK Chemical이, 예측은 Appliances Energy와 Coal-Fired Boiler가 평균의 대부분을 차지합니다. 그래서 task마다 차이를 그 task의 학습 seed 표준편차(한 모델 점수의 seed 간 표준편차를 세 조건과 6개 예산에 걸쳐 모은 값, 그림 아래)로 나눈 뒤 평균했습니다. 칸의 숫자는 "seed 표준편차의 몇 배만큼 A1이 나은가"이고, 굵은 숫자는 95% 구간이 0을 포함하지 않는 칸입니다. 칸에 마우스를 올리면 구간과, 3개 task 중 각자의 구간으로 A1 또는 A2가 유의하게 나은 task 수가 보입니다.</p>
<div class="legend" aria-hidden="true"><span><span class="sw" style="background:var(--s1)"></span>A1이 나음</span><span><span class="sw" style="background:var(--s2)"></span>A2가 나음</span>
<span>진할수록 차이가 큼</span><span>굵은 숫자 · ●: 구간이 0을 포함하지 않음</span><span>테두리: 같은 예산</span></div>
<div class="charts"><figure class="chart">{pooled_heatmap('classification')}</figure><figure class="chart">{pooled_heatmap('forecasting')}</figure></div>
<p class="small">나눈 seed 표준편차: {' · '.join(f'{NAME[t]} {fmt(t, CB["seed_sd"][t])}' for t in TASKS)}.</p>
<ul>
  <li><strong>분류:</strong> A1 2k–8k는 A2 2k보다 2 seed 표준편차 이상 낫고, A2 8k와는 비슷하며, A2 16k 이상보다는 유의하게 못합니다. A1 32k·64k는 A2 32k·64k와 구분되지 않습니다. 같은 예산(대각선)에서 유의한 A1 우위는 2k뿐입니다. 분류에서 공개 가중치의 이점은 scratch 4k–8k step 정도에 해당합니다.</li>
  <li><strong>예측:</strong> A1은 모든 예산에서 A2 2k–4k보다 낫거나 비슷하고, A2 8k부터는 어느 A1 예산과도 유의한 차이가 없습니다. 예측에서도 공개 가중치의 이점은 scratch 4k–8k step 정도이고, 그 뒤로는 A1 예산을 늘려도 A2 8k 이상과 구분되지 않습니다.</li>
  <li>오른쪽 세 열(A2 76.7k·96k·128k)은 학습 seed 0 하나의 값입니다. 분류에서 A2 76.7k가 모든 A1보다 유의하게 나은 것은 이 seed의 SK Chemical(0.475)과 Hydraulic System(0.987) 값이 높았기 때문입니다. A2 128k는 분류에서 A1 2k–8k보다 유의하게 낫고 A1 16k 이상과는 구분되지 않습니다. 예측에서는 모든 A1 예산보다 유의하게 낫지만(seed 표준편차의 1.2–2.2배), 3개 task 각각으로 유의한 것은 1개뿐입니다.</li>
</ul>
<h3>task별</h3>
<div class="legend" aria-hidden="true"><span><span class="sw" style="background:var(--s1)"></span>A1이 나음</span><span><span class="sw" style="background:var(--s2)"></span>A2가 나음</span>
<span>진할수록 차이가 큼 (task마다 기준이 다름)</span><span>● 구간이 0을 포함하지 않음</span><span>테두리: 같은 예산</span></div>
<div class="charts">{''.join(f'<figure class="chart">{cross_heatmap(t)}</figure>' for t in TASKS)}</div>
<p class="small">행은 A1 1e-3 예산, 열은 A2 1e-3 예산입니다. 오른쪽 세 열(76.7k, 96k, 128k, 그림에서는 77k·96k·128k로 표기)은 A2의 학습 seed 0 하나의 값이라 다른 열보다 불확실합니다. 칸에 마우스를 올리면 차이, 95% 구간, 학습 seed 조합(A1 3개 × A2 3개) 중 같은 방향인 조합 수가 보입니다.</p>
<h3>A1과 맞먹는 scratch 예산</h3>
<p>A1 1e-3 예산마다, A1 − A2 구간의 아래쪽 끝이 처음으로 0 이하가 되는(A2가 유의하게 나쁘지 않은) A2 예산입니다. 아래 줄은 A2의 seed 평균 점수가 처음으로 A1 이상이 되는 예산(점추정)입니다.</p>
{cross_summary()}
<ul>
  <li><strong>저예산 CPT는 scratch 4배 안팎의 가치가 있습니다.</strong> A1 2k와 유의하게 다르지 않은 수준이 되려면 A2는 TEP, Hydraulic System, Appliances Energy에서 8k가 필요합니다. 점추정으로는 각각 8k, 32k, 64k입니다. Tetouan Power에서는 A2가 4k부터 유의하게 나쁘지 않지만, 점추정으로는 64k 안에서 A1 2k를 넘지 못합니다(seed 0의 96k에서 넘음).</li>
  <li><strong>고예산 A1의 우위는 TEP와 Tetouan Power에서만 남습니다.</strong> TEP의 A1 32k·64k는 A2 64k까지 어느 예산과 비교해도 유의하게 낫고, A2 seed 0의 76.7k에서야 점추정으로 따라잡힙니다. Tetouan Power의 A1 16k는 A2 seed 0의 128k에서야 점추정으로 따라잡힙니다. 반대로 Hydraulic System, Appliances Energy, Coal-Fired Boiler, SK Chemical에서는 A1 32k·64k가 A2 2k–8k와 유의하게 다르지 않습니다. 이 task들에서는 두 조건 모두 8k 전후에서 곡선이 평평해집니다.</li>
  <li><strong>복원 loss 기준(§2)과는 저예산에서만 비슷합니다.</strong> A1 2k에 대해 복원 loss로는 A2 약 5.4k, downstream으로는 대부분 8k입니다. 32k 이상에서는 복원 loss로는 A2가 50k 넘게 필요하지만, downstream에서는 대부분 task에서 A2 저예산과 구분되지 않습니다.</li>
  <li><strong>SK Chemical은 판단 근거가 되지 못합니다.</strong> 구간이 넓어서 모든 A1 예산이 A2 2k와 유의하게 다르지 않습니다. decoder 학습의 무작위성만으로도 macro-F1이 0.016 정도 흔들립니다.</li>
</ul>
<div class="callout"><p>읽을 때 주의할 점입니다. (1) 원 사전학습 비용은 세지 않았습니다. 공개 가중치를 쓰는 입장에서는 이미 지불된 비용이지만, A1은 Pile로 약 76.7k step을 학습한 가중치에서 출발했습니다. 참고로 A2를 76.7k–128k까지 학습하면 A0와 비슷한 수준이었습니다(§3). (2) task마다 36칸이라 우연히 유의한 칸이 생길 수 있으니, 칸 하나보다 위 요약 표를 기준으로 보십시오. (3) "유의하게 나쁘지 않음"은 구간이 넓으면 쉽게 만족되는 관대한 기준이라, 점추정 줄과 함께 봐야 합니다. (4) 예산에 따라 점수가 단조롭게 늘지 않는 task(Hydraulic System, Appliances Energy)가 있어 환산 step을 보간하지는 않았습니다.</p></div>
<!--1e4--><details><summary class="small">A1 1e-4 기준으로 본 경우</summary>
<p class="small">A1 1e-4는 대부분의 task와 예산에서 A2 2k–8k와 유의하게 다르지 않습니다. 예외는 Hydraulic System의 A1 1e-4 32k(A2 64k에서야 따라잡힘)와 Coal-Fired Boiler의 32k·64k(A2 16k)입니다.</p>
{cross_summary('A1 1e-4')}
<div class="charts">{''.join(f'<figure class="chart">{cross_heatmap(t, "A1 1e-4")}</figure>' for t in TASKS)}</div></details><!--/1e4-->
</section>

<!--1e4--><section id="s5"><h2><span class="num">5</span>LR 민감도 (A1 1e-4)</h2>
<p>A1을 peak LR 1e-4로 학습한 결과입니다. 파일럿에서 고른 1e-3보다 10배 작고, v3(1e-5)보다는 10배 큽니다. 주 비교는 두 조건 모두 같은 기준으로 LR을 고른 A1 1e-3 대 A2 1e-3이고, 이 조건은 결론이 CPT LR에 얼마나 민감한지 보는 보조 분석입니다.</p>
{ci_count_table([('A1 1e-4 vs A1 1e-3', 'A1 1e-4 · A1 1e-3'), ('A1 1e-4 vs A2 1e-3', 'A1 1e-4 · A2 1e-3'), ('A1 1e-3 vs A2 1e-3', '참고: A1 1e-3 · A2 1e-3')])}
<ul>
  <li><strong>A1 1e-4 대 A1 1e-3:</strong> 작은 LR이 일관되게 낫지 않습니다(유의 칸 {sum(pos_s1)} · {sum(neg_s1)}). 큰 LR이 공개 가중치의 표현을 지운다는 우려는 이 결과로 뒷받침되지 않습니다.</li>
  <li><strong>A1 1e-4 대 A2 1e-3:</strong> 유의 칸이 {sum(pos_s2)} · {sum(neg_s2)}로, LR 1e-3일 때의 {sum(pos_m)} · {sum(neg_m)}와 달리 A1 우위가 사라집니다. CPT의 이득은 CPT LR 선택에 민감합니다.</li>
  <li>Coal-Fired Boiler에서는 A1 1e-4의 32k 모델(MSE 0.396)이 모든 조건 중 가장 좋습니다.</li>
  <li>학습 seed 0을 76.7k, 96k, 128k까지 늘려도 A1 1e-4가 A2보다 유의하게 나은 칸은 없습니다(§3 연장 표).</li>
  <li>CPT LR은 1e-4와 1e-3 두 점뿐이라 LR과의 관계를 일반화할 수는 없습니다. 다만 파일럿의 val 복원 loss에서는 3e-3이 1e-3보다 나빴습니다.</li>
  <li>두 CPT LR 중 task별로 좋은 쪽을 골라 A2와 비교하지는 않습니다. 그러면 A1만 LR을 두 번 시험한 셈이 됩니다.</li>
</ul>
<details><summary class="small">task별 차이 표 보기</summary>{sens_detail()}</details>
<h3>A1 1e-4 기준 짝 차이: A1(1e-4) − A2, A1(1e-4) − A0</h3>
<p>§4의 그림을 A1 1e-4로 다시 그렸습니다. 같은 학습 seed의 A1 1e-4와 A2 1e-3을 짝지은 차이(head seed 3개 평균)이고, +면 A1 1e-4가 낫습니다. A1(1e-4) − A0는 seed별 A1 1e-4에서 같은 A0 값을 뺀 값입니다.</p>
<div class="legend" aria-hidden="true"><span><span class="sw" style="background:var(--s3)"></span>A1(1e-4) − A2</span>
<span><span class="sw" style="background:var(--s4)"></span>A1(1e-4) − A0</span><span>큰 점: seed 평균 · 작은 점: 학습 seed 0·1·2</span></div>
<div class="charts">{''.join(f'<figure class="chart">{seed_chart(t, COMPS_B)}</figure>' for t in TASKS)}</div>
{consistency_table(COMPS_B)}
<details><summary class="small">task별 표 보기 (A1 1e-4 기준)</summary>{''.join(seed_table(t, COMPS_B) for t in TASKS)}</details>
</section><!--/1e4-->

<section id="s6"><h2><span class="num">6</span>기준 모델과 naive baseline</h2>
<p>분류의 naive는 입력을 보지 않고 train 클래스 비율대로 무작위로 예측하는 분류기의 기대 macro-F1입니다(1,000회 시뮬레이션 평균, 아래 줄은 기대 accuracy). 예측의 naive는 입력 구간의 마지막 값을 예측 구간 전체에 그대로 쓰는 persistence 예측의 MSE입니다(아래 줄은 MAE). R은 A2의 학습 전 무작위 encoder입니다.</p>
{ref_table()}
<ul>
  <li>모든 학습 모델이 naive보다 크게 낫습니다. 예측 task는 블록 bootstrap으로 확인했습니다.</li>
  <li>R(학습 전 무작위 encoder)은 6개 task 모두에서 학습한 모델보다 나쁩니다. SK Chemical에서는 0.149로 무작위 예측(0.142)과 거의 같습니다.</li>
  <li>v3_small(cosine, LR 1e-5)은 Coal-Fired Boiler에서 A0보다 낫고, Hydraulic System과 TEP는 비슷하며, 나머지에서는 A0보다 낮습니다.</li>
</ul>
<h3>공개 MOMENT(A0)와의 비교</h3>
<p>A0와 비교했을 때 신뢰구간이 0을 포함하지 않는 task 수입니다.</p>
{ci_count_table([('A1 1e-3 vs A0', 'A1 1e-3 · A0'), ('A2 1e-3 vs A0', 'A2 1e-3 · A0'), ('A1 1e-4 vs A0', 'A1 1e-4 · A0')][:2 if NO1E4 else 3])}
<p>{CSV_(a0_best)}에서는 학습한 모델이 A0를 넘지 못했습니다. 제조 코퍼스로 추가 학습해도 공개 MOMENT보다 낫다고 하기 어렵습니다. A1 1e-3은 64k에서 TEP와 Hydraulic System에서는 A0보다 유의하게 낫고, Tetouan Power에서는 유의하게 나쁩니다.</p>
</section>

<section id="s7"><h2><span class="num">7</span>scratch 학습량은 충분했나</h2>
<p>A2는 최대 64k step을 학습했습니다. 공개 MOMENT는 공개 로더 기준 약 76.7k step(2 epoch × 배치 2048)으로 추정됩니다. A2가 A0를 넘지 못한 것이 이 학습량 차이 때문인지 확인했습니다.</p>
{steps_table()}
<ul>
  <li><strong>학습량 차이는 17%입니다.</strong> 64k 대 76.7k이고, 배치가 같으니 샘플 수로는 1.31억 대 1.57억입니다. 76.7k는 논문의 "2 epoch"를 공개 로더로 재구성한 추정치라 실제 값과 다를 수 있습니다.</li>
  <li><strong>A2는 32k에서 64k로 늘려도 downstream이 거의 바뀌지 않았습니다.</strong> Appliances Energy는 MSE가 0.010 낮아졌지만, 나머지는 변화가 seed 표준편차 수준이고 SK Chemical과 Tetouan Power는 조금 나빠졌습니다. 학습량을 두 배로 늘려도 이 정도이므로, 나머지 17%로 A0와의 관계가 뒤집힐 가능성은 낮아 보입니다(추정).</li>
  <li><strong>A2 64k는 이미 A0 수준입니다.</strong> 신뢰구간 기준으로 A2가 나은 task 1개(Hydraulic System), A0가 나은 task 2개(TEP, Tetouan Power), 차이 없는 task 3개입니다. 같은 구조를 제조 데이터만으로 64k 학습하면 공개 MOMENT와 비슷해집니다.</li>
  <li><strong>복원 loss는 아직 수렴하지 않았습니다.</strong> 두 조건 모두 64k까지, seed 0은 128k까지 val 복원 loss가 계속 줄고 있습니다(§2). 하지만 §2와 §3에서 보듯 복원 loss의 개선이 downstream 개선으로 잘 이어지지 않습니다.</li>
  <li><strong>데이터 노출은 이미 우리 쪽이 많습니다.</strong> MOMENT는 stride 1 윈도우라 같은 시점을 약 1,000번 반복해서 봤습니다. 우리 코퍼스는 시점 수가 Pile의 약 5배이고, 64k step에서 각 윈도우를 약 11번 봤습니다.</li>
</ul>
<h3>확인 결과: 학습 seed 0을 76.7k, 96k, 128k까지 연장</h3>
<p>점수와 짝지은 차이는 §3의 표와 연장 표에 합쳤습니다. 이 절의 질문에 대한 답만 정리합니다.</p>
<ul>
  <li>MOMENT와 같은 학습량(76.7k), 96k, 128k에서 A2가 A0보다 유의하게 나은 task는 TEP와 Hydraulic System이고, A0가 나은 task는 96k의 Tetouan Power뿐이며, 나머지는 차이가 없습니다. 128k에서는 A0가 유의하게 나은 task가 없습니다. 위 표의 64k(seed 3개 평균)에서 A0가 나았던 TEP는 seed 0만 보면 64k부터 A2가 낫습니다. A2가 학습량이 모자라 A0에 뒤진다는 근거는 없습니다.</li>
  <li>SK Chemical, Appliances Energy, Tetouan Power에서 A0를 못 넘은 것은 학습량 부족보다는 데이터나 과제의 차이로 보는 편이 맞습니다(추정). 학습 seed 하나의 결과라 seed 1·2로 확인이 필요합니다.</li>
</ul>
</section>

<section id="s8"><h2><span class="num">8</span>decoder 튜닝 기록</h2>
<p>6개 task의 튜닝 기록 {TU['n']}개 중 고른 LR이 후보 범위 끝인 경우는 {100*TU['edge']:.0f}%이고, 고른 설정의 best epoch이 최대 epoch과 같은 경우가 {100*TU['hit']:.0f}%입니다.</p>
{tuning_table()}
<ul>
  <li>Hydraulic System({100*TU['per_task']['hydraulic_system']['hit']:.0f}%)과 SK Chemical({100*TU['per_task']['sk_chemical']['hit']:.0f}%)은 분류의 10 epoch 상한에 자주 닿았습니다. 학습을 더 하면 성능이 오를 여지가 있습니다.</li>
  <li>Appliances Energy는 범위를 넓혀 다시 평가한 뒤 범위 끝 선택이 {100*TU['t7_edge']['appliances_energy']:.0f}%에서 {100*TU['per_task']['appliances_energy']['edge']:.0f}%로 줄었습니다. 성능 변화는 대부분 ±0.01 이내였습니다.</li>
</ul>
</section>

<section id="s9"><h2><span class="num">9</span>이전 평가(MLP head, 고정 설정)와 비교</h2>
<p>이전 평가는 2층 MLP head(hidden 1024)를 LR 고정(분류 5e-5, 예측 1e-3), 10 epoch로 학습하고 마지막 epoch의 head로 보고했습니다. 같은 체크포인트를 두 방식으로 평가했을 때 조건·예산 순위가 얼마나 같은지 비교했습니다.</p>
{rank_table()}
<ul>
  <li>Hydraulic System(+{RK["hydraulic_system"]["rho"]:.2f})을 빼면 순위 상관이 {rho_rest:.2f} 이하입니다. 조건 간 차이가 decoder 설정에 따른 변동과 비슷한 크기라는 뜻입니다.</li>
  <li>이전 평가에서 Coal-Fired Boiler의 1위였던 R(무작위 encoder)은 현재 평가에서 하위권입니다. 고정 설정에서 생긴 결과였던 것으로 보입니다.</li>
</ul>
</section>

<section id="s10"><h2><span class="num">10</span>한계</h2>
<ul>
  <li><strong>신뢰구간의 범위:</strong> 블록 bootstrap 구간은 테스트 표집의 불확실성만 반영하고, 학습 seed 간 변동은 포함하지 않습니다. 그래서 "유의"는 "같은 모델 집합으로 다른 테스트 데이터를 뽑아도 같은 결론"이라는 뜻입니다. 학습을 다시 해도 같은 결론이라는 뜻은 아닙니다. 학습 seed 간 표준편차는 §4 표에 따로 적었습니다.</li>
  <li><strong>독립 단위 수:</strong> SK Chemical은 segment {U['sk_chemical']['groups']}개, Appliances Energy는 시간 블록 14개라 구간이 넓고, macro-F1 구간은 비대칭일 수 있습니다. 반대로 TEP는 run 9,000개라 아주 작은 차이도 유의하게 나옵니다.</li>
  <li><strong>seed 수:</strong> 학습 seed가 3개뿐이고, 모두 같은 공개 체크포인트에서 출발합니다. 원 사전학습 자체의 변동성은 반영되지 않습니다.</li>
  <li><strong>task 선택:</strong> 8개 중 2개를 결과를 본 뒤 제외했습니다(부록 A). 그래서 제외 이유(decoder 튜닝 불안정, naive를 넘는 모델 없음)와 제외한 결과를 함께 보고합니다.</li>
  <li><strong>decoder 설정 민감도:</strong> 결론이 decoder 설정에 민감합니다(§9).</li>
  <li><strong>적용 범위:</strong> 모델은 MOMENT-Small 하나, 코퍼스는 우리 제조 코퍼스 하나, 평가는 frozen encoder + 선형 decoder 방식입니다. Tetouan Power와 Appliances Energy는 제조가 아닌 에너지 관련 평가입니다.</li>
</ul>
</section>

<section id="s11"><h2><span class="num">11</span>다음 단계</h2>
<ol>
  <li><strong>학습량을 맞춘 비교 (§7):</strong> seed 0으로 <!--1e4-->세 조건(A1 1e-4 포함)<!--/1e4--><!--no1e4-->두 조건<!--/no1e4--> 모두 76.7k, 96k, 128k를 확인했습니다(완료). 결론을 확정하려면 seed 1·2도 같은 지점까지 연장해야 합니다. 128k까지면 run마다 학습 약 5시간(57.6k → 115.2k stable 약 3.4시간과 decay 3개), 평가는 모델마다 약 1시간입니다(H200 1장 기준, 추정).</li>
  <li><strong>분류 10 epoch 상한 검토:</strong> Hydraulic System과 SK Chemical에서 상한에 자주 닿았습니다. Table 7 설정을 유지할지 판단이 필요합니다.</li>
  <li><strong>E2 분석:</strong> 복원 loss와 downstream 성능의 관계(§2와 §3의 불일치)를 정리합니다.</li>
  <li><strong>MOMENT-Large 확장 여부:</strong> 같은 설계로는 서버 3대 기준 약 7일이 걸립니다(추정). step 시간을 실측한 뒤 범위를 정합니다.</li>
</ol>
</section>

<section id="appA"><h2><span class="num">A</span>부록: 제외한 task</h2>
<h3>Turning Chatter: decoder 튜닝 결과가 불안정</h3>
<ul>
  <li>Table 7 범위에서는 고른 LR이 가장 큰 값(1e-1)에 걸린 비율이 {100*TU['t7_edge']['turning_chatter']:.0f}%였습니다. 위로 5e-1과 1을 더해 다시 평가하자 {100*TU['per_task']['turning_chatter']['edge']:.0f}%가 여전히 끝값을 골랐습니다. {TU['n_models']['turning_chatter']}개 모델 중 {TU['per_task']['turning_chatter']['lrs']['1']}개가 LR 1, {TU['per_task']['turning_chatter']['lrs']['0.5']}개가 LR 0.5를 골랐습니다.</li>
  <li>같은 체크포인트인데 두 평가 사이에 test macro-F1이 최대 약 0.10까지 달라졌습니다. 조건 간 차이(대부분 0.05 이하)보다 큽니다.</li>
  <li>validation과 test의 독립 단위(절삭 시험 파일)가 적어서 validation 점수가 노이즈에 크게 흔들리는 것으로 보입니다. test 독립 단위는 {U['turning_chatter']['groups']}개입니다.</li>
</ul>
{turning_table()}
<h3>Samyang: 어떤 모델도 persistence 예측을 넘지 못함</h3>
<ul>
  <li>마지막 값을 그대로 쓰는 persistence 예측의 MSE는 {SY['naive']:.3f}입니다. 학습 모델 중 가장 좋은 {SYB[1]}가 {SYB[0]:.3f}, A0가 {D['refs']['samyang']['A0']:.3f}입니다.</li>
  <li>모델 {len(SYK)}개 모두 persistence와의 차이가 신뢰구간 안에 있습니다. 유의하게 나은 모델도, 나쁜 모델도 0개입니다.</li>
  <li>test 윈도우가 276개(시간 블록 46개)뿐입니다. A1−A2 차이도 persistence보다 나을 것이 없는 모델들 사이의 차이라 encoder 비교에 쓰기 어렵습니다.</li>
</ul>
<div class="legend"><span><i class="sw" style="background:var(--s1)"></i>A1 CPT, LR 1e-3</span><span><i class="sw" style="background:var(--s2)"></i>A2 scratch, LR 1e-3</span><!--1e4--><span><i class="sw" style="background:var(--s3)"></i>A1 CPT, LR 1e-4 (민감도)</span><!--/1e4--><span><i class="sw dash"></i>A0 (공개 MOMENT-small)</span><span><i class="sw dot"></i>persistence (마지막 값 유지)</span></div>
<div class="charts"><figure class="chart">{samyang_panel()}</figure><figure class="chart">{samyang_naive_chart()}</figure></div>
<p class="small">왼쪽: 예산별 test MSE. 오른쪽: 모델 MSE에서 persistence MSE를 뺀 값과 block bootstrap 95% 구간(띠). 0 선이 persistence이고, 모든 띠가 0을 넓게 포함합니다.</p>
{samyang_table()}
<p>참고로 학습 seed별 A1 − A2, A1 − A0 차이는 아래와 같습니다. 모든 모델이 persistence와 구분되지 않으므로 encoder 비교 근거로 쓰지 않습니다.</p>
<div class="charts"><figure class="chart">{seed_chart('samyang')}</figure></div>
</section>

<section id="appB"><h2><span class="num">B</span>부록: 파일 위치</h2>
<div class="table-wrap"><table><tbody>
<tr><th scope="row">Table 7 평가 결과</th><td><span class="mono">cpt_vs_scratch/eval_tuned/results/fb14112cabd84c55/</span></td></tr>
<tr><th scope="row">넓힌 LR 범위 재평가 (Appliances, Turning)</th><td><span class="mono">cpt_vs_scratch/eval_tuned_ext/results/458db89212175ec7/</span></td></tr>
<tr><th scope="row">이전 평가 (MLP, 고정)</th><td><span class="mono">cpt_vs_scratch/eval/results/4b1bd35561425650/</span></td></tr>
<tr><th scope="row">학습 실행</th><td><span class="mono">cpt_vs_scratch/train/runs/main/</span> (step별 train loss <span class="mono">logs/steps_*.jsonl</span>, val 복원 loss <span class="mono">logs/val_full.jsonl</span>; 128k 연장 <span class="mono">train/extend_s0_128k.sh</span>)</td></tr>
<tr><th scope="row">이 보고서</th><td><span class="mono">cpt_vs_scratch/report/</span> (build_data.py, bootstrap_ci.py, naive_baselines.py, naive_ci.py, ext_seed0_ci.py, cross_budget.py, loss_data.py, make_report.py 및 각 결과 json)</td></tr>
</tbody></table></div>
</section>
</main></div>
'''
# the cross-budget section (NEWSEC) is §5 in both versions. Without A1 1e-4 it takes the place of the LR
# section, so the later numbers stay; with it, the template's §5.. shift up by one.
if NO1E4:
    html = re.sub(r'<!--1e4-->.*?<!--/1e4-->', '', html, flags=re.S)
    assert '§5' not in html
else:
    html = re.sub(r'<!--no1e4-->.*?<!--/no1e4-->', '', html, flags=re.S)
    html = re.sub(r'(<span class="num">|<a href="#s\d+">|§)(\d+)', lambda m: m[1] + str(int(m[2]) + (int(m[2]) >= 5)), html)
html = html.replace('NEWSEC', '5')
html = re.sub(r'<!--/?(no)?1e4-->', '', html)
(HERE/('cpt_vs_scratch_results_no1e4.html' if NO1E4 else 'cpt_vs_scratch_results.html')).write_text(html)
print('wrote', len(html), '| A0 best:', a0_best, '| A1 sig', sum(pos_m), 'A2 sig', sum(neg_m))
