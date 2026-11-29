#!/usr/bin/env python3
"""Build svm_vs_linear.html (RBF-SVM vs Table 7 linear decoder, classification tasks) from svm_compare.json."""
import json
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
D = json.loads((HERE/'svm_compare.json').read_text())
CSS = (HERE/'report_style.css.html').read_text()
B = D['budgets']; BL = [f'{b//1000}k' for b in B]
TASKS = D['tasks']; MAIN3 = TASKS[:3]
NAME = {'tep': 'TEP', 'sk_chemical': 'SK Chemical', 'hydraulic_system': 'Hydraulic System', 'turning_chatter': 'Turning Chatter'}
BLOCKS = {'tep': '9,000 run', 'sk_chemical': '8 segment', 'hydraulic_system': '441 cycle', 'turning_chatter': '17 file'}
CONDS = [('A1 1e-3', 'A1 CPT 1e-3', 's1'), ('A2 1e-3', 'A2 scratch 1e-3', 's2'), ('A1 1e-4', 'A1 CPT 1e-4', 's3')]
PROTO = [('linear', 'Linear (Table 7)'), ('svm', 'RBF SVM')]
COMPS = [('A1 1e-3 vs A2 1e-3', 'A1 − A2', 's1'), ('A1 1e-3 vs A0', 'A1 − A0', 's4')]
P, SEED, CI, LIFT = D['point'], D['seed'], D['ci'], D['svm_minus_linear']


def pm(v, d=3):
    return ('+' if v > 0 else '−' if v < 0 else '±') + f'{abs(v):.{d}f}'


def frame(W, H, L, R, T, Bm, lo, hi, title, sub, signed=False, ticks=4):
    x = lambda i: L + i * (W - L - R) / (len(B) - 1)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - Bm)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title} {sub}">',
         f'<text class="ct" x="{L}" y="14">{title}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">{sub}</text>']
    for k in range(ticks):
        v = lo + (hi - lo) * k / (ticks - 1)
        s.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                 f'<text class="tk" x="{L-6}" y="{y(v)+3:.1f}" text-anchor="end">{(f"{v:+.3f}" if signed else f"{v:.3f}")}</text>')
    for i, b in enumerate(BL):
        s.append(f'<text class="tk" x="{x(i):.1f}" y="{H-10}" text-anchor="middle">{b}</text>')
    return s, x, y


def padded(vals, frac=.1):
    lo, hi = min(vals), max(vals); p = (hi - lo) * frac or .005
    return lo - p, hi + p


def score_panel(t, proto, plabel, lo, hi):
    s, x, y = frame(300, 190, 48, 12, 26, 28, lo, hi, plabel, 'macro-F1 · 높을수록 좋음')
    a0 = P[proto][t]['A0'][0]
    s.append(f'<line class="ref" x1="48" x2="288" y1="{y(a0):.1f}" y2="{y(a0):.1f}"><title>A0 (공개 MOMENT-small) {a0:.3f}</title></line>')
    for c, label, cls in CONDS:
        pts = [(x(i), y(P[proto][t][f'{c}|{n}'][0]), P[proto][t][f'{c}|{n}']) for i, n in enumerate(B)]
        s.append(f'<polyline class="ln {cls}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts)}"/>')
        for (a, b, (m, sd)), bl in zip(pts, BL):
            s.append(f'<circle class="pt {cls}" cx="{a:.1f}" cy="{b:.1f}" r="3.2"><title>{plabel} · {label} · N={bl} · {m:.3f} (seed sd {sd:.3f})</title></circle>')
    return ''.join(s) + '</svg>'


def delta_vals(t, proto, comp):
    sd = SEED[proto][t]; a0 = P[proto][t]['A0'][0]
    if comp.endswith('A0'):
        return [[v - a0 for v in sd[f'A1 1e-3|{n}']] for n in B]
    return [[a - b for a, b in zip(sd[f'A1 1e-3|{n}'], sd[f'A2 1e-3|{n}'])] for n in B]


def delta_panel(t, proto, plabel, lo, hi):
    s, x, y = frame(300, 190, 52, 12, 26, 28, lo, hi, plabel, '+면 A1이 나음', signed=True)
    s.append(f'<line class="zero" x1="52" x2="288" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    for comp, label, cls in COMPS:
        ci = CI[proto][t][comp]
        band = [f'{x(i):.1f},{y(r[2]):.1f}' for i, r in enumerate(ci)] + [f'{x(i):.1f},{y(r[1]):.1f}' for i, r in reversed(list(enumerate(ci)))]
        s.append(f'<polygon class="band {cls}" points="{" ".join(band)}"/>')
    for comp, label, cls in COMPS:
        ci = CI[proto][t][comp]; dv = delta_vals(t, proto, comp)
        s.append(f'<polyline class="ln {cls}" points="{" ".join(f"{x(i):.1f},{y(r[0]):.1f}" for i, r in enumerate(ci))}"/>')
        for i, r in enumerate(ci):
            for j, v in enumerate(dv[i]):
                s.append(f'<circle class="pt {cls} sd1" cx="{x(i)+(j-1)*3.2:.1f}" cy="{y(v):.1f}" r="2.2"><title>{plabel} · {label} · seed {j} · N={BL[i]} · {pm(v)}</title></circle>')
            star = r[1] > 0 or r[2] < 0
            s.append(f'<circle class="pt {cls}{"" if star else " hollow"}" cx="{x(i):.1f}" cy="{y(r[0]):.1f}" r="3.4"><title>{plabel} · {label} · N={BL[i]} · {pm(r[0])} [95% {pm(r[1])}, {pm(r[2])}]{" · 구간이 0을 벗어남" if star else ""}</title></circle>')
    return ''.join(s) + '</svg>'


LIFT_ROWS = [('R', '무작위 초기화 R'), ('A2 1e-3|2000', 'A2 2k'), ('A2 1e-3|64000', 'A2 64k'), ('A1 1e-3|2000', 'A1 2k'),
             ('A1 1e-3|64000', 'A1 64k'), ('v3_small', 'v3 small'), ('A0', 'A0 (공개)')]


def lift_panel(t):
    W, L, R, T, rowh = 300, 104, 14, 26, 22
    H = T + rowh * len(LIFT_ROWS) + 26
    vals = [P[p][t][k][0] for p, _ in PROTO for k, _ in LIFT_ROWS]
    lo, hi = padded(vals, .06); lo = max(0, lo); hi = min(1, hi) if hi > 1 else hi
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{NAME[t]} linear vs SVM per encoder">',
         f'<text class="ct" x="8" y="14">{NAME[t]}</text><text class="cs" x="{W-R}" y="14" text-anchor="end">macro-F1</text>']
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        s.append(f'<line class="grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T}" y2="{H-22}"/><text class="tk" x="{x(v):.1f}" y="{H-8}" text-anchor="middle">{v:.2f}</text>')
    for i, (k, label) in enumerate(LIFT_ROWS):
        yy = T + rowh * i + rowh / 2
        a, b = P['linear'][t][k][0], P['svm'][t][k][0]
        s.append(f'<text class="tk lbl" x="{L-8}" y="{yy+3.5:.1f}" text-anchor="end">{label}</text>'
                 f'<line class="dumb" x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
                 f'<circle class="dot-lin" cx="{x(a):.1f}" cy="{yy:.1f}" r="4"><title>{label} · Linear {a:.3f}</title></circle>'
                 f'<circle class="dot-svm" cx="{x(b):.1f}" cy="{yy:.1f}" r="4.4"><title>{label} · SVM {b:.3f} (SVM − Linear {pm(LIFT[t][k][0])}, 95% [{pm(LIFT[t][k][1])}, {pm(LIFT[t][k][2])}])</title></circle>')
    return ''.join(s) + '</svg>'


def sig(r):
    return 1 if r[1] > 0 else -1 if r[2] < 0 else 0


def cell_marks(proto, t, comp):
    return ''.join(f'<td class="num {"pos" if sig(r) > 0 else "neg" if sig(r) < 0 else ""}">{pm(r[0])}{" ●" if sig(r) else ""}</td>' for r in CI[proto][t][comp])


def ci_table(comp_key, label):
    rows = []
    for t in TASKS:
        for proto, plabel in PROTO:
            rows.append(f'<tr{" class=sum2" if t == "turning_chatter" else ""}><th scope="row">{NAME[t]} · {plabel}</th>{cell_marks(proto, t, comp_key)}</tr>')
    return (f'<div class="table-wrap"><table><thead><tr><th>{label} (+면 왼쪽이 나음)</th>{"".join(f"<th class=num>{b}</th>" for b in BL)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def count_row(proto, comp):
    pos = sum(sig(r) > 0 for t in MAIN3 for r in CI[proto][t][comp]); neg = sum(sig(r) < 0 for t in MAIN3 for r in CI[proto][t][comp])
    return pos, neg


def seed_all(proto, t, comp):
    dv = delta_vals(t, proto, comp)
    return sum(all(v > 0 for v in x) for x in dv), sum(all(v < 0 for v in x) for x in dv)


def count_table():
    rows = []
    for comp, label in [('A1 1e-3 vs A2 1e-3', 'A1 − A2'), ('A1 1e-3 vs A0', 'A1 − A0'), ('A2 1e-3 vs A0', 'A2 − A0'), ('A1 1e-4 vs A2 1e-3', 'A1(1e-4) − A2')]:
        cells = []
        for proto, _ in PROTO:
            p_, n_ = count_row(proto, comp)
            cells.append(f'<td class="num">{p_}</td><td class="num">{n_}</td>')
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return ('<div class="table-wrap"><table><thead><tr><th rowspan="2">비교</th><th class="num" colspan="2">Linear (Table 7)</th><th class="num" colspan="2">RBF SVM</th></tr>'
            '<tr><th class="num">왼쪽 우세</th><th class="num">오른쪽 우세</th><th class="num">왼쪽 우세</th><th class="num">오른쪽 우세</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def rank_rho(t):
    keys = [f'{c}|{n}' for c, _, _ in CONDS for n in B]
    return spearmanr([P['svm'][t][k][0] for k in keys], [P['linear'][t][k][0] for k in keys]).correlation


def diag_table():
    rows = []
    for t in TASKS:
        cnt = D['svm_C'][t]['counts']
        rows.append(f'<tr{" class=sum2" if t == "turning_chatter" else ""}><th scope="row">{NAME[t]}</th><td>{", ".join(f"{c}: {n}" for c, n in cnt.items())}</td>'
                    f'<td class="num">{D["svm_C"][t]["edge_rate"]*100:.0f}%</td><td class="num">{D["val_test"][t]:.2f}</td><td class="num">{rank_rho(t):+.2f}</td></tr>')
    return ('<div class="table-wrap"><table><thead><tr><th>과제</th><th>선택된 C (모델 59개)</th><th class="num">격자 끝 선택</th>'
            '<th class="num">val–test 상관 (SVM)</th><th class="num">Linear와 순위 상관 ρ</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def ref_table():
    rows = []
    for k, label in [('A0', 'A0 (공개 MOMENT-small)'), ('v3_small', 'v3 small (기존 CPT)'), ('R', '무작위 초기화 R (3 seed)'),
                     ('A1 1e-3|64000', 'A1 1e-3 · 64k'), ('A2 1e-3|64000', 'A2 1e-3 · 64k'), ('A1 1e-4|64000', 'A1 1e-4 · 64k')]:
        cells = []
        for t in TASKS:
            a, b = P['linear'][t][k][0], P['svm'][t][k][0]; l = LIFT[t][k]
            cells.append(f'<td class="num">{a:.3f}</td><td class="num"><strong>{b:.3f}</strong><span class="sd">{pm(l[0])}{" ●" if l[1] > 0 or l[2] < 0 else ""}</span></td>')
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    head2 = ''.join('<th class="num">Linear</th><th class="num">SVM · 차이</th>' for _ in TASKS)
    return ('<div class="table-wrap"><table><thead><tr><th rowspan="2">인코더</th>' + ''.join(f'<th class="num" colspan="2">{NAME[t]}</th>' for t in TASKS) +
            f'</tr><tr>{head2}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def legend(items):
    return '<div class="legend">' + ''.join(items) + '</div>'


LEG_SCORE = legend([f'<span><i class="sw" style="background:var(--{c})"></i>{l}</span>' for _, l, c in CONDS] +
                   ['<span><i class="sw dash"></i>A0 (공개 MOMENT-small)</span>'])
LEG_DELTA = legend([f'<span><i class="sw" style="background:var(--{c})"></i>{l} (선: seed 평균 차이, 띠: block bootstrap 95% 구간, 옅은 점: 학습 seed별)</span>' for _, l, c in COMPS] +
                   ['<span>속이 찬 점: 구간이 0을 벗어남 · 빈 점: 0 포함</span>'])
LEG_LIFT = legend(['<span><i class="dotkey lin"></i>Linear (Table 7)</span>', '<span><i class="dotkey svm"></i>RBF SVM</span>'])


def score_section():
    out = []
    for t in TASKS:
        vals = [P[p][t][f'{c}|{n}'][0] for p, _ in PROTO for c, _, _ in CONDS for n in B] + [P[p][t]['A0'][0] for p, _ in PROTO]
        lo, hi = padded(vals)
        out.append(f'<h3>{NAME[t]} <span class="muted">· 테스트 블록 {BLOCKS[t]} · 두 그림은 같은 세로축</span></h3><div class="charts">' +
                   ''.join(f'<figure class="chart">{score_panel(t, p, pl, lo, hi)}</figure>' for p, pl in PROTO) + '</div>')
    return ''.join(out)


def delta_section():
    out = []
    for t in TASKS:
        vals = [v for p, _ in PROTO for comp, _, _ in COMPS for r in CI[p][t][comp] for v in r] + \
               [v for p, _ in PROTO for comp, _, _ in COMPS for x in delta_vals(t, p, comp) for v in x] + [0]
        lo, hi = padded(vals, .06)
        out.append(f'<h3>{NAME[t]}</h3><div class="charts">' + ''.join(f'<figure class="chart">{delta_panel(t, p, pl, lo, hi)}</figure>' for p, pl in PROTO) + '</div>')
    return ''.join(out)


lp, ln = count_row('linear', 'A1 1e-3 vs A2 1e-3'); sp, sn = count_row('svm', 'A1 1e-3 vs A2 1e-3')
r_sk = SEED  # noqa
R_SK = P['svm']['sk_chemical']['R']; SK_MAX = max(P['svm']['sk_chemical'][f'{c}|{n}'][0] for c, _, _ in CONDS for n in B)
EXTRA_CSS = '''<style>
svg .band { stroke: none; fill-opacity: .14; } svg .band.s1 { fill: var(--s1); } svg .band.s4 { fill: var(--s4); }
svg .pt.hollow { fill: var(--bg); stroke-width: 1.8; } svg .pt.hollow.s1 { stroke: var(--s1); } svg .pt.hollow.s4 { stroke: var(--s4); }
svg .dumb { stroke: var(--rule); stroke-width: 2.4; } svg .lbl { font-family: var(--font-body); font-size: 11px; fill: var(--fg); }
svg .dot-lin { fill: var(--bg); stroke: var(--fg-2); stroke-width: 1.8; } svg .dot-svm { fill: var(--accent); stroke: var(--bg); stroke-width: 1.5; }
.dotkey { display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: middle; margin-right: 6px; }
.dotkey.lin { border: 1.8px solid var(--fg-2); background: var(--bg); } .dotkey.svm { background: var(--accent); }
.charts.four { grid-template-columns: repeat(2, minmax(0, 1fr)); }
</style>'''

html = f'''<title>SVM 대 Linear 분류 평가</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+KR:wght@400;500;600;700&family=Noto+Serif+KR:wght@600;700&display=swap">
{CSS}
{EXTRA_CSS}
<div class="page">
<nav class="toc" aria-label="목차"><div class="toc-title">목차</div><ol>
<li><a href="#summary">요약</a></li><li><a href="#protocol">평가 방법</a></li><li><a href="#lift">인코더별 점수 변화</a></li>
<li><a href="#curves">예산별 점수 곡선</a></li><li><a href="#deltas">짝 차이와 구간</a></li><li><a href="#counts">유의한 칸 수</a></li>
<li><a href="#diag">SVM 진단</a></li><li><a href="#reading">해석과 한계</a></li></ol></nav>
<main>
<header class="doc"><div class="eyebrow">CPT 대 Scratch · 분류 과제 decoder 비교 · 2026-11-02</div>
<h1>RBF SVM으로 다시 본 분류 결과</h1>
<p class="subtitle">같은 고정 인코더 59개를 MOMENT의 RBF SVM 프로토콜로 다시 평가해, 앞서 쓴 Table 7 linear decoder 결과와 나란히 놓았습니다. 대상은 TEP, SK Chemical, Hydraulic System이고, Turning Chatter는 참고용으로 함께 실었습니다.</p></header>

<h2 id="summary">요약</h2>
<div class="callout"><ul>
<li><strong>SVM은 모든 인코더의 점수를 올리고, 약한 인코더일수록 많이 올립니다.</strong> 무작위 초기화 인코더 R이 Linear 대비 TEP {pm(LIFT["tep"]["R"][0])}, SK {pm(LIFT["sk_chemical"]["R"][0])}, Hydraulic {pm(LIFT["hydraulic_system"]["R"][0])} 올랐습니다. A0는 {pm(LIFT["tep"]["A0"][0])}, {pm(LIFT["sk_chemical"]["A0"][0])}, {pm(LIFT["hydraulic_system"]["A0"][0])}에 그쳤습니다. 그래서 인코더 사이 차이가 크게 줄어듭니다.</li>
<li><strong>SK Chemical에서는 무작위 초기화 R이 가장 높습니다.</strong> R은 {R_SK[0]:.3f}로, 사전학습한 어떤 조건의 평균(최대 {SK_MAX:.3f})보다 높고 세 seed 모두 0.57 이상입니다. SVM 점수가 사전학습의 질보다 커널 분류기 쪽을 더 반영한다는 뜻입니다.</li>
<li><strong>Hydraulic System은 두 방식의 결론이 같습니다.</strong> 모든 예산에서 A1이 A0보다 유의하게 높습니다. 두 방식의 순위 상관은 ρ = {rank_rho("hydraulic_system"):+.2f}입니다.</li>
<li><strong>A1 − A2:</strong> 주 분석 3개 과제의 18칸 중 구간이 0을 벗어난 칸이 Linear는 A1 우세 {lp}, A2 우세 {ln}이었고, SVM은 A1 우세 {sp}, A2 우세 {sn}입니다. SVM에서 A1 우세 칸은 대부분 2k–8k에 몰려 있습니다(TEP, Hydraulic). 작은 예산에서 CPT가 낫다는 H1 방향과 맞습니다.</li>
<li><strong>TEP는 SVM에서 천장에 닿았습니다.</strong> 사전학습한 모든 조건이 0.995 이상이고, 조건 사이 차이는 모두 0.005 미만입니다. TEP는 SVM으로 인코더를 구분하는 데 쓰기 어렵습니다.</li>
<li><strong>Turning Chatter는 SVM에서도 불안정합니다.</strong> C가 격자 끝에서 선택된 비율이 {D["svm_C"]["turning_chatter"]["edge_rate"]*100:.0f}%이고, val–test 상관은 {D["val_test"]["turning_chatter"]:.2f}입니다. 주 분석에서 뺀 판단을 그대로 유지합니다.</li>
</ul></div>

<h2 id="protocol">평가 방법</h2>
<p>MOMENT 공개 코드(moment-research 3ab637e의 <span class="mono">unsupervised_representation_learning_multivariate.py</span>, <span class="mono">fit_svm</span>)를 따랐고, C를 고르는 방법 하나만 바꿨습니다.</p>
<div class="table-wrap"><table><thead><tr><th>항목</th><th>이번 SVM 평가</th><th>MOMENT 원본</th></tr></thead><tbody>
<tr><th scope="row">특징</th><td colspan="2">채널마다 마지막 encoder 출력을 관측된 패치(8개 시점이 모두 관측)만 평균, 채널을 이어 붙임 (C × 512). 특징 스케일링 없음</td></tr>
<tr><th scope="row">분류기</th><td colspan="2"><span class="mono">SVC(kernel='rbf', gamma='scale')</span>, tol 1e-3, max_iter 1e7, C ∈ {{1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1e3, 1e4, ∞}}</td></tr>
<tr><th scope="row">학습 표본</th><td colspan="2">train이 10,000개를 넘으면 층화 추출로 10,000개 (random_state 0). Hydraulic, Turning이 해당</td></tr>
<tr><th scope="row">C 선택</th><td>train으로만 학습하고 validation macro-F1로 선택 (동점이면 작은 C)</td><td>train+val에서 5-fold 교차검증</td></tr>
<tr><th scope="row">보고</th><td>선택된 C의 test macro-F1. 인코더마다 한 번 학습 (SVM은 결정적)</td><td>test accuracy</td></tr>
</tbody></table></div>
<p class="small">데이터 분할, 입력 정규화, TEP의 좌측 패딩, 인코더 로딩은 Table 7 linear 평가와 같은 코드를 씁니다. 커널 행렬을 GPU에서 float64로 미리 계산해 <span class="mono">kernel='precomputed'</span>로 넘겼는데, 계산 속도만 바뀌고 푸는 문제는 같습니다(A0·TEP 1,000개 표본에서 C 4개 모두 예측과 서포트 벡터 수 일치). 구간은 기존 보고서와 같은 짝지은 block bootstrap 2,000회입니다. 블록은 test 그룹이고, 과제마다 한 번 뽑은 표본을 모든 모델과 두 방식에 똑같이 씁니다. Linear는 모델마다 head seed 3개 평균, SVM은 모델마다 한 번 학습한 값입니다.</p>

<h2 id="lift">인코더별 점수 변화</h2>
<p>같은 인코더를 Linear와 SVM으로 평가한 점수를 잇습니다. 막대가 길수록 SVM이 많이 끌어올린 인코더입니다. 무작위 초기화 R이 가장 길고, 사전학습한 인코더들은 SVM에서 거의 한 점으로 모입니다.</p>
{LEG_LIFT}
<div class="charts four">{"".join(f'<figure class="chart">{lift_panel(t)}</figure>' for t in TASKS)}</div>
<p class="small">표의 작은 숫자는 SVM − Linear 차이이고, ●는 block bootstrap 95% 구간이 0을 벗어난 경우입니다.</p>
{ref_table()}

<h2 id="curves">예산별 점수 곡선</h2>
<p>과제마다 왼쪽이 Linear, 오른쪽이 SVM입니다. 한 과제의 두 그림은 세로축이 같아서 높이를 바로 비교할 수 있습니다. 점은 학습 seed 3개의 평균입니다.</p>
{LEG_SCORE}
{score_section()}

<h2 id="deltas">짝 차이와 구간</h2>
<p>A1 − A2(H1·H2)와 A1 − A0(추가 학습의 가치)를 두 방식에서 나란히 그렸습니다. 한 과제의 두 그림은 세로축이 같습니다. SVM의 A0는 한 번만 학습하므로 A1 − A0의 seed별 점은 학습 seed 3개의 A1 점수에서 A0 하나를 뺀 값입니다.</p>
{LEG_DELTA}
{delta_section()}
<h3>A1 − A2 <span class="muted">· ● 구간이 0을 벗어남</span></h3>
{ci_table('A1 1e-3 vs A2 1e-3', 'A1 − A2')}
<h3>A1 − A0</h3>
{ci_table('A1 1e-3 vs A0', 'A1 − A0')}

<h2 id="counts">유의한 칸 수</h2>
<p>주 분석 3개 과제(TEP, SK Chemical, Hydraulic) × 예산 6개 = 18칸 가운데, block bootstrap 95% 구간이 0을 벗어난 칸 수입니다.</p>
{count_table()}
<p class="small">SK Chemical은 test 블록이 8개뿐이라 구간이 넓습니다. 그래서 유의한 칸은 대부분 TEP와 Hydraulic에서 나옵니다. TEP의 SVM 차이는 모두 0.005 미만이라, 유의하더라도 실질적 차이는 아주 작습니다.</p>

<h2 id="diag">SVM 진단</h2>
{diag_table()}
<ul class="small">
<li>격자 끝 선택: C가 1e-4 또는 ∞에서 선택된 비율입니다. Turning은 ∞가 16번 선택됐습니다.</li>
<li>val–test 상관: 모델 59개의 선택된 val macro-F1과 test macro-F1 사이 상관입니다. SK({D["val_test"]["sk_chemical"]:.2f})와 Turning({D["val_test"]["turning_chatter"]:.2f})은 val로 고른 결과가 test에서 잘 재현되지 않습니다.</li>
<li>Linear와 순위 상관: 학습 조건 3개 × 예산 6개 = 18칸의 평균 점수 순위가 두 방식에서 얼마나 같은지입니다. Hydraulic만 높고, TEP와 SK에서는 거의 0입니다. 이 두 과제에서는 사전학습 조건 사이 차이가 decoder 선택에 따른 변동보다 작다는 뜻입니다.</li>
</ul>

<h2 id="reading">해석과 한계</h2>
<ul>
<li><strong>SVM은 사전학습 비교의 판별력을 낮춥니다.</strong> RBF 커널이 특징 위에서 비선형 경계를 직접 학습하기 때문에, 무작위 초기화 인코더의 특징으로도 높은 점수가 납니다. 사전학습의 효과를 보려는 이 연구에서는 Linear decoder 결과를 주 결과로 두고, SVM은 decoder를 바꿔도 결론이 유지되는지 보는 강건성 확인으로 쓰는 것을 권합니다.</li>
<li><strong>decoder를 바꿔도 유지되는 결론:</strong> Hydraulic에서 A1 > A0(전 예산). 2k에서 A1 > A2(TEP, Hydraulic 모두 두 방식에서 유의)와 TEP 4k에서 A1 > A2.</li>
<li><strong>decoder에 따라 달라지는 결론:</strong> TEP와 SK의 조건 간 순위, 8k 이상에서 A1과 A2의 우열. 예를 들어 Hydraulic 8k는 Linear에서 A2가, SVM에서 A1이 유의하게 높습니다.</li>
<li>C는 validation으로 골랐습니다. SK는 원래 segment가 17개뿐이라 val과 test가 각각 몇 개 segment로만 이뤄져 있어, 선택과 평가 모두 잡음이 큽니다.</li>
<li>특징은 Linear 평가와 같이 bf16 autocast로 뽑았습니다.</li>
</ul>
<p class="small">자료: <span class="mono">eval_svm/results/4427a3b031dbf01b</span> (SVM), <span class="mono">eval_tuned/results/fb14112cabd84c55</span> (Linear; Turning은 <span class="mono">eval_tuned_ext/results/458db89212175ec7</span>). 집계 <span class="mono">report/svm_compare.py</span>, 그림 <span class="mono">report/make_svm_report.py</span>.</p>
</main></div>'''

(HERE/'svm_vs_linear.html').write_text(html)
print('wrote svm_vs_linear.html', len(html))
