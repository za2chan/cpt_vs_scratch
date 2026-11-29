"""Plot the source composition of MOMENT pre-training windows (Time Series Pile, train split).

Input: pile_counts.json from count_pile_windows.py (official moment-research loader).
Output: pile_composition.{png,pdf}
"""
import collections
import json
import os
import sys

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "pile_counts.json")
rows = json.load(open(src))["train"]

DESC = {
    "SVDB": "ECG", "ECG": "ECG (MBA)", "MITDB": "ECG",
    "GHL": "gas-oil heating loop, simulated", "OPPORTUNITY": "wearable sensors",
    "KDD21": "UCR anomaly archive, mixed", "SMD": "server metrics", "IOPS": "web KPIs",
    "MGAB": "synthetic chaotic", "Daphnet": "gait accelerometer",
    "SensorScope": "environmental sensors", "NAB": "mixed streams", "YAHOO": "web traffic",
    "NASA-SMAP": "spacecraft telemetry", "NASA-MSL": "spacecraft telemetry",
    "Genesis": "pick-and-place machine", "Dodgers": "traffic loop sensor",
    "Occupancy": "room sensors",
    "monash": "Monash, short-horizon forecasting", "autoformer": "Autoformer, long-horizon forecasting",
    "UCR": "UCR/UEA, classification",
}
ECG = {"SVDB", "ECG", "MITDB"}
GENERAL = {"monash", "autoformer", "UCR"}

# light-mode categorical slots 1-3 (validated all-pairs in the reference palette)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"ecg": "#2a78d6", "anom": "#eb6834", "gen": "#1baf7a"}
GROUP_LABEL = {
    "ecg": "ECG (TSB-UAD: SVDB, MBA, MITDB)",
    "anom": "Other anomaly-detection series (TSB-UAD)",
    "gen": "Forecasting & classification benchmarks (Monash, Autoformer, UCR)",
}


def group(key):
    return "ecg" if key in ECG else "gen" if key in GENERAL else "anom"


counts = collections.Counter()
for r in rows:
    if r["ok"] and r["kept"]:
        p = r["name"].split("Timeseries-PILE/")[1].split("/")
        counts[p[2] if p[1] == "TSB-UAD-Public" else p[1]] += r["len"]
total = sum(counts.values())
items = sorted(counts.items(), key=lambda kv: -kv[1])
gshare = collections.Counter()
for k, v in items:
    gshare[group(k)] += v

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(8.6, 8.4), facecolor=SURFACE)
gs = fig.add_gridspec(2, 1, height_ratios=[0.7, 9], hspace=0.06, left=0.33, right=0.86, top=0.86, bottom=0.06)

fig.text(0.02, 0.965, "MOMENT pre-training windows are dominated by ECG", fontsize=13,
         fontweight="bold", color=INK, ha="left")
fig.text(0.02, 0.935,
         f"Time Series Pile train split, official moment-research loader: {total/1e6:.1f}M windows "
         "(seq_len 512, stride 1 for long series)", fontsize=9, color=INK2, ha="left")

# (a) one 100% bar by group
ax0 = fig.add_subplot(gs[0])
left = 0.0
for g in ["ecg", "anom", "gen"]:
    w = 100 * gshare[g] / total
    ax0.barh(0, w, left=left, height=0.6, color=COLOR[g], edgecolor=SURFACE, linewidth=2)
    if w > 5:
        ax0.text(left + w / 2, 0, f"{w:.1f}%", ha="center", va="center", color="white",
                 fontsize=10, fontweight="bold")
    left += w
gen_w = 100 * gshare["gen"] / total
ax0.annotate(f"{gen_w:.2f}%", xy=(100 - gen_w / 2, 0.3), xytext=(100, 0.95),
             ha="right", va="bottom", fontsize=9, color=INK,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax0.set_xlim(0, 100)
ax0.set_ylim(-0.5, 1.3)
ax0.axis("off")
ax0.text(-1.5, 0, "By group (100%)", ha="right", va="center", fontsize=9, color=INK)

# (b) per-source share
ax = fig.add_subplot(gs[1])
labels = [f"{k}  ·  {DESC.get(k, '')}" if k not in GENERAL else DESC[k] for k, _ in items]
shares = [100 * v / total for _, v in items]
ys = range(len(items))
ax.barh(ys, shares, height=0.72, color=[COLOR[group(k)] for k, _ in items], linewidth=0)
# group swatch at the row start, so identity survives on bars too thin to see
ax.scatter([-0.45] * len(items), list(ys), marker="s", s=22,
           c=[COLOR[group(k)] for k, _ in items], clip_on=False, zorder=3)
for y, (k, v), s in zip(ys, items, shares):
    ax.text(s + 0.3, y, f"{s:.2f}%  ({v/1e6:.2f}M)" if s < 1 else f"{s:.1f}%  ({v/1e6:.1f}M)",
            va="center", ha="left", fontsize=8, color=INK2)
ax.set_yticks(list(ys))
ax.set_yticklabels(labels, fontsize=8.5, color=INK)
ax.tick_params(axis="y", pad=14)
ax.invert_yaxis()
ax.set_xlim(0, 25)
ax.set_xlabel("Share of pre-training windows (%)", color=INK2)
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0, colors=INK2)
ax.tick_params(axis="y", colors=INK)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.set_facecolor(SURFACE)

handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[g]) for g in ["ecg", "anom", "gen"]]
fig.legend(handles, [GROUP_LABEL[g] for g in ["ecg", "anom", "gen"]], loc="upper left",
           bbox_to_anchor=(0.02, 0.92), ncol=1, frameon=False, fontsize=8.5,
           handlelength=1.2, labelcolor=INK)

for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(HERE, f"pile_composition.{ext}"), dpi=220, facecolor=SURFACE)
print({g: round(100 * v / total, 2) for g, v in gshare.items()}, total)
