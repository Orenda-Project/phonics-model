#!/usr/bin/env python3
"""Figures for the phonics technical report.

Every number below is copied by hand from RUNLOG.md (repo root); the entry
that holds it is named in the comment beside it. Nothing is simulated.
Run: python3 make_figures.py   (writes figures/*.pdf)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GREEN, PINK, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#191919"
plt.rcParams.update({
    "font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": GREY, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
})

# ---------------------------------------------------------------- Figure 1
# T2 oracle accept (% of correct clips accepted when the threshold is picked
# on T2 for 10% wrong accept). Group, name, value, source entry in RUNLOG.
T2 = [
    # students of the old teacher (v6)
    ("old", "F", 66.4),          # RUNLOG 2026-12-19 Listener T2
    ("old", "v10a", 66.1),       # RUNLOG 2026-12-19 Listener T2
    ("old", "X1 (previous release)", 68.0),  # RUNLOG 2026-12-19 Listener T2
    ("old", "pd1 (pseudo-labels)", 68.4),    # RUNLOG 2026-12-19 09:40
    ("old", "se4 (hard negatives)", 66.8),   # RUNLOG 2026-12-20 04:05
    ("old", "se5", 66.2),        # RUNLOG 2026-12-20 04:05
    ("old", "se6", 66.5),        # RUNLOG 2026-12-20 04:05
    # X1 plus a separate added-vowel detector (not shipped)
    ("det", "X1 + vowel detector", 78.0),    # RUNLOG 2026-12-19 12:30
    # students of teacher tf5 (real-phone added-vowel negatives)
    ("tf5", "td5a", 77.8),       # RUNLOG 2026-12-19 22:15
    ("tf5", "td5b (released)", 78.1),        # RUNLOG 2026-12-20 00:30
    ("tf5", "td5c", 76.3),       # RUNLOG 2026-12-20 00:30
    ("tf5", "td5d", 77.7),       # RUNLOG 2026-12-20 06:30
    ("tf5", "td5e", 76.8),       # RUNLOG 2026-12-20 08:00
    ("tf5", "td5f", 77.2),       # RUNLOG 2026-12-20 09:54
    # later variants: phone-channel positives, soups, fine-tunes
    ("late", "td6a", 78.5),      # RUNLOG 2026-12-20 10:55
    ("late", "td6f", 76.5),      # RUNLOG 2026-12-20 13:15
    ("late", "td6g", 76.1),      # RUNLOG 2026-12-20 15:00
    ("late", "td6h", 76.7),      # RUNLOG 2026-12-20 16:40
    ("late", "td6i", 76.9),      # RUNLOG 2026-12-20 18:35
    ("late", "td6avgfg (soup)", 76.6),       # RUNLOG 2026-12-20 18:35
    ("late", "f1 (fine-tune)", 77.7),        # RUNLOG 2026-12-20 23:05
    ("late", "f2", 78.4),        # RUNLOG 2026-12-21 01:00
    ("late", "f4", 77.0),        # RUNLOG 2026-12-21 01:00
    ("late", "f12 (soup)", 77.9),            # RUNLOG 2026-12-21 01:00
]
TEACHERS = [("teacher v6", 74.5),   # RUNLOG 2026-12-19 Listener T2
            ("teacher tf5", 80.1),  # RUNLOG 2026-12-20 13:15
            ("teacher tf6", 80.0)]  # RUNLOG 2026-12-20 13:15
STYLE = {"old": (BLUE, "o", "3 MB students of teacher v6"),
         "det": (PINK, "D", "X1 + separate vowel detector (not shipped)"),
         "tf5": (ORANGE, "s", "3 MB students of teacher tf5"),
         "late": (GREEN, "^", "later variants (teachers tf5/tf6, soups, fine-tunes)")}

fig, ax = plt.subplots(figsize=(5.6, 4.3))
n = len(T2)
seen = set()
for i, (g, name, v) in enumerate(T2):
    y = n - 1 - i
    c, m, lab = STYLE[g]
    ax.plot([60, v], [y, y], color="#d9d9d9", lw=0.8, zorder=1)
    ax.plot(v, y, m, color=c, ms=5.5, zorder=3, label=None if g in seen else lab)
    seen.add(g)
    ax.text(v + 0.35, y, f"{v:.1f}", va="center", ha="left", color=INK, fontsize=7)
ax.axvline(TEACHERS[0][1], color=GREY, lw=0.9, ls=":", zorder=0)
ax.text(TEACHERS[0][1], n - 0.2, "teacher v6\n74.5", ha="center", va="bottom", color=INK, fontsize=6.5)
ax.axvline(TEACHERS[1][1], color=GREY, lw=0.9, ls="--", zorder=0)
ax.text(TEACHERS[1][1], n - 0.2, "teachers tf5 80.1,\ntf6 80.0", ha="center", va="bottom", color=INK, fontsize=6.5)
ax.set_yticks(range(n)); ax.set_yticklabels([t[1] for t in T2][::-1])
ax.set_ylim(-0.7, n + 1.3); ax.set_xlim(60, 85)
ax.set_xlabel("T2 oracle: % of correct clips accepted at 10% wrong accept\n(threshold selected on the test set)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", frameon=False, fontsize=7, ncol=2, bbox_to_anchor=(0.36, -0.17), columnspacing=1.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_t2_progression.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# x = wrong accept of a neighbouring sound on phone-ised held-out children's
# clips (%), y = accept of recogniser-confirmed clean correct clips (%), both
# at each model's shipped thresholds (gauntlet B scorer).
SHIP = [
    ("X1", 8.3, 54.2, "base"),        # RUNLOG 2026-12-20 10:55
    ("td5b", 15.4, 59.0, "base"),     # RUNLOG 2026-12-20 10:55
    ("td6a", 13.9, 54.7, "td6"),      # RUNLOG 2026-12-20 10:55
    ("td6f", 10.8, 55.7, "td6"),      # RUNLOG 2026-12-20 13:15
    ("td6g", 11.5, 55.7, "td6"),      # RUNLOG 2026-12-20 15:00
    ("td6h", 14.3, 58.4, "td6"),      # RUNLOG 2026-12-20 16:40
    ("td6i", 12.6, 56.0, "td6"),      # RUNLOG 2026-12-20 18:35
    ("td6avgfg", 11.0, 56.1, "td6"),  # RUNLOG 2026-12-20 18:35
    ("s1", 12.9, 57.5, "soup"),       # RUNLOG 2026-12-20 21:40
    ("s2", 13.9, 57.9, "soup"),       # RUNLOG 2026-12-20 21:40
    ("s3", 15.5, 59.0, "soup"),       # RUNLOG 2026-12-20 21:40
    ("s4", 14.1, 58.3, "soup"),       # RUNLOG 2026-12-20 21:40
    ("s5", 13.2, 57.4, "soup"),       # RUNLOG 2026-12-20 21:40
    ("s6", 13.4, 57.2, "soup"),       # RUNLOG 2026-12-20 21:40
    ("s7", 14.1, 58.7, "soup"),       # RUNLOG 2026-12-20 21:40
    ("f1s5", 13.1, 57.4, "soup"),     # RUNLOG 2026-12-20 23:05
    ("f1s7", 11.9, 57.2, "soup"),     # RUNLOG 2026-12-20 23:05
    ("f12", 10.6, 56.1, "soup"),      # RUNLOG 2026-12-21 01:00
    ("f124", 11.8, 55.9, "soup"),     # RUNLOG 2026-12-21 01:00
    ("f1", 10.1, 55.7, "ft"),         # RUNLOG 2026-12-20 23:05
    ("f2", 11.2, 56.2, "ft"),         # RUNLOG 2026-12-21 01:00
    ("f4", 13.5, 56.6, "ft"),         # RUNLOG 2026-12-21 01:00
]
# Threshold sweeps (all thresholds scaled by one factor): RUNLOG 2026-12-20 15:00
SWEEP = {
    "X1":   [(8.3, 54.2), (10.8, 58.5), (11.0, 59.0), (15.4, 64.5)],
    "td5b": [(10.8, 51.9), (15.4, 59.0)],
    "td6f": [(10.8, 55.7), (13.6, 59.0), (15.4, 61.5)],
}
S2 = {"base": (INK, "o", "X1 and td5b (released)"),
      "td6": (GREEN, "^", "phone/child-aware students (td6)"),
      "soup": (PINK, "D", "weight averages"),
      "ft": (ORANGE, "s", "short fine-tunes of td5b")}
fig, ax = plt.subplots(figsize=(5.6, 2.9))
for name, (c, ls) in {"X1": (BLUE, "-"), "td5b": (INK, "--"), "td6f": (GREEN, ":")}.items():
    xs, ys = zip(*SWEEP[name])
    ax.plot(xs, ys, ls, color=c, lw=1.3, zorder=1)
    ax.text(xs[-1] + 0.2, ys[-1], f"{name} sweep", color=INK, fontsize=7, va="center")
seen = set()
for name, x, y, g in SHIP:
    c, m, lab = S2[g]
    ax.plot(x, y, m, color=c, ms=6 if g == "base" else 4.5, mec="white", mew=0.6, zorder=3,
            label=None if g in seen else lab)
    seen.add(g)
for name, dx, dy in [("X1", 0.2, -0.7), ("td5b", 0.25, -0.75), ("f1", -0.15, -0.5), ("td6a", 0.2, -0.4)]:
    x, y = next((a, b) for n_, a, b, _ in SHIP if n_ == name)
    ax.text(x + dx, y + dy, name, fontsize=7, color=INK, ha="right" if dx < 0 else "left", va="center")
ax.set_xlabel("children's clips: % accepted when asked about a neighbouring (wrong) sound")
ax.set_ylabel("clean correct clips accepted (%)")
ax.set_xlim(7.5, 17.8); ax.set_ylim(51, 65.5)
ax.legend(loc="upper left", frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_tradeoff.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Figure 3
# 3-draw vowel test: takes (of 153) in which the phone recogniser hears an
# extra vowel after a consonant; and takes (of 45) for m, n, sh, l, y.
SPK = [
    ("X2_8000", 112, 30, "12-16"),   # RUNLOG 2026-12-17 (3-draw line): 112/153, 30/45
    ("Y_1000", 99, 25, "12-17"),     # RUNLOG 2026-12-17 (3-draw line): 99/153, 25/45
    ("Y6_500", 87, 24, "12-18"),     # RUNLOG 2026-12-18 11:15: 87/153, 24/45
    ("Y9_250", 87, 23, "12-18"),     # RUNLOG 2026-12-18 (Y11_500 deploy line): 87, 23
    ("Y11_500", 77, 20, "12-18"),    # RUNLOG 2026-12-18 (Y11_500 deploy line): 77/153, 20/45
    ("Yg9_250", 75, 18, "12-19"),    # RUNLOG 2026-12-19 (Yg9_250 deploy line): 75/153, 18/45
]
plt.rcParams['font.size'] = 7
fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.8))
names = [f"{s[0].replace('_', chr(10))}\n{s[3]}" for s in SPK]
for ax, idx, tot, title in [(axes[0], 1, 153, "extra vowel heard, 17 consonants (of 153 takes)"),
                            (axes[1], 2, 45, "extra vowel heard, m n sh l y (of 45 takes)")]:
    vals = [s[idx] for s in SPK]
    bars = ax.bar(range(len(SPK)), vals, width=0.62, color=BLUE)
    bars[-1].set_color(ORANGE)
    for i, v in enumerate(vals):
        ax.text(i, v + tot * 0.012, str(v), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(SPK))); ax.set_xticklabels(names, fontsize=6.3)
    ax.set_ylim(0, tot * 0.86); ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("takes (lower is better)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_speaker_vowel.pdf")); plt.close(fig)
print("figures written to", OUT)
