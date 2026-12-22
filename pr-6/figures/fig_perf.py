#!/usr/bin/env python3
"""Figure 1 of the PR #6 report: speed of py-parsec on two later PaRSEC commits,
relative to the one main bundles, for every measure of the benchmark.

Data: ../report/perf_rows.json (make_results.py from the benchmark summary).
Message: the new pin is within a few percent of main's PaRSEC everywhere; insertion
alone is slightly slower, insertion plus completion slightly faster.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figtools as ft  # noqa: E402

plt.style.use(os.path.join(HERE, "paper.mplstyle"))
rows = json.load(open(os.path.join(HERE, "..", "report", "perf_rows.json")))

# Report text width: A4 with 2.2 cm margins, 16.6 cm = 6.5 in.
fig, ax = plt.subplots(figsize=(6.5, 4.4))
labels, ys, y, groups = [], [], 0.0, []
for i, r in enumerate(rows):
    if i == 0 or r["group"] != rows[i - 1]["group"]:
        if i:
            y += 0.7
        groups.append((r["group"], y))
    ys.append(y)
    labels.append(r["label"].replace("\\_", "_").replace("$\\times$", "×"))
    y += 1.0

series = [("prev", "bc057df44 (PR #6, 8 Dec)", ft.SKY, "s", -0.17),
          ("new", "ac8e5900e (PR #6 now)", ft.BLUE, "o", 0.17)]
for key, name, color, marker, dy in series:
    yy = [v + dy for v in ys]
    x = [r[f"{key}_speed"] for r in rows]
    lo = [r[f"{key}_speed"] - r[f"{key}_lo"] for r in rows]
    hi = [r[f"{key}_hi"] - r[f"{key}_speed"] for r in rows]
    ax.errorbar(x, yy, xerr=[lo, hi], fmt=marker, color=color, ms=4.2, mec=color,
                mfc=color if key == "new" else "white", elinewidth=0.9, capsize=1.8, label=name, zorder=3)

ax.axvline(1.0, color=ft.GRAY, lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.set_yticks(ys)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("Speed relative to f81532dbe (PaRSEC that main bundles); > 1 is faster")
xmin = min(min(r["prev_lo"], r["new_lo"]) for r in rows)
xmax = max(max(r["prev_hi"], r["new_hi"]) for r in rows)
pad = 0.02
ax.set_xlim(min(0.85, xmin - pad), max(1.15, xmax + pad))
for name, gy in groups:
    # group heading in the label column, right-aligned with the row labels below it
    ax.text(-0.012, gy - 0.55, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=8, fontweight="bold", color=ft.REF)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handletextpad=0.3,
          columnspacing=1.2, borderaxespad=0.6)
for s in ("left",):
    ax.spines[s].set_visible(False)
fig.tight_layout()
ft.save(fig, os.path.join(HERE, "fig_perf"))
print("wrote", os.path.join(HERE, "fig_perf.pdf"))
