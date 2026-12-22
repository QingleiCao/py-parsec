#!/usr/bin/env python3
"""Figure 2 of the PR #6 report. (a) GEMM rate on one V100 at every PaRSEC commit between the two pins of the PR:
one step, at 5bc39764e. (b) Sparing the two no-op tasks the version increment removes the loss; sparing one does not.
Data: ../report/cause_fig.json (make_cause.py)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figtools as ft  # noqa: E402
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
d = json.load(open(os.path.join(HERE, "..", "report", "cause_fig.json")))
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1]))
s = d["sweep"]; k = [x["commit"] for x in s].index("5bc39764e")
for rng, col, mk in ((range(k), ft.GRAY, "s"), (range(k, len(s)), ft.BLUE, "o")):
    y = [s[i]["med"] / 1000 for i in rng]
    a.errorbar(list(rng), y, yerr=[[(s[i]["med"] - s[i]["lo"]) / 1000 for i in rng], [(s[i]["hi"] - s[i]["med"]) / 1000 for i in rng]],
               fmt=mk, color=col, ms=3.4, elinewidth=0.8, capsize=0, zorder=3)
a.axvline(k - 0.5, color=ft.REF, lw=0.8, ls=(0, (3, 2)), zorder=1)
a.text(k - 1.0, 1.0, "5bc39764e (#931)\nand later", ha="right", va="center", fontsize=8, color=ft.INK)
a.annotate("", (k + 1.6, 1.0), (k - 0.7, 1.0), arrowprops=dict(arrowstyle="->", color=ft.REF, lw=0.8))
a.set_ylim(0, 7); a.set_xlim(-1, len(s))
a.set_xticks([0, len(s) - 1]); a.set_xticklabels(["bc057df44\n(8 Dec)", "ac8e5900e\n(now)"])
for lab, ha in zip(a.get_xticklabels(), ("left", "right")): lab.set_ha(ha)
a.set_ylabel("GEMM rate (TFlop/s)"); a.set_xlabel("PaRSEC master commits, in order")
rows = [("8bd668a17", "before (8bd668a17)"), ("ac8e5900e", "ac8e5900e"), ("ac8-flushfix", "flush task spared"), ("ac8-phfix", "placeholder spared"), ("ac8-noopfix", "both spared")]
v = {(x["commit"], x["bench"]): x for x in d["variants"]}
for bench, lab, col, mk, dy in (("gemm-n8192-b512", "tile 512", ft.BLUE, "o", -0.15), ("gemm-n8192-b1024", "tile 1024", ft.CORAL, "^", 0.15)):
    e = [v[c, bench] for c, _ in rows]
    b.errorbar([x["med"] for x in e], [i + dy for i in range(len(rows))], xerr=[[x["med"] - x["lo"] for x in e], [x["hi"] - x["med"] for x in e]],
               fmt=mk, color=col, ms=4, elinewidth=0.9, capsize=1.8, label=lab, zorder=3)
b.axvline(1, color=ft.GRAY, lw=0.9, ls=(0, (3, 2)), zorder=1)
for i, (c, _) in enumerate(rows):
    b.text(1.40, i, v[c, "gemm-n8192-b512"]["sent"].replace("0GB", " GB"), ha="right", va="center", fontsize=8, color=ft.INK)
b.text(1.40, -0.75, "sent to GPU", ha="right", va="center", fontsize=8, color=ft.REF)
b.set_yticks(range(len(rows))); b.set_yticklabels([n for _, n in rows]); b.set_ylim(4.6, -1.1); b.set_xlim(0.6, 1.42)
b.set_xticks([0.6, 0.8, 1.0, 1.2]); b.set_xlabel("Rate relative to 8bd668a17")
b.grid(axis="y", visible=False); b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False)
b.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
a.text(-0.13, 1.06, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold"); b.text(-0.62, 1.06, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold")
fig.tight_layout(w_pad=1.0)
ft.save(fig, os.path.join(HERE, "fig_gpu_cause"))
