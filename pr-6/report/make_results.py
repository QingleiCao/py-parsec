#!/usr/bin/env python3
"""Tables and macros of the PR #6 report from the benchmark summary.

Speed relative to the baseline: for a time, baseline median / median; for GFlop/s,
median / baseline median; above 1 is faster. The range is that ratio computed from the
fastest and slowest round of the build against the baseline's median.

Usage: make_results.py SUMMARY_JSON OUT_DIR
"""
import json
import os
import sys

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
BASE, PREV, NEW = "f81532dbe", "bc057df44", "ac8e5900e"

# (group, label, metric key); times end in _us, throughput is gflops_best
ROWS = [
    ("Insertion, 1 core", "C, 1 tile", "c-c-1tile:c-1tile.insert_us"),
    ("Insertion, 1 core", "C, 3 tiles", "c-c-3tiles:c-3tiles.insert_us"),
    ("Insertion, 1 core", "insert\\_task, 1 tile", "ovh-1core:c-1tile.insert_us"),
    ("Insertion, 1 core", "insert\\_task, 3 tiles", "ovh-1core:c-3tiles.insert_us"),
    ("Insertion, 1 core", "insert\\_task, Python body", "ovh-1core:py-body.insert_us"),
    ("Insertion, 1 core", "insert\\_tasks, 1 tile", "ovh-1core-batch:c-1tile.insert_us"),
    ("Insert + complete, 1 core", "C, 1 tile", "c-c-1tile:c-1tile.total_us"),
    ("Insert + complete, 1 core", "C, 3 tiles", "c-c-3tiles:c-3tiles.total_us"),
    ("Insert + complete, 1 core", "insert\\_task, 1 tile", "ovh-1core:c-1tile.total_us"),
    ("Insert + complete, 1 core", "insert\\_task, 3 tiles", "ovh-1core:c-3tiles.total_us"),
    ("Insert + complete, 1 core", "insert\\_task, Python body", "ovh-1core:py-body.total_us"),
    ("Insert + complete, 1 core", "insert\\_tasks, 1 tile", "ovh-1core-batch:c-1tile.total_us"),
    ("Python body, 8 workers", "insert\\_task", "ovh-8cores-pybody:py-body.total_us"),
    ("Python body, 8 workers", "insert\\_tasks", "ovh-8cores-pybody-batch:py-body.total_us"),
    ("GEMM 4096, GFlop/s", "1 rank $\\times$ 16, tile 256", "gemm-1x16-b256:gflops_best"),
    ("GEMM 4096, GFlop/s", "1 rank $\\times$ 16, tile 128", "gemm-1x16-b128:gflops_best"),
    ("GEMM 4096, GFlop/s", "4 ranks $\\times$ 4, tile 256", "gemm-4x4-b256:gflops_best"),
    ("GEMM 4096, GFlop/s", "4 ranks $\\times$ 4, tile 128", "gemm-4x4-b128:gflops_best"),
]


def speed(metric, commit, sel="all"):
    m = S[sel][metric]
    b, c = m[BASE]["median"], m[commit]
    if metric.endswith("_us"):
        return b / c["median"], b / c["max"], b / c["min"]
    return c["median"] / b, c["min"] / b, c["max"] / b


rows = []
for group, label, metric in ROWS:
    m = S["all"][metric]
    unit = "us" if metric.endswith("_us") else "GFlop/s"
    r = dict(group=group, label=label, metric=metric, unit=unit,
             base=m[BASE]["median"], prev=m[PREV]["median"], new=m[NEW]["median"],
             n=min(m[c]["n"] for c in (BASE, PREV, NEW)))
    for name, c in (("prev", PREV), ("new", NEW)):
        r[f"{name}_speed"], r[f"{name}_lo"], r[f"{name}_hi"] = speed(metric, c)
        q = S["quiet"].get(metric, {})
        r[f"{name}_quiet_speed"] = (speed(metric, c, "quiet")[0]
                                    if BASE in q and c in q else None)
    rows.append(r)
json.dump(rows, open(os.path.join(OUT, "perf_rows.json"), "w"), indent=1)

with open(os.path.join(OUT, "res_perf_table.tex"), "w") as f:
    f.write("\\begin{tabular}{llrrrrr}\n\\toprule\n")
    f.write("& & \\multicolumn{3}{c}{median} & \\multicolumn{2}{c}{speed vs.\\ \\sha{" + BASE + "}} \\\\\n")
    f.write("\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n")
    f.write(f"Measure & & \\sha{{{BASE}}} & \\sha{{{PREV}}} & \\sha{{{NEW}}} & \\sha{{{PREV}}} & \\sha{{{NEW}}} \\\\\n\\midrule\n")
    last = None
    for r in rows:
        if r["group"] != last:
            if last is not None:
                f.write("\\addlinespace\n")
            unit = "\\textmu s per task" if r["unit"] == "us" else "GFlop/s"
            f.write(f"\\multicolumn{{7}}{{l}}{{\\emph{{{r['group'].replace(', GFlop/s', '')}}} ({unit})}} \\\\\n")
            last = r["group"]
        fmt = "{:.2f}" if r["unit"] == "us" else "{:.0f}"
        f.write(f"& {r['label']} & {fmt.format(r['base'])} & {fmt.format(r['prev'])} & {fmt.format(r['new'])} "
                f"& {r['prev_speed']:.3f} & {r['new_speed']:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

def time_ratios(prefixes, key):
    """time per task of the build over the baseline's, for the rows of these groups"""
    return [1 / r[key] for r in rows if r["group"].startswith(prefixes)]


ins_n, ins_p = time_ratios(("Insertion",), "new_speed"), time_ratios(("Insertion",), "prev_speed")
tot_n, tot_p = time_ratios(("Insert +",), "new_speed"), time_ratios(("Insert +",), "prev_speed")
w8 = time_ratios(("Python body",), "new_speed")
gem = [r["new_speed"] for r in rows if r["group"].startswith("GEMM")]
more = lambda t: (t - 1) * 100     # % more time per task
less = lambda t: (1 - t) * 100     # % less time per task
with open(os.path.join(OUT, "res_macros.tex"), "w") as f:
    f.write(f"\\newcommand{{\\NROUNDS}}{{{S['rounds']}}}\n")
    f.write(f"\\newcommand{{\\NRECORDS}}{{{S['n_records']}}}\n")
    f.write(f"\\newcommand{{\\NNOISY}}{{{S['noisy_records']}}}\n")
    f.write(f"\\newcommand{{\\QUIETCPU}}{{{S['quiet_threshold']:g}}}\n")
    f.write(f"\\newcommand{{\\INSMIN}}{{{more(min(ins_n)):.1f}}}\n\\newcommand{{\\INSMAX}}{{{more(max(ins_n)):.1f}}}\n")
    f.write(f"\\newcommand{{\\PINSMIN}}{{{more(min(ins_p)):.1f}}}\n\\newcommand{{\\PINSMAX}}{{{more(max(ins_p)):.1f}}}\n")
    f.write(f"\\newcommand{{\\TOTMIN}}{{{less(max(tot_n)):.1f}}}\n\\newcommand{{\\TOTMAX}}{{{less(min(tot_n)):.1f}}}\n")
    f.write(f"\\newcommand{{\\PTOTMIN}}{{{less(max(tot_p)):.1f}}}\n\\newcommand{{\\PTOTMAX}}{{{less(min(tot_p)):.1f}}}\n")
    f.write(f"\\newcommand{{\\WMIN}}{{{less(max(w8)):.1f}}}\n\\newcommand{{\\WMAX}}{{{less(min(w8)):.1f}}}\n")
    f.write(f"\\newcommand{{\\GEMMMIN}}{{{(min(gem) - 1) * 100:.1f}}}\n\\newcommand{{\\GEMMMAX}}{{{(max(gem) - 1) * 100:.1f}}}\n")
print(open(os.path.join(OUT, "res_macros.tex")).read())
