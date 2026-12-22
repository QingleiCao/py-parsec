#!/usr/bin/env python3
"""Tables, macros and figure data of the cause study: make_cause.py RESULTS_CAUSE_DIR OUT_DIR"""
import collections, csv, glob, json, os, statistics as st, sys
R, OUT = sys.argv[1], sys.argv[2]
def q(v):
    s = sorted(v); return s[len(s) // 4], s[3 * len(s) // 4]
def gpu(*tags):
    r = collections.defaultdict(list)
    for t in tags:
        for x in csv.DictReader(open(f"{R}/gpu-{t}.csv")):
            if x["bench"].startswith("gemm") and x["rep"] == "1": continue   # warm-up pass
            r[x["bench"], x["commit"]].append(float(x["value"]))
    return r
sha = lambda c: r"\sha{%s}" % c
def pct(a, b):
    v = round(100 * (a / b - 1)); return f"${v:+d}\\,\\%$" if v else "$\\pm0\\,\\%$"
B = [("gemm-n8192-b512", "8192, 512"), ("gemm-n8192-b1024", "8192, 1024"), ("gemm-n16384-b2048", "16384, 2048")]
mac = {}
# 1. the pins on the V100
g = gpu("leconte-pilot", "leconte-final"); t = []
for b, name in B:
    base = st.median(g[b, "f81532dbe"]); row = [name]
    for c in ("f81532dbe", "bc057df44", "ac8e5900e"):
        v = g[b, c]; m = st.median(v); lo, hi = q(v)
        row.append(f"{m:.0f} [{lo:.0f}, {hi:.0f}]" + ("" if c == "f81532dbe" else f" {pct(m, base)}"))
        mac["NGPU"] = str(len(v))
    t.append(" & ".join(row) + r" \\")
    mac["GPU" + {"512": "S", "1024": "M", "2048": "L"}[name.split(", ")[1]]] = f"{abs(100 * (st.median(g[b, 'ac8e5900e']) / base - 1)):.0f}"
for k, n in (("noop1-us", "empty kernel, 1 tile ($\\mu$s)"), ("noop3-us", "empty kernel, 3 tiles ($\\mu$s)")):
    base = st.median(g[k, "f81532dbe"]); row = [n]
    for c in ("f81532dbe", "bc057df44", "ac8e5900e"):
        v = g[k, c]; m = st.median(v); lo, hi = q(v)
        row.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]" + ("" if c == "f81532dbe" else f" {pct(m, base)}"))
    t.append(" & ".join(row) + r" \\")
open(f"{OUT}/res_gpu_pins.tex", "w").write("\n".join(t) + "\n")
# 2. the experiment, all five builds interleaved
g = gpu("leconte-confirm"); s = open(f"{R}/gpu-stats-leconte-confirm.txt").read().split("=== ")[1:]
sent = {}
for part in s:
    head = part.splitlines()[0]; c, n = head.split(", ")
    if n.startswith("6"):
        sent[c] = next(l.split()[1] for l in part.splitlines() if l.split() and l.split()[0] == "1" and l.rstrip().endswith("-"))
V = [("8bd668a17", r"\sha{8bd668a17} (before)"), ("ac8e5900e", r"\sha{ac8e5900e}"), ("ac8-flushfix", r"\quad flush task keeps the version"),
     ("ac8-phfix", r"\quad placeholder keeps the version"), ("ac8-noopfix", r"\quad \textbf{both keep the version}")]
t, fig = [], {"variants": [], "sweep": []}
for c, name in V:
    row = [name, sent[c].replace("GB", "\\,GB")]
    for b, _ in B:
        base = st.median(g[b, "8bd668a17"]); m = st.median(g[b, c]); row.append(f"{m:.0f}" + ("" if c == "8bd668a17" else f" ({pct(m, base)})"))
        lo, hi = q(g[b, c]); fig["variants"].append(dict(commit=c, bench=b, med=m / base, lo=lo / base, hi=hi / base, sent=sent[c], n=len(g[b, c])))
    t.append(" & ".join(row) + r" \\")
open(f"{OUT}/res_gpu_variants.tex", "w").write("\n".join(t) + "\n")
g = gpu("leconte-bisect"); order = [l.split()[1] for l in open(f"{R}/commits.txt")]
for c in order:
    v = g.get(("gemm-n8192-b1024", c))
    if v: lo, hi = q(v); fig["sweep"].append(dict(commit=c, med=st.median(v), lo=lo, hi=hi, n=len(v)))
k = [x["commit"] for x in fig["sweep"]].index("5bc39764e")
mac["SWEEPBEFORE"] = f"{st.median(x['med'] for x in fig['sweep'][:k]):.0f}"; mac["SWEEPAFTER"] = f"{st.median(x['med'] for x in fig['sweep'][k:]):.0f}"
mac["SWEEPN"] = str(len(fig["sweep"]))
json.dump(fig, open(f"{OUT}/cause_fig.json", "w"), indent=1)
# 3. the CPU cost, default window
r = collections.defaultdict(lambda: collections.defaultdict(float))
for f in glob.glob(f"{R}/compare-barriers-*.csv"):
    run = collections.Counter()
    for x in csv.DictReader(open(f)):
        if x["window"] != "8000": continue
        key = (x["commit"], x["mode"])
        if x["phase"] == "insert": run[key] += 1
        for w in ("ns", "instr", "locks"):
            r[key, x["phase"], w][f, run[key]] = float(x[w]); r[key, "total", w][f, run[key]] += float(x[w])
M = lambda c, m, p, w: st.median(r[(c, m), p, w].values())
t = []
for c, name in (("f81532dbe", r"\sha{f81532dbe} (baseline)"), ("bc057df44", r"\sha{bc057df44}"), ("2fb677a24", r"\sha{2fb677a24} (before \upr{929})"),
                ("8f9f63640", r"\sha{8f9f63640} (\upr{929})"), ("ac8e5900e", r"\sha{ac8e5900e}"), ("bc0-light", r"\sha{bc057df44}, light barriers"), ("ac8-light", r"\sha{ac8e5900e}, light barriers")):
    row = [name]
    for m in ("c-1tile", "c-3tiles"):
        row += [f"{M(c, m, 'insert', 'ns'):.0f}", f"{M(c, m, 'flush', 'ns'):.0f}", f"{M(c, m, 'total', 'ns'):.0f}", f"{M(c, m, 'total', 'instr'):.0f}", f"{M(c, m, 'total', 'locks'):.0f}"]
    t.append(" & ".join(row) + r" \\" + (r" \midrule" if c == "ac8e5900e" else ""))
open(f"{OUT}/res_cpu_cause.tex", "w").write("\n".join(t) + "\n")
for m, s in (("c-1tile", "ONE"), ("c-3tiles", "THREE")):
    T = lambda c, w="ns": M(c, m, "total", w)
    mac["LOSS" + s] = f"{T('ac8e5900e') - T('bc057df44'):.0f}"; mac["STEP" + s] = f"{T('8f9f63640') - T('2fb677a24'):.0f}"
    mac["REMEDY" + s] = f"{T('ac8e5900e') - T('ac8-light'):.0f}"
    mac["FENCEOLD" + s] = f"{T('bc057df44', 'locks') - T('bc0-light', 'locks'):.0f}"; mac["FENCENEW" + s] = f"{T('ac8e5900e', 'locks') - T('ac8-light', 'locks'):.0f}"
    mac["INSUP" + s] = f"{100 * (M('ac8e5900e', m, 'insert', 'ns') / M('f81532dbe', m, 'insert', 'ns') - 1):.1f}"
    mac["TOTDOWN" + s] = f"{100 * (1 - T('ac8e5900e') / T('f81532dbe')):.1f}"
    mac["INSTRUP" + s] = f"{100 * (T('ac8-light', 'instr') / T('bc0-light', 'instr') - 1):.0f}"
    mac["REST" + s] = f"{T('ac8-light') - T('bc0-light'):.0f}"
    mac["NCPU"] = str(len(r[("ac8e5900e", m), "total", "ns"]))
open(f"{OUT}/res_cause_macros.tex", "w").write("".join("\\newcommand{\\%s}{%s}\n" % kv for kv in mac.items()))
# 4. commits that move the per-task cost, phases separated
t, cur = {}, None
for l in open(f"{R}/attrib.txt"):
    if l.startswith("=="): cur = "1" if "1tile" in l else "3"; continue
    p = l.split(); t.setdefault(p[0], {})[cur] = (int(float(p[2])), float(p[4]), int(float(p[6])))
f = lambda x: f"${x[0]:+d}$ & ${x[1]:+.0f}$ & ${x[2]:+d}$".replace("$+0$", "0").replace("$-0$", "0") if x else r"\multicolumn{3}{c}{below the cut}"
NAME = {"b5a25874f": r"\upr{873}: buffers freed after their last reader", "3f8efde62": r"\upr{824}: \texttt{PARSEC\_ATOMIC\_WRITE}", "c035f0960": r"\upr{885}: lost and late receive buffers", "dc18bdbbe": r"\upr{857}: insertion counted per stream",
        "18e2ed68e": r"\upr{856}: task counts batched", "9ae52c665": r"\upr{895}: successors served from the copy written", "0d7484c5f": r"\upr{890}: cheaper copy release", "eea0a7fce": r"\upr{914}: successors of a reader", "b0dd8d711": r"\upr{902}: GPU memory pressure",
        "8f9f63640": r"\textbf{\upr{929}: weakly ordered CPUs}", "505a63120": r"\upr{936}: late flush"}
open(f"{OUT}/res_attrib.tex", "w").write("\n".join(f"\\sha{{{c}}} & {NAME[c]} & {f(t[c].get('1'))} & {f(t[c].get('3'))} \\\\" for c in order if c in t and c in NAME) + "\n")
print(open(f"{OUT}/res_cause_macros.tex").read())
for x in ("res_gpu_pins", "res_gpu_variants", "res_cpu_cause", "res_attrib"): print("--", x); print(open(f"{OUT}/{x}.tex").read())
