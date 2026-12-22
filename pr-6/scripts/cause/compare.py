import csv, glob, os, statistics as st, sys, collections
D = os.path.expanduser("~/py-parsec-deps/perf-cause/results/"); tag = sys.argv[1]
r = collections.defaultdict(lambda: collections.defaultdict(float)); order = []
for f in sorted(glob.glob(D + f"compare-{tag}-*.csv")):
    run = collections.Counter()
    for x in csv.DictReader(open(f)):
        k = (x["commit"], x["window"], x["mode"]); 
        if x["commit"] not in order: order.append(x["commit"])
        if x["phase"] == "insert": run[k] += 1
        for q in ("ns", "instr", "cycles", "locks"):
            r[(k, x["phase"], q)][(f, run[k])] = float(x[q]); r[(k, "total", q)][(f, run[k])] += float(x[q])
for w, wn in (("8000", "default window"), ("100000000", "no window")):
    for m in ("c-1tile", "c-3tiles"):
        print(f"== {wn}, {m}: medians per task; % vs f81532dbe")
        for ph in (("insert", "flush", "total") if w == "8000" else ("insert", "execute", "flush", "total")):
            base = st.median(r[((order[0], w, m), ph, "ns")].values())
            for c in order:
                g = lambda q: list(r[((c, w, m), ph, q)].values())
                v = g("ns"); print(f"  {ph:8s} {c:10s} n={len(v)} ns={st.median(v):8.1f} ({100*(st.median(v)/base-1):+5.1f}%) [{min(v):.0f},{max(v):.0f}] instr={st.median(g('instr')):7.0f} ucycles={st.median(g('cycles')):7.0f} locks={st.median(g('locks')):6.1f}")
