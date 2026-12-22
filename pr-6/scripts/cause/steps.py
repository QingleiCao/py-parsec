#!/usr/bin/env python3
"""steps.py: per-commit medians of phase3 over all nodes and rounds, and the commits where a
counter steps. Instructions and locked instructions are nearly noise-free; ns are not."""
import collections, csv, glob, os, statistics as st, sys
D = os.path.expanduser("~/py-parsec-deps/perf-cause/")
order = [l.split()[1] for l in open(D + "run/commits.txt")]
subj = {}
import subprocess
for l in subprocess.run(["git", "-C", os.path.expanduser("~/parsec_lei"), "log", "--first-parent", "--abbrev=9",
                         "--format=%h %cs %s", "f81532dbe^..e444c7805"], capture_output=True, text=True).stdout.splitlines():
    h, d, s = l.split(" ", 2); subj[h] = f"{d} {s[:70]}"
rows = collections.defaultdict(list)
for f in glob.glob(D + "results/phase3-*.csv"):
    for r in csv.DictReader(open(f)):
        try: rows[(r["window"], r["mode"], r["phase"], r["commit"])].append({k: float(r[k]) for k in ("ns", "instr", "cycles", "kcycles", "locks", "l1miss", "l3miss", "faults", "scale")})
        except (TypeError, ValueError): pass
def med(w, m, p, c, k):
    v = [r[k] for r in rows.get((w, m, p, c), [])]
    return st.median(v) if v else float("nan")
if __name__ == "__main__":
    win = {"8000": "default window", "100000000": "no window"}
    for w in ("100000000", "8000"):
        for m in ("c-1tile", "c-3tiles"):
            for p in ("insert", "execute", "flush"):
                print(f"\n== {win[w]}, {m}, {p}")
                for c in ("f81532dbe", "bc057df44", "ac8e5900e", "e444c7805"):
                    n = len(rows.get((w, m, p, c), []))
                    print(f"  {c} n={n} " + " ".join(f"{k}={med(w, m, p, c, k):.1f}" if k != "locks" else f"{k}={med(w, m, p, c, k):.2f}" for k in ("ns", "instr", "cycles", "kcycles", "locks", "l1miss", "l3miss")))
                prev = None
                for c in order:
                    i, l, cy = (med(w, m, p, c, k) for k in ("instr", "locks", "cycles"))
                    if prev and i == i and (abs(i - prev[0]) > max(12, .012 * prev[0]) or abs(l - prev[1]) > .4):
                        print(f"    {c} instr {i - prev[0]:+7.0f}  locks {l - prev[1]:+5.2f}  cycles {cy - prev[2]:+6.0f}   {subj.get(c, '')}")
                    if i == i: prev = (i, l, cy)
