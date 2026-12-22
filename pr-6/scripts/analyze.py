#!/usr/bin/env python3
"""Summarise bench.py results: per metric and PaRSEC commit, median, min and max over the
rounds, and the median's ratio to the baseline commit; then the same with quiet runs only
(others_cpus <= QUIET). Writes summary.json and summary.txt next to raw.jsonl.

Usage: analyze.py RESULTS_DIR BASELINE_COMMIT [QUIET]
"""
import collections
import json
import os
import statistics
import sys

d, base = sys.argv[1], sys.argv[2]
quiet = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
rows = [json.loads(l) for l in open(os.path.join(d, "raw.jsonl"))]
bad = [r for r in rows if r["rc"] != 0 or not r["metrics"]]


def collect(keep):
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["rc"] != 0 or not keep(r):
            continue
        for k, v in r["metrics"].items():
            if isinstance(v, (int, float)):
                vals[f"{r['bench']}:{k}"][r["commit"]].append(v)
    out = {}
    for metric, per in vals.items():
        out[metric] = {}
        for c, v in per.items():
            out[metric][c] = dict(n=len(v), median=statistics.median(v), min=min(v), max=max(v))
        if base in per:
            b = out[metric][base]["median"]
            for c in per:
                out[metric][c]["ratio"] = out[metric][c]["median"] / b
    return out


all_runs = collect(lambda r: True)
quiet_runs = collect(lambda r: r["others_cpus"] <= quiet)
commits = sorted({r["commit"] for r in rows}, key=lambda c: (c != base, c))
summary = dict(baseline=base, quiet_threshold=quiet, n_records=len(rows), failed_records=len(bad),
               noisy_records=sum(r["noisy"] for r in rows),
               others_cpus_median=statistics.median(r["others_cpus"] for r in rows),
               rounds=1 + max(r["round"] for r in rows), commits=commits,
               all=all_runs, quiet=quiet_runs)
json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
with open(os.path.join(d, "summary.txt"), "w") as f:
    f.write(f"records {len(rows)}, failed {len(bad)}, noisy {summary['noisy_records']}, "
            f"rounds {summary['rounds']}, median others_cpus {summary['others_cpus_median']:.2f}\n")
    for metric in sorted(all_runs):
        cells = []
        for c in commits:
            a = all_runs[metric].get(c)
            q = quiet_runs.get(metric, {}).get(c)
            if a:
                cells.append(f"{c[:9]} {a['median']:8.2f} [{a['min']:.2f},{a['max']:.2f}] x{a.get('ratio', float('nan')):.3f}"
                             f" (quiet n={q['n'] if q else 0} x{q.get('ratio', float('nan')) if q else float('nan'):.3f})")
        f.write(f"{metric:44s} " + " | ".join(cells) + "\n")
print(open(os.path.join(d, "summary.txt")).read())
