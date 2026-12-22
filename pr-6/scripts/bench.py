#!/usr/bin/env python3
"""Compare py-parsec built against several PaRSEC commits on one node.

Each round runs every benchmark for every build, in an order rotated from round to
round, so that a slow period of the node does not fall on one build only. Every run
records the CPU time other processes used meanwhile: the node's busy time from
/proc/stat minus the run's own CPU time (its process tree, from rusage). A run where
the others used more than one CPU on average is retried once, and marked if it stays
noisy. Commands run without SLURM_/PMIX_/PMI_ variables: inside a Slurm step only the
first MPI program started without mpiexec gets through (see the slurm-step memory).

Usage: bench.py OUTDIR ROUNDS COMMIT...   (builds in ~/py-parsec-deps/perf)
"""
import json
import os
import re
import resource
import subprocess
import sys
import time

P = os.path.expanduser("~/py-parsec-deps/perf")
SRC = os.path.expanduser("~/py-parsec")
HZ = os.sysconf("SC_CLK_TCK")
TASKS = "200000"

ENV = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PMIX_", "PMI_"))}
ENV.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
ENV.pop("PYTHONPATH", None)


def benchmarks(commit):
    py = f"{P}/venv-{commit}/bin/python"
    ovh = [py, f"{SRC}/benchmarks/overhead.py", "--tasks", TASKS, "--repeat", "3"]
    gemm = [f"{SRC}/examples/dtd_gemm.py", "-M", "4096", "--runs", "3"]
    mpi = ["mpiexec", "-n", "4", "--map-by", "slot:PE=4", "--bind-to", "core"]
    yield "ovh-1core", ovh + ["--cores", "1"]
    yield "ovh-1core-batch", ovh + ["--cores", "1", "--batch"]
    yield "ovh-8cores-pybody", ovh + ["--cores", "8", "--cases", "py-body"]
    yield "ovh-8cores-pybody-batch", ovh + ["--cores", "8", "--cases", "py-body", "--batch"]
    for case in ("c-1tile", "c-3tiles", "c-values"):
        yield f"c-{case}", [f"{P}/c_overhead-{commit}", "1", TASKS, case]
    for tile in ("256", "128"):
        yield f"gemm-1x16-b{tile}", [py] + gemm + ["-b", tile, "-c", "16"]
        yield f"gemm-4x4-b{tile}", mpi + [py] + gemm + ["-b", tile, "-c", "4"]


def parse(name, out):
    """The numbers of one run: {metric: value}."""
    m = {}
    if name.startswith(("ovh", "c-")):
        for case, ins, tot in re.findall(r"cores=\s*\d+ (\S+)\s+insert\s+([\d.]+) us/task\s+"
                                         r"insert\+complete\s+([\d.]+) us/task", out):
            m[f"{case}.insert_us"] = float(ins)
            m[f"{case}.total_us"] = float(tot)
    else:
        g = [float(x) for x in re.findall(r"gflops=([\d.]+)", out)]
        if g:
            m["gflops_best"] = max(g)
            m["gflops_runs"] = g
    return m


def busy_jiffies():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    # user nice system idle iowait irq softirq steal: busy = all but idle and iowait
    return v[0] + v[1] + v[2] + v[5] + v[6] + v[7]


def run(cmd):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    b0, t0 = busy_jiffies(), time.monotonic()
    p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=900, cwd="/tmp")
    wall = time.monotonic() - t0
    busy = (busy_jiffies() - b0) / HZ
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    own = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return p.returncode, p.stdout + p.stderr, wall, max(0.0, busy - own) / wall, own


def main():
    out_dir, rounds, commits = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    os.makedirs(out_dir, exist_ok=True)
    raw = open(os.path.join(out_dir, "raw.jsonl"), "a")
    for rnd in range(rounds):
        order = commits[rnd % len(commits):] + commits[:rnd % len(commits)]
        for commit in order:
            for name, cmd in benchmarks(commit):
                for attempt in (1, 2):
                    rc, out, wall, others, own = run(cmd)
                    if rc != 0 or others <= 1.0:
                        break
                rec = dict(round=rnd, commit=commit, bench=name, rc=rc, wall_s=round(wall, 3),
                           others_cpus=round(others, 3), own_cpu_s=round(own, 3),
                           attempts=attempt, noisy=others > 1.0, metrics=parse(name, out),
                           time=time.strftime("%Y-%m-%dT%H:%M:%S"))
                if rc != 0 or not rec["metrics"]:
                    rec["output_tail"] = out[-2000:]
                raw.write(json.dumps(rec) + "\n")
                raw.flush()
                print(f"round {rnd} {commit} {name}: rc={rc} wall={wall:.1f}s others={others:.2f} "
                      f"{rec['metrics'] if name.startswith('gemm') else ''}", flush=True)


if __name__ == "__main__":
    main()
