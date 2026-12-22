# Technical report for QingleiCao/py-parsec#6

Bundle PaRSEC master `ac8e5900e`: CUDA 12.8/12.9 with GCC 14, GPUs without MPI.

- **Report:** [`py-parsec-pr6-technical-report.pdf`](py-parsec-pr6-technical-report.pdf), revision 1, 2026-12-22.
- **Evaluated:** branch `bump-parsec`, head `fcae451` (bundles PaRSEC `ac8e5900e`). **Baseline:** `main` `77bdd26` (py-parsec 0.2.0, bundles PaRSEC `f81532dbe`).

## Contents

- `report/`: LaTeX sources (`main.tex`, `body.tex`, `meta.tex`), `make_results.py` (tables and macros from `results/perf/summary.json`), generated `res_*.tex` and `perf_rows.json`. Shared preamble in `common/`. Build with `tectonic -X compile main.tex` from `report/`.
- `figures/`: `fig_perf.py` (Figure 1, reads `report/perf_rows.json`), with the style (`paper.mplstyle`) and helpers (`figtools.py`) it uses.
- `scripts/`: the bundled builds and tests (`mkvenv.sh`, `build-all.sh`, `single.sh`, `multi.sh`, `hipcheck.sh`), the Linux attempts to reproduce the macOS failure (`stress.sh`, `stress2.sh`, `clang-try.sh`, `mpich-try.sh`), and the benchmark (`build-parsec.sh`, `build-venvs.sh`, `bench.py`, `analyze.py`).
- `results/tests/`: build logs and test summaries per node; `console-results.txt` holds the results that were only printed.
- `results/perf/`: `raw.jsonl` (one record per benchmark run, with the CPU time other processes used), `summary.json` and `summary.txt` (medians, ranges, ratios, quiet-run comparison), `progress.txt`.
- `results/spack/`: the Spack environment and install log against `ac8e5900e`.
- `results/ci/`: the log of the failing macOS-with-MPI CI job.

To rebuild the report after a data change: `python3 scripts/analyze.py results/perf f81532dbe`, `python3 report/make_results.py results/perf/summary.json report`, `python3 figures/fig_perf.py`, then compile `report/main.tex`.
