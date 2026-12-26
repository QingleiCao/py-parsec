# Technical report for QingleiCao/py-parsec#6

Bundle PaRSEC `master` `1dac47eea` (5.0), register matrix storage with the GPUs, fix a crash after `release()`.

- **Report:** [`py-parsec-pr6-technical-report.pdf`](py-parsec-pr6-technical-report.pdf), final version, 2026-12-26. It replaces the version of 2026-12-24, which did not have the known problem with chains of GPU tasks, and revisions 1 to 5 and a version for `e09d666` (PaRSEC 5.0.2612), which covered earlier states of the PR and are in this branch's history. Its data (`pr6-data.csv`) and test programs are attached to the PDF.
- **Evaluated:** branch `bump-parsec`, `2283156` (bundles PaRSEC `master` `1dac47eea`, 2026-12-24); the merged head `fa5c0dc` differs only in the README and the changelog. **Baseline:** `main` `77bdd26` (py-parsec 0.2.0, bundles PaRSEC `f81532dbe`).

## Contents of the earlier revisions

Everything below except the PDF belongs to revision 5 (head `4b5c56a`, PaRSEC `ac8e5900e`).


- `report/`: LaTeX sources (`main.tex`, `body.tex`, `meta.tex`), `make_results.py` (tables and macros from `results/perf/summary.json`), generated `res_*.tex` and `perf_rows.json`. Shared preamble in `common/`. Build with `tectonic -X compile main.tex` from `report/`.
- `figures/`: `fig_perf.py` (Figure 1, reads `report/perf_rows.json`), with the style (`paper.mplstyle`) and helpers (`figtools.py`) it uses.
- `scripts/`: the bundled builds and tests (`mkvenv.sh`, `build-all.sh`, `single.sh`, `multi.sh`, `hipcheck.sh`), the Linux attempts to reproduce the macOS failure (`stress.sh`, `stress2.sh`, `clang-try.sh`, `mpich-try.sh`), the benchmark (`build-parsec.sh`, `build-venvs.sh`, `bench.py`, `analyze.py`), and the macOS bisection workflow (`bisect-macos.yml`, run from the scratch branch `bisect-macos-mpi`).
- `results/tests/`: build logs and test summaries per node; `console-results.txt` holds the results that were only printed.
- `results/perf/`: `raw.jsonl` (one record per benchmark run, with the CPU time other processes used), `summary.json` and `summary.txt` (medians, ranges, ratios, quiet-run comparison), `progress.txt`.
- `scripts/cause/` and `results/cause/`: the study of the slowdowns: per-commit builds and hardware counters (`phase3.c`, `measure.sh`, `phase3-*.csv`), the comparison with lighter barriers (`compare.sh`, `compare-barriers-*.csv`), the GPU benchmark, result checks and transfer counts (`gpu-*.sh`, `gpu-*.csv`, `gpu-check-*.txt`, `gpu-stats-*.txt`), and the experimental PaRSEC changes (`patches/`; not proposed fixes). The scripts expect the study's directory layout (`~/py-parsec-deps/perf-cause`).
- `results/spack/`: the Spack environment and install log against `ac8e5900e`.
- `results/ci/`: the logs of the failing macOS-with-MPI CI jobs, the CI runs cited (`runs.txt`), and the bisection with its cause (`bisect.txt`).

To rebuild the report after a data change: `python3 scripts/analyze.py results/perf f81532dbe`, `python3 report/make_results.py results/perf/summary.json report`, `python3 figures/fig_perf.py`; for the cause study `python3 report/make_cause.py results/cause report`, `python3 figures/fig_gpu_cause.py`; then compile `report/main.tex`.
