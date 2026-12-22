#!/bin/bash
# mkvenv.sh NAME [VAR=VALUE ...]: a fresh venv-NAME with python-parsec installed
# from the sdist in dist/, with the given environment for the build, then the
# build summary and build_info() of the result.
B=$HOME/py-parsec-deps/bump2; NAME=$1; shift
PY=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/python-3.11.9-zyhpao7nopttin6ukrn3jloxvjdcjzpk/bin/python3.11
SDIST=$(ls $B/dist/python_parsec-*.tar.gz | head -1); V=$B/venv-$NAME; LOG=$B/logs/install-$NAME.log
unset PYTHONPATH
cd /tmp
$PY -m venv --clear $V && $V/bin/pip install -q --upgrade pip >/dev/null || exit 1
t0=$(date +%s)
env "$@" CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-8} \
  $V/bin/pip install -v --no-cache-dir "python-parsec[test] @ file://$SDIST" > $LOG 2>&1
rc=$?
echo "== $NAME on $(hostname -s): install rc=$rc in $(( $(date +%s) - t0 ))s ($*)"
grep -E "py-parsec: (bundled PaRSEC features|no NVIDIA|building against)|Collecting (cmake|ninja)|SystemExit|py-parsec: .*(required|missing|cannot|not found)" $LOG | sed 's/^ *//' | cut -c1-200
[ $rc -eq 0 ] || { tail -25 $LOG; exit $rc; }
$V/bin/python -I -c "
import py_parsec
i = py_parsec.build_info()
print('build_info:', {k: i[k] for k in ('bundled', 'mpi', 'cuda', 'hip', 'level_zero', 'git_hash', 'git_date', 'version')})"
