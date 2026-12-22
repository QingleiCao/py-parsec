#!/bin/bash
# stress2.sh N VENV...: like stress.sh, but as the macOS CI runs it: shared memory without
# single-copy, oversubscription allowed, and both ranks squeezed onto one CPU.
N=$1; shift; source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PY_PARSEC_TEST_CORES=1 OMPI_MCA_btl_sm_single_copy_mechanism=none OMPI_MCA_btl_vader_single_copy_mechanism=none OMPI_MCA_rmaps_base_oversubscribe=yes
cd /tmp
for v in "$@"; do
  bad=0
  for i in $(seq $N); do
    out=$(timeout 180 taskset -c 0 mpiexec --bind-to none -n 2 $v/bin/python -m pytest -q -p no:cacheprovider $HOME/py-parsec/tests/test_redistribute.py 2>&1 | sed 's/\x1b\[[0-9;]*m//g')
    echo "$out" | grep -q "failed" && { bad=$((bad+1)); echo "$out" | grep -E "^FAILED" | sort -u | sed "s/^/  run $i: /" | head -4; }
  done
  echo "$(basename $(dirname $v))/$(basename $v): $bad of $N runs failed"
done
