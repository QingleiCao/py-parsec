#!/bin/bash
# stress.sh N VENV...: test_redistribute.py on 2 ranks of this node (shared memory), N times per venv.
N=$1; shift; source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PY_PARSEC_TEST_CORES=1 PARSEC_MCA_device_cuda_enabled=0
cd /tmp
for v in "$@"; do
  bad=0
  for i in $(seq $N); do
    out=$(timeout 120 mpiexec --bind-to none -n 2 $v/bin/python -m pytest -q -p no:cacheprovider $HOME/py-parsec/tests/test_redistribute.py 2>&1 | sed 's/\x1b\[[0-9;]*m//g')
    echo "$out" | grep -q "failed" && { bad=$((bad+1)); echo "$out" | grep -E "^FAILED" | sort -u | sed "s/^/  run $i: /" | head -4; }
  done
  echo "$(basename $(dirname $v))/$(basename $v): $bad of $N runs failed"
done
