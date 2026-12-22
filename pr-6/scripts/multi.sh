#!/bin/bash
# Inside salloc over guyot and serotonin: pytest on 2 and 4 ranks and the examples, per venv.
B=$HOME/py-parsec-deps/bump2; T=$HOME/py-parsec/tests; X=$HOME/py-parsec/examples
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
export PARSEC_MCA_device_cuda_memory_use=20 CUDA_VISIBLE_DEVICES=6
MPI="mpiexec --bind-to none -x PARSEC_MCA_device_cuda_memory_use -x CUDA_VISIBLE_DEVICES -x PY_PARSEC_TEST_CORES -x OPENBLAS_NUM_THREADS"
cd /tmp
for v in "$@"; do
  P=$B/venv-$v/bin/python
  for spec in "2 1 guyot:1,serotonin:1" "2 3 guyot:1,serotonin:1" "4 1 guyot:2,serotonin:2"; do
    set -- $spec
    out=$(PY_PARSEC_TEST_CORES=$2 timeout 300 $MPI -n $1 --host $3 $P -m pytest -q -p no:cacheprovider $T 2>&1 | sed 's/\x1b\[[0-9;]*m//g'); rc=$?
    echo "$out" > $B/logs/multi-$v-n$1-c$2.log
    echo "multi $v n=$1 cores=$2 rc=$rc | $(echo "$out" | grep -oE '[0-9]+ passed(, [0-9]+ skipped)?' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  done
  for ex in "dtd_gemm.py -M 1500 -b 128 -c 3 --runs 2 -P 2 --check" "redistribute.py"; do
    out=$(timeout 300 $MPI -n 4 --host guyot:2,serotonin:2 $P $X/$ex 2>&1); rc=$?
    echo "$out" > "$B/logs/example-$v-$(echo $ex | cut -d' ' -f1).log"
    echo "example $v n=4 $(echo $ex | cut -d' ' -f1) rc=$rc PASSED=$(echo "$out" | grep -c PASSED)/4"
  done
done
