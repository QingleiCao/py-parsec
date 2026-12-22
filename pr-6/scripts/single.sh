#!/bin/bash
# single.sh DEVTYPE VENV...: on this node, for each venv, the GPU device count PaRSEC sees and
# the tests on one process. DEVTYPE is DEV_CUDA, DEV_HIP or none.
B=$HOME/py-parsec-deps/bump2; T=$HOME/py-parsec/tests; D=$1; shift
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
export PARSEC_MCA_device_cuda_memory_use=20 PARSEC_MCA_device_hip_memory_use=20
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)_' | grep -v PRTE_MCA_oob); do unset $x; done
cd /tmp
for v in "$@"; do
  P=$B/venv-$v/bin/python
  dev=$( [ $D = none ] && echo "-" || $P -c "import py_parsec as p
with p.Context(nb_cores=1) as c: print(c.nb_devices(p.$D))" 2>&1 | tail -1)
  out=$(timeout 300 $P -m pytest -q -p no:cacheprovider $T 2>&1 | sed 's/\x1b\[[0-9;]*m//g'); rc=$?
  echo "$out" > $B/logs/single-$v-$(hostname -s).log
  echo "single $v $(hostname -s) $D devices=$dev rc=$rc | $(echo "$out" | tail -1)"
done
