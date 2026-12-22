#!/bin/bash
# The new pin built and run with MPICH 5.0.1 instead of Open MPI: redistribution tests on 2 ranks.
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
export PATH=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/mpich-5.0.1-52kg7cwvn6yrz2tql27donz5n664iyc4/bin:$PATH MPI_HOME=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/mpich-5.0.1-52kg7cwvn6yrz2tql27donz5n664iyc4
/home/qcao3/py-parsec-deps/bump2/run/mkvenv.sh mpich PY_PARSEC_CUDA=off PY_PARSEC_HIP=off PATH=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/mpich-5.0.1-52kg7cwvn6yrz2tql27donz5n664iyc4/bin:$PATH MPI_HOME=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/mpich-5.0.1-52kg7cwvn6yrz2tql27donz5n664iyc4
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; export PATH=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/mpich-5.0.1-52kg7cwvn6yrz2tql27donz5n664iyc4/bin:$PATH
for x in $(compgen -e | grep -E '^(OMPI|PRTE|PMIX)_'); do unset $x; done
export PY_PARSEC_TEST_CORES=1; cd /tmp; bad=0
for i in $(seq 10); do
  out=$(timeout 180 /apps/spacks/2026-06-09/opt/spack/linux-x86_64/mpich-5.0.1-52kg7cwvn6yrz2tql27donz5n664iyc4/bin/mpiexec -n 2 /home/qcao3/py-parsec-deps/bump2/venv-mpich/bin/python -m pytest -q -p no:cacheprovider $HOME/py-parsec/tests/test_redistribute.py 2>&1 | sed 's/\x1b\[[0-9;]*m//g')
  echo "$out" | grep -qE "[0-9]+ passed" || echo "  run $i: no summary: $(echo "$out" | tail -2 | tr '\n' ' ' | cut -c1-200)"
  echo "$out" | grep -q "failed" && { bad=$((bad+1)); echo "$out" | grep -E "^FAILED" | sort -u | sed "s/^/  run $i: /" | head -4; }
done
echo "venv-mpich: $bad of 10 runs failed; libmpi: $(ldd /home/qcao3/py-parsec-deps/bump2/venv-mpich/lib/python3.11/site-packages/py_parsec/_parsec/lib/libparsec.so.4 | grep -o 'mpich[^ ]*libmpi[^ ]*' | head -1)"
