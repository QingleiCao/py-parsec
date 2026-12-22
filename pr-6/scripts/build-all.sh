#!/bin/bash
# Runs on guyot (srun): the five variants in parallel, 8 build threads each.
M=/home/qcao3/py-parsec-deps/bump2/run/mkvenv.sh; S=/home/qcao3/py-parsec-deps/bump2/run/summary-build.txt; : > $S
$M auto >> $S 2>&1 &
$M nompi-cuda PY_PARSEC_MPI=off >> $S 2>&1 &
$M gcc14-cuda129 CC=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/gcc-14.2.0-a6tul5bpvbeiyag3w4vvx37c2adtzlay/bin/gcc PATH=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/cuda-12.9.1-qrllivwitc7ddpxjx62avdk2tw3nwwaw/bin:$PATH CUDAToolkit_ROOT=/apps/spacks/2026-06-09/opt/spack/linux-x86_64/cuda-12.9.1-qrllivwitc7ddpxjx62avdk2tw3nwwaw >> $S 2>&1 &
$M hip PY_PARSEC_HIP=on >> $S 2>&1 &
$M nompi-hip PY_PARSEC_MPI=off PY_PARSEC_HIP=on >> $S 2>&1 &
wait
