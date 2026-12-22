#!/bin/bash
# Build the new pin with Clang (MPI, no GPU), then the redistribution tests on 2 ranks, 10 times.
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
/home/qcao3/py-parsec-deps/bump2/run/mkvenv.sh clang19 CC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-11.5.0/llvm-19.1.3-jnwzahvpmfzxjvmszsfma7u25naj3ehk/bin/clang PY_PARSEC_CUDA=off PY_PARSEC_HIP=off
/home/qcao3/py-parsec-deps/bump2/run/stress.sh 10 /home/qcao3/py-parsec-deps/bump2/venv-clang19
