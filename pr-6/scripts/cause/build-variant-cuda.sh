#!/bin/bash
# build-variant-cuda.sh LABEL COMMIT PATCH.py: like build-gpu.sh on a patched copy; gemm, checked gemm, noop, phase3
L=$1; F=$(git -C $HOME/parsec_lei rev-parse $2); D=$HOME/py-parsec-deps/perf-cause; G=$D/gpu; N=cuda-$L; S=$G/src/$N; B=$G/build/$N; I=$G/install/$N
if [ -e $S ] || [ -e $B ]; then echo "$N exists"; exit 1; fi
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
mkdir -p $S && git -C $HOME/parsec_lei archive $F | tar x -C $S && python3 $3 $S || exit 1
cmake -S $S -B $B -G Ninja -DCMAKE_INSTALL_PREFIX=$I -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF \
  -DSUPPORT_FORTRAN=OFF -DPARSEC_WITH_DEVEL_HEADERS=ON -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF -DPARSEC_GPU_WITH_CUDA=ON \
  -DPARSEC_GPU_WITH_HIP=OFF -DGIT_COMMIT_HASH=$2 -DGIT_COMMIT_DIRTY=yes > $G/logs/$N.configure.log 2>&1 && cmake --build $B --parallel 16 > $G/logs/$N.build.log 2>&1 \
  && cmake --install $B > $G/logs/$N.install.log 2>&1 || { echo "$N failed"; exit 1; }
cp $S/tests/dsl/dtd/dtd_test_simple_gemm.c $G/src/gemm-$N.c; python3 $D/run/add-check.py $S/tests/dsl/dtd/dtd_test_simple_gemm.c $G/src/gemmcheck-$N.c
$D/run/link-gpu.sh cuda $L; $D/run/link-check.sh cuda $L
