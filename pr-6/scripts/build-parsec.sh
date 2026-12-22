#!/bin/bash
# build-parsec.sh COMMIT: PaRSEC at COMMIT (from src-COMMIT, a git archive) for the benchmark,
# with the options the bundled build uses, minus the GPUs: Release, shared, MPI, no
# accelerator, no tests, no Fortran. Installs into install-COMMIT; refuses to reuse a build.
C=$1; P=$HOME/py-parsec-deps/perf; S=$P/src-$C; B=$P/build-$C; I=$P/install-$C
if [ -e "$B" ] || [ -e "$I" ]; then echo "$C: $B or $I exists"; exit 1; fi
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done   # see slurm-step memory
DATE=$(git -C $HOME/py-parsec/third_party/parsec log -1 --format=%cI $C)
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_INSTALL_PREFIX="$I" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF \
  -DPARSEC_WITH_DEVEL_HEADERS=ON -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=OFF \
  -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
  -DGIT_COMMIT_HASH=$C -DGIT_COMMIT_DATE=$DATE -DGIT_COMMIT_DIRTY=no > "$B.configure.log" 2>&1 \
  || { echo "$C: configure failed"; tail -5 "$B.configure.log"; exit 1; }
cmake --build "$B" --parallel 12 > "$B.build.log" 2>&1 || { echo "$C: build failed"; tail -5 "$B.build.log"; exit 1; }
cmake --install "$B" > "$B.install.log" 2>&1 || { echo "$C: install failed"; exit 1; }
echo "$C: installed in $I ($(grep -E 'The C compiler identification' "$B.configure.log" | sed 's/.*is //'))"
