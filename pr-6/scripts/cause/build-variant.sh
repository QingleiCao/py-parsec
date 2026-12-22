#!/bin/bash
# build-variant.sh LABEL COMMIT PATCH.py: build-one.sh on a patched copy of a commit, plus phase3
L=$1; F=$(git -C $HOME/parsec_lei rev-parse $2); P=$3; D=$HOME/py-parsec-deps/perf-cause; S=$D/src/$L; B=$D/build/$L; I=$D/install/$L
if [ -e $S ] || [ -e $B ]; then echo "$L exists"; exit 1; fi
source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh
for x in $(compgen -e | grep -E '^(SLURM|PMIX|PMI)_'); do unset $x; done
mkdir -p $S && git -C $HOME/parsec_lei archive $F | tar x -C $S && python3 $P $S || exit 1
cmake -S $S -B $B -G Ninja -DCMAKE_INSTALL_PREFIX=$I -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DBUILD_TESTING=OFF -DSUPPORT_FORTRAN=OFF -DPARSEC_WITH_DEVEL_HEADERS=ON -DPARSEC_DIST_WITH_MPI=ON -DPARSEC_GPU_WITH_CUDA=OFF \
  -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF -DGIT_COMMIT_HASH=$2 -DGIT_COMMIT_DIRTY=yes > $D/logs/$L.configure.log 2>&1 \
  && cmake --build $B --parallel 12 > $D/logs/$L.build.log 2>&1 && cmake --install $B > $D/logs/$L.install.log 2>&1 || { echo "$L failed"; exit 1; }
export PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH
mpicc -O2 -w $D/run/phase3.c $(pkg-config --cflags --libs parsec) -Wl,-rpath,$I/lib -lm -o $D/bin/phase3-$L && echo "$L: ok, full barriers in libparsec: $(objdump -d $I/lib/libparsec.so | grep -cE 'lock or[lq]? .*\(%rsp\)|mfence')"
