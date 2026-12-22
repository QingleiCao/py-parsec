#!/bin/bash
# phase3 for every built commit
D=$HOME/py-parsec-deps/perf-cause; source $HOME/py-parsec-deps/pypi-0.1.0/run/env.sh; n=0
while read i C F; do
  I=$D/install/$C; [ -e $I/lib/libparsec.so ] || { echo "$C: no build"; continue; }
  [ -x $D/bin/phase3-$C ] && { n=$((n+1)); continue; }
  PKG_CONFIG_PATH=$I/lib/pkgconfig:$PKG_CONFIG_PATH; export PKG_CONFIG_PATH
  mpicc -O2 -w $D/run/phase3.c $(pkg-config --cflags --libs $I/lib/pkgconfig/parsec.pc) -Wl,-rpath,$I/lib -lm -o $D/bin/phase3-$C && n=$((n+1)) || echo "$C: phase3 failed"
done < $D/run/commits.txt
echo "$n phase3 binaries"
