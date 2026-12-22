#!/bin/bash
# empty-kernel GPU tasks on a Radeon VII, commits interleaved (rocBLAS 6.4 has no gfx906 kernels: no GEMM)
D=$HOME/py-parsec-deps/perf-cause; source $D/run/genv.sh; cd /tmp; O=$D/results/gpu-histamine3.csv; [ -e $O ] && exit 1
CORES=$(taskset -cp $$ | sed 's/.*: //'); echo "round,commit,bench,rep,value" > $O
for r in 1 2 3 4 5; do L="f81532dbe bc057df44 ac8e5900e"; [ $((r%2)) = 0 ] && L="ac8e5900e bc057df44 f81532dbe"
for C in $L; do for f in 1 3; do taskset -c $CORES timeout 100 $D/gpu/bin/noop-hip-$C 8 50000 256 $f 8192 2>/dev/null | awk -F, -v p="$r,$C,noop$f-us," '{print p $5 "," $6}' >> $O; done; done; done
wc -l < $O
