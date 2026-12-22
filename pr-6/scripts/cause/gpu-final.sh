#!/bin/bash
# checks, transfer counts, then the interleaved benchmark
D=$HOME/py-parsec-deps/perf-cause; source $D/run/genv.sh; cd /tmp; CORES=$(taskset -cp $$ | sed 's/.*: //')
echo "commit,tile,verdict,relative_error,time_s" > $D/results/gpu-check-$1.txt
for C in f81532dbe bc057df44 ac8e5900e ac8-flushfix ac8-both; do for b in 512 1024 2048; do M=$((b*8))
  taskset -c $CORES timeout 200 $D/gpu/bin/gemmcheck-cuda-$C -M $M -N $M -K $M -m $b -n $b -k $b -t 5 2>&1 | grep CHECK | sed "s/^/$C b=$b /" | tee -a $D/results/gpu-check-$1.txt
done; done
$D/run/gpu-stats.sh ac8-flushfix > $D/results/gpu-stats-flushfix-$1.txt 2>&1
$D/run/gpu-sweep.sh $1 5 f81532dbe bc057df44 8bd668a17 5bc39764e ac8e5900e ac8-flushfix ac8-both e444c7805
