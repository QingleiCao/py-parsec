#!/bin/bash
# gpu-confirm.sh TAG: result checks and transfer counts of the variants, then the interleaved benchmark (GEMM)
D=$HOME/py-parsec-deps/perf-cause; source $D/run/genv.sh; cd /tmp; CORES=$(taskset -cp $$ | sed 's/.*: //'); T=$1
for C in ac8-phfix ac8-noopfix; do for b in 512 1024 2048; do M=$((b*8))
  taskset -c $CORES timeout 200 $D/gpu/bin/gemmcheck-cuda-$C -M $M -N $M -K $M -m $b -n $b -k $b -t 5 2>&1 | grep CHECK | sed "s/^/$C b=$b /" | tee -a $D/results/gpu-check-$T.txt
done; done
$D/run/gpu-stats.sh 8bd668a17 5bc39764e ac8e5900e ac8-flushfix ac8-phfix ac8-noopfix > $D/results/gpu-stats-$T.txt 2>&1
awk '/^===/{h=$0} /^ *1 .*B/{print h, "| to GPU", $2}' $D/results/gpu-stats-$T.txt
$D/run/gpu-sweep.sh $T 5 8bd668a17 ac8e5900e ac8-flushfix ac8-phfix ac8-noopfix
