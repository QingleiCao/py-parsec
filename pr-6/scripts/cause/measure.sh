#!/bin/bash
# measure.sh ROUND: phase3 for every commit, one core, two window sizes; one CSV per node and round
D=$HOME/py-parsec-deps/perf-cause; R=$1; H=$(hostname -s); source $D/run/genv.sh; cd /tmp
CPU=$(taskset -cp $$ | sed 's/.*: //; s/[,-].*//'); O=$D/results/phase3-$H-r$R.csv
[ -e $O ] && { echo "$O exists"; exit 1; }
echo "commit,window,mode,phase,tasks,ns,instr,cycles,kcycles,locks,l1miss,l3miss,faults,scale" > $O
ORDER=$([ $((R%2)) = 0 ] && cat $D/run/commits.txt || tac $D/run/commits.txt)
echo "$ORDER" | while read i C F; do
  for W in 8000 100000000; do for M in c-1tile c-3tiles; do
    PARSEC_MCA_dtd_window_size=$W taskset -c $CPU timeout 120 $D/bin/phase3-$C 1 200000 $M < /dev/null 2>/dev/null | sed "s/^/$C,$W,/" >> $O
  done; done
done
echo "$H round $R: $(wc -l < $O) lines, load $(cut -d' ' -f1 /proc/loadavg)"
