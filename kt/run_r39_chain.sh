#!/bin/bash
cd /d/home/claude/kt
python src/r39_runq.py jobs_r39_m5b.txt 3
for w in sim_dbe_mix sim_pfa_mix; do for s in 0 1 2; do
  [ -f results_r39/simdec_${w}_s${s}.json ] || NT=2 PYTHONIOENCODING=utf-8 python src/r39_simsub.py $w $s > results_r39_simsub_${w}_s${s}.log 2>&1
  echo "simsub $w $s rc=$?"
done; done
python src/r39_runq.py jobs_r39_m2a.txt 3
echo CHAIN DONE
