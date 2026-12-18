#!/bin/bash
# Release 39.0.0, second queue: Junyi data, tau sensitivity, the world of Junyi's size
cd /d/home/claude/kt
until grep -q "ALL DONE" jobs_r39_m2a.txt.log 2>/dev/null; do sleep 60; done
python src/r39_m2.py select && python src/r39_runq.py jobs_r39_m2b.txt 3
python src/r39_m2.py analyse > results_r39_m2.log 2>&1; echo "m2 analyse rc=$?"
[ -f data/junyi.parquet ] || (cd src && PYTHONIOENCODING=utf-8 python prep_junyi_lowmem.py) > prep_junyi.log 2>&1
for c in dbe_kt22 junyi; do for s in 0 1; do for t in 0.55 0.75; do
  [ -f results_r39/ladder_tau${t}_${c}_s${s}.json ] || NT=2 PYTHONIOENCODING=utf-8 python src/r39_tau.py $c $s $t > results_r39_tau_${c}_s${s}_${t}.log 2>&1
  echo "tau $c $s $t rc=$?"
done; done; done
cd src && PYTHONIOENCODING=utf-8 python r20_sim.py world sim_junyi > ../world_junyi.log 2>&1 && PYTHONIOENCODING=utf-8 python r22_sim.py world >> ../world_junyi.log 2>&1; cd ..
echo "world rc=$?"
python src/r39_runq.py jobs_r39_m5a.txt 3
for s in 0 1; do NT=2 PYTHONIOENCODING=utf-8 python src/r39_simsub.py sim_junyi_mix $s > results_r39_simsub_sim_junyi_mix_s${s}.log 2>&1; echo "simjunyi $s rc=$?"; done
echo CHAIN2 DONE
