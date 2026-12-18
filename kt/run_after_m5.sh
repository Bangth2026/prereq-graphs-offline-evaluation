#!/bin/bash
# Release 39.0.0: queue after the M5 runs: M2 grid (jobs_r39_m2a.txt), 3 parallel jobs
cd /d/home/claude/kt
until grep -q "ALL DONE" jobs_r39_m5.txt.log 2>/dev/null; do sleep 60; done
python src/r39_runq.py jobs_r39_m5.txt 1      # retries the M5 runs that failed (one at a time)
python src/r39_runq.py jobs_r39_m2a.txt 3
echo QUEUE DONE
