# Null-graph audit for your own log

`nullgraph_audit.py` runs the prediction ladder of the manuscript (Section 4.1) on any interaction log, with the
platform's own graph or with a transition-built one, and says whether the graph's edge term is distinguishable from zero.

```
python audit/nullgraph_audit.py --log mylog.csv --graph mygraph.csv --name mydata --frac 0.1 --subs 0 1 --seeds 3 --workers 2
```

- `mylog.csv`: columns `user, kc, correct, order` (one row per answer; `kc` a name or an id).
- `mygraph.csv` (optional): columns `src, dst` in the `kc` values of the log (prerequisite -> dependent). Without it,
  the transition-built graph of Eq. (1) is built from the training learners.
- Output: a table of ER − empty, DP − ER, G − DP (edge term) and G − empty in first-attempt AUC, paired by training seed,
  with t intervals over (subsample, seed) units; `audit_work/audit_<name>.json`; one run file per training run.

Learners are split 70/10/20 by a hash of the user id; each learner's first 200 answers are used; the probe, budget and
early stopping are those of `src/r13_controls.py`. A smoke test on 400 ASSISTments 2009 learners with `--max_steps 50`
and two seeds ran in 8 minutes on two CPU threads (plumbing only; use the default budget and at least three seeds).
The decision ladder (Section 4.3) needs decision models and judges and is not part of this command.
