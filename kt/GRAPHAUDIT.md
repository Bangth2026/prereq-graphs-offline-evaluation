# GraphAudit (release 21)

Model-free audit of a concept graph against a learner log. Scripts in `kt/src`:

| Script | What it does |
|---|---|
| `r35_ngselect.py` | Algorithm 1 (stratified Mantel–Haenszel edge statistic), Algorithm 2 (graph-level test against degree-preserving rewirings), Algorithm 3 (NG-Select, BH edge filter) |
| `r35_seqnull.py` | Algorithm 2b: sequence-preserving answer null (answers redrawn from an additive logistic model on the real KC sequences) |
| `r35_graphlevel.py` | graph-level test of the transition-built and authored/true graphs per corpus, fraction and subsample (power curves) |
| `r35_planted.py` | audit of corpus-matched controls with planted effects and of orientation variants |
| `r35_ablation.py` | ablation: no stratification, no residualisation, co-occurrence auditor |
| `r35_recovery.py` | edge-level recovery in simulated worlds (NG-Select vs transition support, unstratified gap, stratified statistic) |
| `r35_real.py` | edge-level analysis on Junyi and DBE-KT22 |
| `r35_assist.py` | graph-level test on ASSISTments 2009–10 / 2012–13 with the causal edge term of `r34_robust.py` |
| `r35_tables.py` | builds every table of the article from `results_r35/*.json` |

Results of every run are in `kt/results_r35/`. Typical cost on Junyi (385,766 training answers, 691 KCs): statistic 7.6 s, graph-level test with 500 rewirings 19.6 s, NG-Select 7.5 s, sequence null with 20 redraws about 3 min (one CPU core).
