---
title: "Online Resource 6"
subtitle: "Does a concept graph change what an adaptive system decides? A decision-calibrated null-graph audit of KC-level learner models. Hai Bang Truong, Saigon International University (truonghaibang@siu.edu.vn)"
---

This resource contains Section S27: an index of every claim of the article (Table S27.0), the analyses of release 12.0.0 of the accompanying code, and material moved from the main text. Sections S1 to S26 are in Online Resources 1 to 5. Every table names the script and result file behind it under `kt/` of the repository.

# S27.0 Index of claims

**Table S27.0** Where each claim of the article is supported

| Claim | Main text | Supplement | Script; result file |
|---|---|---|---|
| Graph adds about 0.004 first-attempt AUC at 10% | Table 4; Table 3 of the earlier text in S27.6 | S10 (OR1), S19 (OR5), S27.2 | r22_stats.py, r24_stats.py; results_r24/stats_r24.json |
| Estimates with and without the four small corpora; edges at 10% | Table 4, Table 2 | S27.2 | r26_stats.py small; results_r26/small.json |
| Absolute AUC of the control and references | Table 3 | S27.1 | r26_stats.py absolute; results_r26/absolute.json |
| Ladder terms and equivalence; mixed model with t quantiles | Table 4 | S19 (OR5), S27.8 | r24_stats.py, r26_stats.py mixed_t; results_r26/mixed_t.json |
| simpleKT-E ladder | Table 4 | S26.6 (OR5) | r25_analyse.py; results_r25/simplekt_r25.json |
| Seeds at 100% | Section 6.1 | S27.5 | r26_stats.py seeds100; results_r26/seeds100.json |
| Positive control in seven worlds; graph properties | Table 5, Fig. 3 | S17 (OR5), S26.4 (OR5), S27.3 | r26_graphdiag.py; results_r26/graphdiag.json |
| Corpus-matched positive control on Junyi | Table 5, Fig. 3 | S27.9 | r26_papfa.py gen, r26_analyse.py cmpc; results_r26/cmpc_corpora.json, cmpc.json |
| PA-PFA fits with the map, its rewiring and G100 | Section 6.3 | S27.4 | r26_papfa.py fit; results_r26/papfa_fit.json |
| Cross-fitted Junyi edges | Table 6 | S27.10 | r26_controls.py, r26_analyse.py crossfit; results_r26/crossfit.json |
| Decision SESOI 0.023 | Section 5.4, Fig. 4 | S26.10 (OR5) | r25_analyse.py; results_r25/sesoi_r25.json |
| Near-tie agreement | Section 6.4 | S27.7 | r26_neartie.py; results_r26/neartie.json |
| Decisions on Junyi judged by PA-PFA | Table 7 | S27.11 | r26_papfa_dec.py; results_r26/papfa_dec_junyi.json |
| Closed loop in sim-PFA-mix | Table 8 | S27.12 | r26_pfaloop.py; results_r26/pfaloop_sim_pfa_mix.json |
| Closed loop in the gated worlds | Table 8 | S21 (OR5), S26.9 (OR5), S27.6 | r22_simdec.py, r23_gain.py, r25_oracle_gate.py |
| Held-out replication | Table 9 | S9 (OR1) | prereg/; r12_*.py |
| Runs of this release | --- | S27.13 | r26_runlist.py; results_r26/run_list_r26.csv |

# S27.1 Absolute performance

**Table S27.1** AUC of the empty-graph control and the support graph at 10% and 100%, and first-attempt references (`r26_stats.py absolute`)

| Corpus | ∅ 10% first | G 10% first | ∅ 10% all | G 10% all | ∅ 100% first | G 100% first | KC rate first | PFA ref. first | PFA ref. all | ∅ within-KC first |
|---|---|---|---|---|---|---|---|---|---|---|
| assist09 | 0.7122 | 0.7204 | 0.7373 | 0.7393 | 0.7673 | 0.7700 | 0.6321 | 0.7029 | 0.7252 | 0.6719 |
| assist12 | 0.6658 | 0.6713 | 0.7046 | 0.7057 | 0.7119 | 0.7091 | 0.6073 | 0.6660 | 0.6992 | 0.6304 |
| assist15 | 0.6931 | 0.6984 | 0.7022 | 0.7043 | 0.7325 | 0.7368 | 0.6605 | 0.6893 | 0.7021 | 0.6148 |
| assist17 | 0.7089 | 0.7118 | 0.7035 | 0.7058 | 0.7347 | 0.7370 | 0.6322 | 0.7085 | 0.6922 | 0.6673 |
| junyi | 0.7530 | 0.7654 | 0.7833 | 0.7883 | 0.8104 | 0.8136 | 0.7592 | 0.7774 | 0.7960 | 0.6098 |
| algebra05 | 0.7203 | 0.7209 | 0.7455 | 0.7457 | 0.7790 | 0.7845 | 0.6877 | 0.6987 | 0.7416 | 0.6317 |
| eedi | 0.7265 | 0.7257 | 0.7257 | 0.7257 | 0.7432 | 0.7442 | 0.6021 | 0.7145 | 0.7136 | 0.7036 |
| ednet | 0.6742 | 0.6763 | 0.6714 | 0.6736 | 0.6915 | 0.6919 | 0.6373 | 0.6630 | 0.6627 | 0.6108 |
| bridge06 | 0.6989 | 0.7017 | 0.7609 | 0.7635 | 0.7497 | 0.7529 | 0.6478 | 0.6546 | 0.7523 | 0.6425 |
| statics11 | 0.7481 | 0.7522 | 0.7500 | 0.7585 | 0.7822 | 0.7827 | 0.7083 | 0.7159 | 0.7162 | 0.6159 |

10%: mean over the units of the primary design (update budget); 100%: seed 0. KC rate and PFA reference: Table S26.1 (results_r19/baselines.json).

**Table S27.1b** DKT, SAKT and AKT re-implemented in the first release of the code (epoch budget, at most 30 epochs; EdNet on an earlier preparation), AUC of all predictions, mean over three seeds (results/runs)

| Corpus | DKT 10% | SAKT 10% | AKT 10% | DKT 100% | SAKT 100% | AKT 100% |
|---|---|---|---|---|---|---|
| assist09 | 0.7105 | 0.6908 | 0.7216 | 0.7620 | 0.7369 | 0.7573 |
| assist12 | 0.6877 | 0.6474 | 0.6863 | 0.7285 | 0.7031 | 0.7271 |
| assist15 | 0.6892 | 0.6465 | 0.6829 | 0.7275 | 0.7010 | 0.7235 |
| assist17 | 0.6582 | 0.6822 | 0.6959 | 0.7253 | 0.7098 | 0.7260 |
| junyi | 0.7671 | 0.7145 | 0.7446 | 0.8024 | 0.7783 | 0.8027 |
| algebra05 | 0.7190 | 0.6967 | 0.7187 | 0.7687 | 0.7388 | 0.7609 |
| eedi | 0.7211 | 0.7071 | 0.7168 | 0.7330 | 0.7242 | 0.7323 |
| ednet | 0.6465 | 0.6490 | 0.6606 | 0.6846 | 0.6793 | 0.6861 |
| bridge06 | --- | --- | --- | --- | --- | --- |
| statics11 | --- | --- | --- | --- | --- | --- |

# S27.2 Small training sets and edges at 10%

**Table S27.2** Total gain and edge term at entry point (E), first attempts and all predictions, on all ten corpora, without the four small corpora and on the four alone (`r26_stats.py small`)

| Term | Outcome | Corpora | Mean | 95% t interval | >0 |
|---|---|---|---|---|---|
| total | first attempts | all10 (10, 32 units) | +0.0043 | +0.0015, +0.0070 | 9 |
| total | first attempts | without_small (6, 12 units) | +0.0054 | +0.0006, +0.0103 | 5 |
| total | first attempts | small_only (4, 20 units) | +0.0026 | +0.0003, +0.0049 | 4 |
| total | all | all10 (10, 32 units) | +0.0026 | +0.0008, +0.0044 | 9 |
| total | all | without_small (6, 12 units) | +0.0021 | +0.0003, +0.0039 | 5 |
| total | all | small_only (4, 20 units) | +0.0034 | -0.0022, +0.0090 | 4 |
| edges | first attempts | all10 (10, 32 units) | +0.0006 | -0.0006, +0.0017 | 6 |
| edges | first attempts | without_small (6, 12 units) | +0.0002 | -0.0012, +0.0015 | 3 |
| edges | first attempts | small_only (4, 20 units) | +0.0012 | -0.0020, +0.0043 | 3 |
| edges | all | all10 (10, 32 units) | +0.0010 | +0.0002, +0.0018 | 9 |
| edges | all | without_small (6, 12 units) | +0.0004 | -0.0004, +0.0012 | 5 |
| edges | all | small_only (4, 20 units) | +0.0019 | -0.0001, +0.0038 | 4 |

**Table S27.2b** Edges of the 10% support graphs per corpus (units of the primary design)

| Corpus | Training learners | Median edges | Range |
|---|---|---|---|
| assist09 | 172 | 70 | 59--80 |
| assist12 | 422 | 244 | 235--253 |
| assist15 | 418 | 81 | 79--83 |
| assist17 | 115 | 182 | 158--220 |
| junyi | 420 | 146 | 145--146 |
| algebra05 | 41 | 94 | 91--98 |
| eedi | 340 | 242 | 237--248 |
| ednet | 416 | 564 | 540--587 |
| bridge06 | 77 | 141 | 112--152 |
| statics11 | 21 | 42 | 39--50 |

# S27.3 Properties of the true graphs and detectability

**Table S27.3** Properties of the true graph of every world, out-of-order share and contrast, and edge term at 10% (`r26_graphdiag.py`)

| World | K | Edges | Share with prereq. | Mean in-degree of those | Max in-degree | DAG depth | Transitivity | Curric. distance | Out-of-order share | Contrast | Edge term | 95% interval |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sim_dbe | 59 | 50 | 0.75 | 1.14 | 3 | 2 | 0.11 | 0.144 | 0.17 | 0.283 | +0.0027 | -0.0002, +0.0056 |
| sim_dbe_mix | 59 | 50 | 0.75 | 1.14 | 3 | 2 | 0.11 | 0.144 | 0.27 | 0.330 | +0.0072 | +0.0036, +0.0109 |
| sim_dbe_mix_soft | 59 | 50 | 0.75 | 1.14 | 3 | 2 | 0.11 | 0.144 | 0.27 | 0.329 | +0.0090 | +0.0069, +0.0110 |
| sim_pfa_mix | 59 | 50 | 0.75 | 1.14 | 3 | 2 | 0.11 | 0.144 | 0.45 | 0.159 | +0.0065 | +0.0042, +0.0088 |
| sim_rnd_mix | 59 | 50 | 0.51 | 1.67 | 3 | 4 | 0.00 | 0.326 | 0.15 | 0.140 | +0.0006 | -0.0035, +0.0047 |
| sim_rndloc_mix | 59 | 50 | 0.56 | 1.52 | 4 | 5 | 0.00 | 0.144 | 0.21 | 0.157 | -0.0002 | -0.0034, +0.0030 |
| sim_a09 | 111 | 557 | 0.82 | 6.12 | 21 | 25 | 0.38 | 0.238 | 0.65 | 0.169 | +0.0010 | -0.0027, +0.0048 |
| junyi_cmpc_a0 | 691 | 809 | 0.89 | 1.32 | 6 | None | 0.07 | --- | 0.73 | 0.124 | +0.0025 | -0.0001, +0.0051 |
| junyi_cmpc_a2p27 | 691 | 809 | 0.89 | 1.32 | 6 | None | 0.07 | --- | 0.73 | 0.201 | +0.0019 | -0.0017, +0.0055 |
| junyi_cmpc_a6 | 691 | 809 | 0.89 | 1.32 | 6 | None | 0.07 | --- | 0.73 | 0.288 | +0.0028 | +0.0001, +0.0056 |

**Table S27.3b** Spearman correlations of the edge term with each property

| Property | Seven simulated worlds: ρ (p) | All worlds incl. corpus-matched: ρ (p) |
|---|---|---|
| contrast | +0.82 (0.023) | +0.71 (0.022) |
| share | +0.36 (0.432) | +0.13 (0.726) |
| share_with_pre | +0.47 (0.284) | +0.19 (0.599) |
| mean_indeg_of_those | -0.75 (0.053) | -0.86 (0.001) |
| max_indeg | -0.58 (0.173) | -0.44 (0.204) |
| dag_depth | -0.79 (0.035) | --- |
| transitivity | +0.50 (0.255) | +0.55 (0.097) |
| mean_curriculum_distance | -0.49 (0.264) | --- |

The corpus-matched worlds share one graph (the Junyi map), so graph properties do not vary among them and correlations over all worlds mix graph and corpus. Curriculum distance: mean absolute difference of curriculum positions of an edge, divided by K (simulated worlds only).

# S27.4 PA-PFA fitted with different graphs

**Table S27.4** PA-PFA (Eq. 4 of the article) fitted on the training learners of Junyi with no graph, the published map, its rewiring, the support graph of all training learners (G100) and its rewiring; held-out log-likelihood and AUC on the test learners (`r26_papfa.py fit`)

| Graph | Edges | η~p~ (passed) | η~a~ (attempted) | Log-lik. per first attempt | AUC first | Log-lik. per answer | AUC all |
|---|---|---|---|---|---|---|---|
| none | 0 | +0.000 | +0.000 | -0.48620 | 0.8012 | -0.35845 | 0.8070 |
| map | 809 | +0.282 | -0.041 | -0.48490 | 0.8023 | -0.35829 | 0.8070 |
| DP(map) | 809 | -0.147 | +0.153 | -0.48628 | 0.8011 | -0.35843 | 0.8070 |
| G100 | 958 | +0.531 | -0.243 | -0.48535 | 0.8017 | -0.35844 | 0.8070 |
| DP(G100) | 958 | +0.094 | -0.109 | -0.48624 | 0.8009 | -0.35854 | 0.8069 |

385,766 training interactions; 110,634 test answers of which 13,799 first attempts. L2-penalised logistic regression, C = 1.

# S27.5 The gain at 100% by seed

**Table S27.5** Support graph − control at 100% of the training learners, update budget, three seeds (`r26_stats.py seeds100`; seed means to five decimals: +0.00201, +0.00200, −0.00204 on first attempts)

| Outcome | Seed 0 | Seed 1 | Seed 2 | Mean | 95% t interval | Per corpus (A09, A12, A15, A17, Junyi, Alg05, Eedi, EdNet, Bridge, Statics) |
|---|---|---|---|---|---|---|
| first attempts | +0.0020 | +0.0020 | -0.0020 | +0.0007 | -0.0005, +0.0018 | +0.0028, +0.0009, -0.0011, +0.0008, +0.0027, +0.0005, +0.0013, -0.0025, +0.0010, +0.0002 |
| all | +0.0002 | +0.0008 | -0.0002 | +0.0003 | -0.0001, +0.0007 | +0.0008, +0.0002, -0.0002, +0.0002, +0.0006, +0.0000, +0.0009, -0.0009, +0.0002, +0.0008 |

# S27.6 Material moved from the main text

Table and figure numbers inside this section are those of the earlier main text (former Tables 2 to 7 and Figs. 3 to 6), and "Section 6.x" refers to that text; the text is otherwise unchanged except that wording about earlier versions was removed.

## S27.6.1 Positive control by world and training size (former Table 2 and Fig. 3)

Table 2 runs the ladder on the true graph *G*\* of each simulated world, and Fig. 3 shows its edge term for three of them. The edge term Δ(*G*\*) − Δ(DP(*G*\*)) is what the positive control asks about: does first-attempt AUC rise when the tracer is given the edges that generated the data, beyond a rewiring with the same degrees? It was resolved in three worlds, all built on the DBE-KT22 graph with learners who often meet a KC before its prerequisites: sim-DBE-mix at every training size (+0.0072 at 10%, 95% interval +0.0036 to +0.0109; 15 of 15 subsample-size cells positive), its soft variant (+0.0090) and sim-PFA-mix, which replaces the gated BKT learner by a graded logistic one (+0.0065, +0.0042 to +0.0088; 5 of 5). In sim-DBE, where learners rarely meet KCs out of order, it was resolved only with the scarcest data (+0.0055 at 5%; +0.0027 at 10%, −0.0002 to +0.0056). It was not resolved with a random prerequisite graph, whether its edges join KCs far apart in the curriculum (sim-RND-mix, +0.0006) or as close as those of the DBE-KT22 graph (sim-RNDloc-mix, −0.0002, −0.0034 to +0.0030), nor with the dense transition-built graph of sim-A09 (+0.0010).

**Table 2** Positive control: the true prerequisite graph *G*\* and the log-built graph *G* in seven simulated worlds, first attempts

  -------------------------------------------------------------------------------------------------------------------
  World, training learners   *G*\* − ∅       *G*\* − DP(*G*\*)   95% interval         *G* − ∅         *G* − DP(*G*)
  -------------------------- --------------- ------------------- -------------------- --------------- ---------------
  *sim-DBE*                                                                                           

  5%                         +0.0092 (3/3)   +0.0055 (3/3)       +0.0027 to +0.0083   +0.0038 (3/3)   +0.0006 (2/3)

  10%                        +0.0081 (3/3)   +0.0027 (3/3)       −0.0002 to +0.0056   +0.0032 (3/3)   +0.0003 (2/3)

  25%                        +0.0039 (3/3)   +0.0007 (2/3)       −0.0021 to +0.0034   +0.0019 (3/3)   +0.0005 (2/3)

  100%                       +0.0005 (1/1)   −0.0003 (0/1)       ---                  +0.0008 (1/1)   0.0000 (0/1)

  *sim-DBE-mix*                                                                                       

  5%                         +0.0106 (5/5)   +0.0077 (5/5)       +0.0039 to +0.0115   +0.0023 (4/5)   +0.0003 (3/5)

  10%                        +0.0111 (5/5)   +0.0072 (5/5)       +0.0036 to +0.0109   +0.0028 (5/5)   −0.0013 (2/5)

  25%                        +0.0079 (5/5)   +0.0058 (5/5)       +0.0030 to +0.0087   +0.0020 (4/5)   0.0000 (3/5)

  *sim-DBE-mix-soft*                                                                                  

  10%                        +0.0105 (5/5)   +0.0090 (5/5)       +0.0069 to +0.0110   ---             ---

  *sim-RND-mix*                                                                                       

  10%                        +0.0030 (5/5)   +0.0006 (2/5)       −0.0035 to +0.0047   ---             ---

  *sim-RNDloc-mix*                                                                                    

  10%                        +0.0017 (3/5)   −0.0002 (4/5)       −0.0034 to +0.0030   ---             ---

  *sim-PFA-mix*                                                                                       

  10%                        +0.0097 (5/5)   +0.0065 (5/5)       +0.0042 to +0.0088   ---             ---

  *sim-A09*                                                                                           

  5%                         −0.0002 (2/3)   +0.0007 (2/3)       −0.0033 to +0.0047   −0.0023 (0/3)   −0.0005 (1/3)

  10%                        +0.0011 (2/3)   +0.0010 (2/3)       −0.0027 to +0.0048   +0.0014 (3/3)   −0.0003 (1/3)

  25%                        −0.0003 (1/3)   −0.0004 (2/3)       −0.0044 to +0.0037   −0.0001 (2/3)   −0.0008 (0/3)

  100%                       −0.0022 (0/1)   −0.0018 (0/1)       ---                  −0.0007 (0/1)   ---
  -------------------------------------------------------------------------------------------------------------------

Update budget, probe with the graph in the embedding refinement. Mean over three subsamples per world, five in sim-DBE-mix and in the four worlds derived from it (one at 100%; the five worlds with a perturbed walk not run at 100%, the four derived worlds run at 10% only and without the log-built graph); in parentheses, subsamples with a positive difference. Interval: *t* over the subsamples of the world. ∅: empty graph; DP: degree-preserving rewiring. The worlds differ in kind, so no interval pools them. The full ladder (*U*, Erdős--Rényi and degree-preserving terms) for both graphs, every term on all predictions and the pooled values are in Section S17 of Online Resource 5; the two further worlds are in Section S26.4.

![Three-panel line chart of the edge term on first attempts against the share of training learners for the true graph and for the log-built graph, in sim-DBE, sim-DBE-mix and sim-A09, with 95% intervals over subsamples.](media/rId50.png){width="6.263888888888889in" height="2.187389545056868in"} 

**Fig. 3** Positive control by world. Edge term on first attempts, Δ(*G*\*) − Δ(DP(*G*\*)) for the true graph and Δ(*G*) − Δ(DP(*G*)) for the log-built support graph, against the share of training learners (mean over three subsamples, five in sim-DBE-mix; bars: 95% *t* intervals over subsamples; one subsample at 100%, without a bar; sim-DBE-mix was not run at 100%).

## S27.6.2 Learning curve under the epoch and update budgets (former Table 3, Figs. 4 and 5)

Under the epoch budget (Table 3, Fig. 4) the support graph adds +0.0056 and +0.0067 AUC on first attempts at 10% and 25% of the learners, positive on all ten corpora at both sizes, and nothing with 5%. That budget gives small samples few parameter updates: on the four small corpora at 10%, counting the budget in updates instead raises the control alone by +0.0106. The epoch block, planned first, may therefore show the graph helping an undertrained network, and the estimates the paper uses come from the update budget. There the first-attempt gain is +0.0027 at 5%, +0.0043 at 10% (9 of 10 corpora; median +0.0033), +0.0029 at 25% and +0.0007 with all learners (8 of 10; *t* interval −0.0005 to +0.0018 over corpus means of three seeds). On all predictions the gains are a third to a half as large. With all learners, one seed can mislead: the epoch block, with one seed, reads +0.0021, and the three update-budget seeds give +0.0020, +0.0020 and −0.0020.

**Table 3** Gain of the support graph over the empty-graph control along the learning curve

  -------------------------------------------------------------------------------------------
  Training learners   Int./KC   All pred.   \>0    Holm *p*   First att.   \>0     Holm *p*
  ------------------- --------- ----------- ------ ---------- ------------ ------- ----------
  *Epoch budget*                                                                   

  5% (5 subs.)        63        −0.0020     5/10   1.000      +0.0012      7/10    0.826

  10% (5)             128       +0.0013     8/10   0.244      +0.0056      10/10   0.016

  25% (3)             325       +0.0025     9/10   0.023      +0.0067      10/10   0.016

  100% (1)            1306      +0.0004     6/10   0.984      +0.0021      8/10    0.422

  *Update budget*                                                                  

  5% (5)^b^           63        −0.0001     3/10   0.846^u^   +0.0027      7/10    0.105^u^

  10% (2--5)          128       +0.0021     8/10   0.055      +0.0043      9/10    0.020

  10% (5 each)^a^     128       +0.0020     8/10   0.020^u^   +0.0047      9/10    0.004^u^

  10% (3 seeds)^c^    128       +0.0019     9/10   0.014^u^   +0.0045      8/10    0.020^u^

  25% (3)             325       +0.0009     9/10   0.111      +0.0029      10/10   0.012

  100% (3 seeds)      1306      +0.0003     8/10   0.320      +0.0007      8/10    0.320
  -------------------------------------------------------------------------------------------

AUC difference, mean over corpora of the subsample means; \>0: corpora with a positive difference; Holm-adjusted Wilcoxon *p* over corpora within each block (eight tests in the upper block, six in the lower: 10% (2--5), 25% and 100%, two outcomes). Both blocks are exploratory: their families were fixed after results had been seen (Section 5.5). The graph enters at both entry points. Upper block: at most 30 epochs; the 100% row rests on one subsample and one seed. Lower block: at most 2,000 updates; 10% (2--5): five subsamples on the four small corpora and two on the others (32 units), the primary estimate; at 100% the mean over three seeds. ^a^Balanced design, five subsamples on every corpus (50 units). ^b^Outside the Holm family. ^c^Three seeds per subsample on 14 units, differences averaged over seeds within each unit, outside the Holm family. ^u^Unadjusted Wilcoxon *p*. Int./KC: median over corpora of training interactions per KC.

![Two-panel line chart of the gain of the support graph over the empty-graph control against training interactions per KC on a log scale, for all predictions and for first attempts; circles for the epoch budget, squares for the update budget, thin lines for single corpora.](media/rId54.png){width="6.26in" height="2.3475in"} 

**Fig. 4** Gain of the support graph over the empty-graph control against training interactions per KC (log scale; geometric mean over corpora at each size). Circles and line: epoch budget; thin lines: single corpora. Squares: update budget at 5%, 10%, 25% and 100%; at 100% the mean of three training seeds. Error bars: standard error over corpora. (a) All predictions; (b) first attempts.

![Two-panel forest plot by corpus of the difference in AUC between the support graph and the empty-graph control at 10% of the training learners, for first attempts and for all predictions; small grey points for subsamples, diamonds for corpus means, a shaded band for the mixed-model interval.](media/rId57.png){width="6.26in" height="2.881586832895888in"} 

**Fig. 5** Gain of the support graph over the empty-graph control by corpus, 10% of the training learners, update budget, 32 units. Grey points: subsamples; diamonds: corpus means; vertical line and band: mixed-model estimate and 95% interval. (a) First attempts; (b) all predictions.

Fig. 5 shows the 10% gain by corpus: three corpora (Junyi, ASSISTments 2015 and 2009) carry the largest gains. The first-attempt estimate has a 95% interval of +0.0016 to +0.0070 by the widest of the three methods (*t* over corpus means), the balanced 50-unit design gives +0.0047, three seeds per subsample give +0.0045, and leaving out any one corpus keeps it between +0.0038 and +0.0055 (Section S10 of Online Resource 1). With the graph at (E) only, the estimate is the same, +0.0043.

*The gain survives three ways of averaging.* Pooled first-attempt AUC can rise because a model learns KC difficulty. Averaged within each test learner and within each KC, where difficulty cannot help, the graph still adds +0.0055 and +0.0039; within one learner's first attempts, however, the KC's proportion correct ranks first attempts better than either probe (Table S26.1 of Online Resource 5).

*A second learner split.* Every comparison above uses one split of learners into training, validation and test learners per corpus. A second split, by a different hash, was run on subsample 0 of the ten corpora with the empty graph, the support graph and its rewiring at (E). The mean over corpora moves little: the gain is +0.0036 (8 of 10 corpora) under the second split against +0.0026 on the same units under the first, and the edge term +0.0007 against +0.0002. A single corpus's term moves much more, by a standard deviation of 0.0043 between splits, and the two splits' corpus terms are barely correlated. Intervals over corpus means already carry that error, because each corpus's estimate rests on its own split; intervals within one corpus, such as those over the subsamples of Junyi in Section 6.5, do not (Table S26.11 of Online Resource 5).

*Answer for this section.* With a few hundred learners, a transition-built graph raises first-attempt AUC of the probe by about 0.004; with a few thousand it adds nothing that three seeds can distinguish from zero.

## S27.6.3 The full ladder: state channel, simpleKT-E, SAKT-E, PDKT and GKT (former Table 4)

Table 4 arranges the comparisons as the ladder of (1) at the embedding entry point and the state channel of the probe, and inside simpleKT-E and SAKT-E, under the update budget at 10%. In the probe's embedding refinement, the first-attempt gain of +0.0043 splits into −0.0007 for switching on the maps of (3), +0.0036 for giving each KC an input of its own by sparse mixing, +0.0009 for the degree sequence and +0.0006 for the identity of the edges. Only the KC-specific input has an interval that excludes zero, and it survives the false-discovery adjustment (*q* = 0.011). The edge term is unresolved under all three interval methods, with a largest 95% upper bound of +0.0027 (mixed model; *t* over corpus means +0.0017, bootstrap +0.0022), and its 90% intervals lie inside ±0.003 under every method but not inside ±0.002 (Table S19.5 of Online Resource 5): the edge term is equivalent to zero within ±0.003, not within ±0.002. On all predictions the edges add +0.0010 (9 of 10 corpora). A random graph that keeps the curriculum units and order of the edges does not add to an Erdős--Rényi graph (−0.0004), and a shrinkage penalty on the KC table does not reproduce the gain.

*simpleKT-E.* Inside simpleKT the ladder gives the same answer for the edges. Their first-attempt term is −0.0003 (5 of 10 corpora above), with a largest 95% upper bound of +0.0015 over the three methods, and it is equivalent to zero within ±0.003 under every method, not within ±0.002 (Table S26.6). The whole gain of the graph is smaller than in the probe and not resolved, +0.0020 (8 of 10 corpora; widest interval −0.0007 to +0.0042), and most of it is again supplied by an Erdős--Rényi graph of the same size (+0.0022 over the empty graph). On all predictions the edges add +0.0010 (+0.0001 to +0.0022), as in the probe. The edge result therefore does not depend on a tracer the author designed; the total gain is tracer-specific.

**Table 4** The null-graph ladder at the entry points of the probe and in two attention tracers, first attempts, 10% of the training learners

  ----------------------------------------------------------------------------------------------------------------------------------------
  Entry point, term                                  Corpus mean (\>0)   Mixed est.   95% interval       MDE      All pred.     *q* (BH)
  -------------------------------------------------- ------------------- ------------ ------------------ -------- ------------- ----------
  *Embedding refinement (E), probe, 32 units*                                                                                   

  *U* − ∅ (maps)                                     −0.0007 (1)         −0.0007      −0.0015, +0.0001   0.0013   +0.0004 (8)   0.19

  ER − *U* (KC-specific input)                       +0.0036 (8)         +0.0033      +0.0011, +0.0054   0.0034   +0.0007 (8)   0.011

  DP − ER (degrees)                                  +0.0009 (5)         +0.0003      −0.0018, +0.0025   0.0034   +0.0005 (7)   0.84

  *G* − DP (edges)                                   +0.0006 (6)         +0.0008      −0.0012, +0.0027   0.0031   +0.0010 (9)   0.63

  *G* − ∅ (total)                                    +0.0043 (9)         +0.0036      +0.0016, +0.0057   0.0033   +0.0026 (9)   0.006

  *State channel, probe, 32 units*                                                                                              

  ER − ∅                                             −0.0002 (3)         −0.0001      −0.0007, +0.0004   0.0009   −0.0009 (1)   0.77

  *G* − DP (edges)                                   +0.0015 (8)         +0.0017      +0.0008, +0.0026   0.0015   +0.0008 (9)   0.0055

  *G* − ∅ (total)                                    +0.0016 (8)         +0.0020      +0.0007, +0.0033   0.0020   +0.0003 (7)   0.009

  *Embedding refinement (E), simpleKT-E, 32 units*                                                                              

  ER − ∅                                             +0.0022 (7)         +0.0024      −0.0003, +0.0050   0.0042   +0.0009 (8)   ---

  DP − ER (degrees)                                  +0.0001 (6)         −0.0007      −0.0035, +0.0021   0.0044   −0.0004 (4)   ---

  *G* − DP (edges)                                   −0.0003 (5)         −0.0005      −0.0025, +0.0015   0.0033   +0.0010 (7)   ---

  *G* − ∅ (total)                                    +0.0020 (8)         +0.0014      −0.0007, +0.0035   0.0033   +0.0015 (7)   ---

  *Embedding refinement, SAKT-E, six corpora*                                                                                   

  *G* − ∅ (total)                                    +0.0027 (5)         +0.0028      +0.0009, +0.0046   0.0033   +0.0031 (6)   0.013
  ----------------------------------------------------------------------------------------------------------------------------------------

Update budget. Corpus mean: mean over corpora of the subsample means, in parentheses corpora with a positive difference (of 10, or of 6 for SAKT-E). Mixed est.: estimate of a linear mixed model with a random intercept per corpus (ordinary least squares with one unit per corpus where the corpus variance is not estimable), which weights corpora by their number of units, with its 95% interval. MDE: minimum detectable effect at 80% power and 5% level, (*t*~0.975~ + *t*~0.80~) SE with *n* − 1 degrees of freedom, *n* the number of corpora. *q* (BH): Benjamini--Hochberg *q* over the 63 exploratory first-attempt terms of Table S15.2 (simpleKT-E not included). *t* and bootstrap intervals for the probe: Section S19 of Online Resource 5; for simpleKT-E: Table S26.6, which also gives the ladder in PDKT and GKT. *U*: complete graph; ER: Erdős--Rényi graph; DP: degree-preserving rewiring; *G*: support graph. *t* and bootstrap intervals: Section S19 of Online Resource 5.

*PDKT and GKT.* Where the graph enters only through the training loss (PDKT), random constraint graphs lower first-attempt AUC and no graph beats plain DKT; where it is the only route between KCs (GKT), the complete graph serves best, and the log-built edges are above a rewiring but below the complete graph. Neither tracer reaches the probe, and their ladders are in Table S26.6 and Section S25.1.

*The state channel.* Inside the probe the state channel has GKT's shape on a smaller scale: a random graph of the same size adds nothing, and the transition-built edges are above a degree-preserving rewiring by +0.0015 on first attempts (8 of 10 corpora; *q* = 0.0055). Whether the entry point changes what the edges add was tested directly, as the edge term of the channel minus that of the embedding refinement on the 32 units that carry both: +0.0010, unresolved.

*Answer for this section.* The gain of a transition-built graph comes from giving each KC an input of its own, which a random graph of the same size supplies; averaged over corpora, its edges are equivalent to zero within ±0.003 at the embedding entry point of the probe and of simpleKT, and on first attempts add a small resolved amount only in the state channel.

## S27.6.4 What the KC-specific input supplies, and seed averaging (former Section 6.4)

If mixing only passed on components the learner's state is already conditioned on, a table that is never trained should not do as well. On the ten design corpora it does: mixing a frozen random table over the Erdős--Rényi graph gains as much over uniform mixing as the learned table (+0.0035), and a fixed random vector per KC with no graph gains a similar amount (+0.0042); with the maps of (3) frozen, the random vector is equivalent to the control. Capacity explains the design-corpus gain at least as well: the control with every width doubled gains +0.0035 on first attempts, and a second trainable KC table +0.0060. This reading did not replicate on the held-out corpora, where the random code added +0.0005 and the support graph stayed +0.0016 above it on all ten units (Section 6.8). That *a random graph of the same size* comes close to the support graph holds at both working entry points of the probe and in the replication; that *a random code without a graph* matches it holds on the design corpora only. The mechanism of the KC-specific-input gain is therefore unresolved. Two readings remain compatible with all of the data: added capacity, which the doubled-width control matches on the design corpora, and a variance-reducing effect of mixing, for which the seed analysis below gives direct evidence. The random-code reading, which would say that any fixed KC-specific vector suffices, failed its held-out test. No experiment here separates capacity from variance reduction.

*Seed averaging.* Averaging the predictions of three seeds of each model, on the 13 three-seed units with prediction files, raises the control's first-attempt AUC by +0.0100 and the graph model's by +0.0076. Between the two ensembles the graph still adds +0.0024 (6 of 9 corpora), about half its single-seed gain on the same units (+0.0048), so part of what the graph adds to one model is what averaging also supplies. A direct check agrees: with the graph, the standard deviation over seeds of a first-attempt prediction falls from 0.0565 to 0.0510 (9 of 9 corpora; Wilcoxon *p* = 0.004; Section S19.4 of Online Resource 5). The two interventions add up rather than substitute: an ensemble of three triples the cost of training and prediction, the graph costs one construction, and the graph still adds about 0.002 to the ensemble. A single model with every width doubled, at closer cost, gains +0.0035, about as much as the graph and less than the ensemble. Seed averaging is the larger of the two effects measured here.

*Answer for this section.* Most of the graph's gain is what any sparse graph gives each KC, an input of its own; why that helps, whether through capacity or through lower variance, is left open, and averaging retrained models helps more.

## S27.6.5 Graphs that carry information the tracer lacks: transfer, authored structures, Q-matrix (former Table 5)

*How good is a graph from a few hundred learners?* A median 87% of the edges of the 10% graphs are also edges of *G*~100~, but they contain only 13% of its edges (Table S14.3 of Online Resource 4). A small edge term at 10% could reflect a graph that misses most relations, so Table 5 gives the tracer graphs that carry more than its own learners show.

**Table 5** Graphs that carry information the tracer lacks, first attempts, 10% of the training learners

  -------------------------------------------------------------------------------------------------------------------------------
  Graph, comparison                                                              First att.   \>0     95% interval       MDE
  ------------------------------------------------------------------------------ ------------ ------- ------------------ --------
  *Graph of all training learners (G*~100~*), ten corpora, one subsample each*                                           

  *G*~100~ − *G*                                                                 −0.0011      3/10    −0.0026, +0.0005   0.0024

  *G*~100~ − DP(*G*~100~)                                                        +0.0007      6/10    −0.0016, +0.0030   0.0037

  *Authored KC--KC structures, one corpus each*                                                                          

  Junyi log-built graph *G* − its rewiring (20 subsamples)                       +0.0045      15/20   +0.0019, +0.0071   0.0036

  Junyi prerequisite map − its rewiring (20 subsamples)                          +0.0034      17/20   +0.0018, +0.0050   0.0023

  Junyi prerequisite map − *G* (20 subsamples)                                   +0.0003      11/20   −0.0017, +0.0024   0.0029

  DBE-KT22 instructor relations − their rewiring (5)                             −0.0012      2/5     −0.0045, +0.0022   0.0045

  XES3G5M KC routes − their rewiring (5)                                         +0.0006      4/5     −0.0006, +0.0019   0.0017

  *Question--KC structure, item-level probe, seven corpora*                                                              

  Q-matrix − size-preserving random Q-matrix, first attempts at a question       +0.0074      6/7     +0.0011, +0.0137   0.0085

  Q-matrix − size-preserving random Q-matrix, first attempts at a KC             +0.0089      6/7     −0.0025, +0.0202   0.0154

  KC graph on the Q-matrix: *G* − DP(*G*)                                        −0.0007      4/7     −0.0027, +0.0012   0.0033
  -------------------------------------------------------------------------------------------------------------------------------

Update budget, graph in the embedding refinement. \>0: units (corpora or subsamples) with a positive difference. Interval: the widest of the available methods, as stated in Section 5.5 (ordinary least squares over the ten units for *G*~100~; *t* over subsamples for the authored structures; *t* over corpora for the item level, where it is wider than the mixed-model and bootstrap intervals). MDE: minimum detectable effect at 80% power, *t*-based. Authored relations without a direction (DBE-KT22, XES3G5M routes) are oriented by the order in which learners meet the KCs. Other constructions of the KC graph, partial perturbations of the Q-matrix and the complete table: Table S26.5 of Online Resource 5.

*Transfer.* *G*~100~, with about six times as many edges as the subsample's graph, does not help the probe trained on 10% more than its own graph does (−0.0011; 3 of 10 corpora above), which rules out an advantage of *G*~100~ as large as the graph's whole gain but not one of 0.001; its edges over their own rewiring (+0.0007, MDE 0.0037) are uninformative about edge effects of the sim-DBE size. Two further constructions with as many edges as the support graph, the conditional-influence graph of a trained DKT and a co-performance graph, are not above an Erdős--Rényi graph of the same size either (+0.0008 and −0.0005; Table S26.5), so the null is not specific to one construction.

*Authored structures.* The published Junyi prerequisite map is the comparison closest to what a platform would build, and on the corpus that resembles the worlds where true edges were detected (Section 6.1). Over five subsamples it was +0.0045 above its own rewiring, with an interval (−0.0009 to +0.0099) that could neither confirm nor exclude an effect of the sim-DBE-mix size. With 20 subsamples the comparison is decided: the map's edges add +0.0034 on first attempts over its rewiring (17 of 20 subsamples above; *t* interval +0.0018 to +0.0050; MDE 0.0023), and +0.0013 on all predictions (+0.0005 to +0.0021). The 15 new subsamples alone give +0.0030 (13 of 15; +0.0013 to +0.0048), so the result does not rest on the five that prompted the extension. The log-built graph was run on the same 15 subsamples so that the two could be compared. Its edges, unresolved over the first five (+0.0014), add +0.0045 over 20 (15 of 20 above; +0.0019 to +0.0071), and the map is not above the log-built graph: +0.0003 (11 of 20; −0.0017 to +0.0024), equivalent within ±0.003. On Junyi, then, edges matter a little whether they are authored or built from transitions, which is expected because 15% of the log-built edges are map edges and 86% lie inside one topic (below). Both effects lie between the edge effects of true prerequisites in sim-DBE (+0.0027) and sim-DBE-mix (+0.0072) at the same training size, on a corpus whose learners meet KCs out of order about as often as in sim-DBE-mix and with a cost in accuracy (Section 6.1); both are below the AUC changes that move decisions measurably (Section 5.5). Two cautions apply. The 15 subsamples were added after the first five had been seen, and the intervals are over training subsamples within one split of the test learners, which the second split of Section 6.2 shows can move a single corpus's term by about 0.004. On DBE-KT22 the instructor relations are −0.0012 against their rewiring, and on XES3G5M the KC routes published with the corpus (leaf KCs that share a parent node, chained in curriculum order) are +0.0006; neither is resolved on first attempts, and the XES3G5M routes are above their rewiring on all predictions (+0.0007, +0.0001 to +0.0013).

*Why XES3G5M is not a counterexample.* XES3G5M learners meet a KC before its route predecessor in 75% of first attempts, more often than on Junyi, yet its routes add little. The contrast is the reason: on XES3G5M such first attempts are answered correctly as often as the others (76.8% against 76.8% when the predecessor has been attempted, 76.4% against 83.6% when it has been passed), whereas on Junyi they are answered correctly 62% of the time against 79% and 82%. A route predecessor that a learner can skip at no cost in accuracy is not a prerequisite in the sense the worlds simulate, so XES3G5M fits the pattern of Section 6.1, in which the share alone did not decide. On DBE-KT22 the instructor relations are oriented by first encounter, which makes their unattempted share small by construction (5.6%).

*Question--KC structure behaves differently.* In the item-level probe (Section 5.4), the real Q-matrix is +0.0074 above a size-preserving random Q-matrix on first attempts at a question (6 of 7 corpora; widest interval +0.0011 to +0.0137), and a 20% perturbation of it is resolved on the same outcome (+0.0029, +0.0003 to +0.0055). On first attempts at a KC the difference is larger, +0.0089, but its widest interval, over corpora, includes zero (−0.0025 to +0.0202), so by the rule of Section 5.5 it is not resolved. A KC graph on top of the Q-matrix does not beat its own rewiring (−0.0007). The protocol thus resolves errors in which observations are assigned to the wrong KC, at the level of the question; because a permuted Q-matrix corrupts the KC model itself, the contrast does not show what a KC--KC graph would do if its edges were equally consequential (Section S25.2).

*What curriculum order explains.* The support graph records transitions, and two checks show how much of it is curriculum order (Table S26.7 of Online Resource 5). A median 50% of the edges of the 10% graphs (33% to 76% by corpus) are among the most frequent first-encounter successions of the same learners, the pairs of new KCs met one after the other, against about 0% for an Erdős--Rényi graph of the same size. Where the release names curriculum units, 13% to 97% of the edges lie inside one unit (86% to 97% on Junyi, Bridge to Algebra, Statics 2011 and EdNet), and first-encounter succession or a shared unit together explain 95% of the edges on Junyi and more than 95% on EdNet, Bridge to Algebra and Statics 2011. On Junyi, 15% of the edges of the 10% graph are edges of the published map in the same direction, and every one of those is also a first-encounter succession or lies inside one topic. On the corpora without units, 24% to 62% of the edges are explained by neither check; they are not a different kind of evidence, because the edge term is null on these corpora as well. Log-built edges mostly record the order in which content is met and the unit it belongs to.

*Answer for this section.* Graphs from many more learners and other constructions add nothing above their rewirings at the levels the data can resolve, and question--KC structure does; on Junyi, both the log-built graph and the authored map add a few thousandths above their rewirings, and the authored map adds nothing over the log-built graph.

## S27.6.6 Next-KC decisions on the real corpora under judges without structure between KCs (former Table 6, Fig. 6)

Accuracy at the 0.5 threshold, RMSE and calibration move as little as AUC: at 10% the graph changes accuracy by +0.0010 and lowers RMSE by 0.0009. Whether such differences change what a tutor does was measured offline: for up to 400 test learners at positions 10, 25, 50, 100 and 150 of their logs, the decision models at 25% of the training learners scored every KC the learner had not yet attempted, and the target and gain rules of Section 4.5 chose the next KC. The primary question is whether the graph changes the *quality* of the choice; whether it changes the *identity* of the choice is secondary, because two equally good models can pick different KCs when many are nearly tied.

*Quality of the choice.* Under the causal PFA simulator, which uses only answers before the decision and learns per KC, the graph lowers the regret of the target rule by 0.0024 (95% interval −0.0069 to +0.0021) over all unattempted KCs, against a seed standard deviation of 0.0042, and lowers the shortfall of the gain rule by 0.0049 (−0.0101 to +0.0003; lower on 8 of 10 corpora), against a seed standard deviation of 0.0126 (Table 6). Within the curriculum window both effects are near zero. Under the three simulators fitted to whole logs, with three seeds of each model, the graph lowers target-rule regret by 0.0019 to 0.0026, a third to two fifths of one seed standard deviation (0.0058 to 0.0081; Section S20 of Online Resource 5). Averaging three seeds lowers regret by more than the graph: −0.0072 for the control, against −0.0026 for the graph, under the Rasch learner. By every simulator, the graph improves the choice by a fraction of what retraining changes it.

*Are the choices interchangeable?* If seeds disagreed only among candidates of equal quality, instability would not matter. Under the causal PFA simulator they mostly do not: a target-rule choice over all unattempted KCs is acceptable (regret at most 0.01) in 9.6% of decisions for the control and 9.9% for the graph model, against 5.4% for a random candidate, and both seeds choose acceptably at only 2.2% of decision points. Within the curriculum window the shares are 26% against 14% for a random candidate, and both seeds choose acceptably at 11%. The gain rule's choices are acceptable 5 to 7% of the time over all candidates, two to three times the rate of a random candidate. The tracers choose better than chance, but most of their choices, and most of their disagreements, lie outside the set this simulator would accept.

**Table 6** Next-KC decisions on the real corpora at 25% of the training learners: quality of the choice under the causal PFA simulator, and agreement between models

  ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Rule, candidate set                   Graph − control \[95% interval\]   Seed SD   Acceptable: control / graph / random   Same KC: seeds / crossed   Both seeds acceptable
  ------------------------------------- ---------------------------------- --------- -------------------------------------- -------------------------- -----------------------
  Target, all unattempted (202 cand.)   −0.0024 \[−0.0069, +0.0021\]       0.0042    0.096 / 0.099 / 0.054                  0.052 / 0.055              0.022

  Target, curriculum window (10)        −0.0012 \[−0.0068, +0.0044\]       0.0059    0.256 / 0.260 / 0.145                  0.210 / 0.225              0.107

  Gain, all unattempted (202)           −0.0049 \[−0.0101, +0.0003\]       0.0126    0.051 / 0.068 / 0.020                  0.179 / 0.197              0.019

  Gain, curriculum window (10)          −0.0011 \[−0.0042, +0.0020\]       0.0040    0.242 / 0.262 / 0.169                  0.273 / 0.265              0.130
  ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Mean over ten corpora; subsample 0; decision models with saved weights: two seeds of the empty-graph control and the support graph at both entry points with the first seed. Graph − control: difference in mean regret (target rule) or shortfall (gain rule) between the graph model and the control with the same seed; negative favors the graph; *t* interval over corpora. Seed SD: root mean square over corpora of the difference between the two control seeds divided by √2. Acceptable: share of decisions whose regret or shortfall is at most 0.01; random: expected share for a candidate drawn uniformly. Same KC: share of decisions on which the two control seeds, or the graph model and the control with the other seed (crossed), choose the same KC. Both seeds acceptable: share of decision points at which both control seeds choose acceptably. Agreement with three seeds per model, the stabilized rule, ensembles and the unit set: Table S26.3 of Online Resource 5.

*Agreement.* Two seeds of the control choose the same KC in 4.6% of target-rule decisions over all unattempted KCs (three seeds per model), and graph and control with seeds crossed in 4.8%: the graph changes the choice no more often than a new seed (Fig. 6a). Relative to chance, κ ranges from 0.001 on Junyi to 0.16 on Eedi. The low agreement comes from near-ties, about seven candidates within 0.01 of a model's best predicted value. Candidate sets a tutor would use help only partly: within the curriculum window two seeds agree in 21.6% (chance 10%), within the current and next unit in 19.1%. The gain rule is about three times as stable, 17.9% over all candidates, and the graph again changes its choice no more than a new seed (19.7% crossed). Pairs that share their initial weights agree in 8.1%, so a comparison without crossed seeds would read shared initialization as an effect of the graph.

*What a system can do about it.* Three remedies were measured. Averaging three seeds raises target-rule agreement to 12.3%, 2.6 times the single-seed rate, and lowers regret by more than the graph does. A deterministic tie-break among near-ties by curriculum order (Algorithm 4) raises seed agreement to 6.8% and 9.4% for tolerances 0.01 and 0.02, without making the choice better. Acting on a set rather than on one KC is the third: the five candidates closest to the target overlap by 12% between two seeds over all unattempted KCs. The quality results above say which of these matters. A system does not need the same KC from every retraining, but it does need choices that are acceptable under a credible learner model, and the tracers here deliver that only somewhat more often than chance. Stability of quality, not of identity, is the property to test, and averaging retrained models is the remedy that improved both.

*A rule without a tracer.* The KC-rate rule, which scores each candidate by its proportion correct among training learners, is a baseline the tracers do not clearly beat under simulators whose success probabilities are dominated by KC difficulty: under the Rasch and global-practice simulators it is level with the tracers under the target rule and better than the mean tracer under the easiest rule on all ten corpora at every size (Table S26.2 of Online Resource 5). Under the MIRT learner, whose KC orderings differ between learners, the tracers have the lower mean target-rule regret, driven by two corpora. Under the causal PFA simulator, which uses no answer after the decision, the two are level as well: over all unattempted KCs the KC rate's target-rule regret is 0.106 against 0.097 for the tracers (lower on 5 of 10 corpora), within the curriculum window 0.070 against 0.077 (lower on 7 of 10). A learner model that is to be credited with personalizing choices should therefore be compared with this rule, not only with other tracers.

*Regret against AUC over a wide range* (Fig. 6b). Over 28 decision models per corpus trained at 5%, 25% and 100% of the learners, the regret of the target rule falls by 0.27 per unit of first-attempt AUC under the Rasch learner (95% interval 0.10 to 0.45) and by 0.07 under the global-practice simulator (−0.05 to 0.20). At the Rasch slope, lowering regret by one seed standard deviation takes about 0.026 AUC, several times the graph's gain; the graph's measured effect on regret (−0.0026) is about three times what its AUC gain predicts, so its effect on decisions is better measured directly (Section S25.3).

![Two panels. Left: grouped bars of the share of decisions in which two models choose the same next KC, for the target rule, the stabilized rule at two tolerances and the easiest-KC rule, for two seeds of the control, graph and control with seeds crossed, and graph and control with shared initial weights. Right: scatter of the regret of the target rule against first-attempt AUC, both centred within corpus, for the Rasch learner and the global-practice simulator, with a fitted negative slope under the Rasch learner and a slope near zero under the global-practice simulator.](media/rId64.png){width="6.26in" height="2.4145713035870515in"} 

**Fig. 6** Next-KC decisions on the real corpora. (a) Agreement of the choices of two models at 25% of the training learners, mean over ten corpora (Table 6). (b) Regret of the target rule against first-attempt AUC for the 28 decision models of each corpus, both centred within corpus; lines: slopes with corpus fixed effects (Rasch learner −0.27, global-practice simulator −0.07 per unit of AUC). Marker shapes distinguish the series in grayscale.

*Answer for this section.* On the real corpora the graph changes which KC a tutor would offer no more than retraining does, and improves the quality of that choice, judged by four simulators, by a fraction of one seed standard deviation.

## S27.6.7 Closed loop in the gated worlds under four rules (former Section 6.7 and Table 7)

The simulators of Section 6.6 cannot reward a correct prerequisite graph. Table 7 asks the question in sim-DBE, sim-DBE-mix and sim-A09, where learning a KC requires its prerequisites. Every tracer row averages the 24 tracers of a world, and intervals are over the six training cells (three subsamples, two sizes), so they include training variability. The frontier and gain rules and the oracle gate were specified after closed-loop results of the target rule had been seen; the conclusions drawn from them are hypotheses for an online study, not tested design rules.



Over 40 steps the learning oracle masters 7.8, 7.8 and 8.8 KCs net in sim-DBE, sim-DBE-mix and sim-A09, about 0.2 KC per step. The regret oracle loses mastery (−2.41, −2.40 and −1.71), because the KC whose true success is closest to 0.65 is always a mastered one, so it practises what is already known while other KCs are forgotten; a learner who practised nothing would lose 2.51, 2.50 and 1.81 KCs to forgetting, which is why many policies end below zero in the DBE-based worlds. Random choice reaches −0.62, −0.65 and 0.89. Effects below are in net KCs over the 40 steps; dividing by 0.2 gives the number of learning-oracle steps they are worth, so an effect of +0.3 KC equals about one and a half steps of the best possible policy.



The target rule reaches −0.47, −0.45 and 0.40 without a gate, close to or below random choice. The frontier rule does worse (−1.33, −1.42 and −0.56): with guess rates up to 0.35, a prediction below 0.8 does not mark an unmastered but learnable KC. The gain rule is the best tracer-based rule without a gate in every world: 0.06, 0.23 and 0.93, +0.53, +0.67 and +0.53 above the target rule, the equivalent of about three learning-oracle steps. It is above random choice in the DBE-based worlds and level with it in sim-A09, and every policy stays far below the learning oracle.



*The passed gate and the target rule.* With the target rule, the true graph as a passed gate removes most choices made before prerequisites are mastered (blocked choices fall from 15%, 12% and 52% to 2%, 1% and 1%), and against a rewired gate it adds +0.30, +0.17 and +0.14, resolved in all three worlds. Against no gate the effect is +0.13, +0.01 and +0.58, because a rewired gate itself costs mastery in the DBE-based worlds. Given to the tracer instead, *G*\* changes the target rule's net mastery by +0.08, +0.11 and +0.03 against the empty graph as input.

*The passed gate and the gain rule.* With the gain rule, the passed gate on the true graph changes net mastery by −0.16 (−0.25 to −0.07) in sim-DBE, −0.24 (−0.36 to −0.12) in sim-DBE-mix and +0.24 (−0.10 to +0.58) in sim-A09 against no gate. This loss could come from the mastery criterion rather than from the graph: a KC whose prerequisites are mastered but not yet answered correctly twice in a row stays closed.

*The oracle gate separates the graph from the criterion.* Opening a KC exactly when its true prerequisites are truly mastered tests this. Under the oracle gate the gain rule gains +0.08 (+0.04 to +0.13; 6 of 6 cells) in sim-DBE, +0.07 (+0.02 to +0.12; 5 of 6) in sim-DBE-mix and +0.44 (+0.04 to +0.84; 5 of 6) in sim-A09 over no gate, and +0.24, +0.30 and +0.20 over the passed gate on the same graph. The target rule gains more: +0.39, +0.25 and +0.73 over no gate. The graph's edges carry this effect, not the gate's degrees: the oracle gate on *G*\* is above the oracle gate on DP(*G*\*) by +0.57 and +0.40 KCs for the target rule and +0.11 and +0.12 for the gain rule in the DBE-based worlds and by +0.36 and +0.40 in sim-A09, all six intervals excluding zero. A correct graph therefore helps both rules as a gate when mastery is judged well; judging it from two correct answers in a row costs about as much as the gate gains for the gain rule. Given to the tracer as input, *G*\* raises the gain rule's net mastery by +0.28 (+0.18 to +0.38) in sim-DBE, by 0.00 in sim-DBE-mix and by −0.15 in sim-A09, and its advantage over DP(*G*\*) as input is not resolved in any world. In these worlds the graph does more as a constraint on the decision than as an input to the tracer, and how much it does depends on the rule and on how mastery is judged.



Gating does not help every rule: the KC-rate rule loses mastery with the passed gate on the true graph in sim-DBE (−1.01 against −0.19 without a gate) and does best in sim-A09 when gated by the log-built *G*~100~ (1.81 KCs), whose curriculum order the true graph of that world shares. In sim-DBE-mix no KC is ever open under *G*~100~, so that gate is degenerate there and its rows equal the ungated ones (Section S25.4). The worlds show what a correct graph can do in a decision, not how often real learning is governed that way.

**Table 7** Decisions in simulated worlds where learning a KC requires its prerequisites (40 adaptive steps, 500 learners): net KCs mastered, and in parentheses the share of choices blocked by an unmastered true prerequisite

  -----------------------------------------------------------------------------------------------------------------------------------------------------
  Policy                                                                     sim-DBE                  sim-DBE-mix              sim-A09
  -------------------------------------------------------------------------- ------------------------ ------------------------ ------------------------
  *References (no tracer)*                                                                                                     

  Random choice                                                              −0.62                    −0.65                    0.89

  Curriculum walk continued                                                  −1.01                    −0.99                    0.69

  Regret oracle                                                              −2.41                    −2.40                    −1.71

  Learning oracle                                                            7.78                     7.79                     8.83

  *Target rule (24 tracers)*                                                                                                   

  no gate                                                                    −0.47 (15%)              −0.45 (12%)              0.40 (52%)

  passed gate *G*\*                                                          −0.34 (2%)               −0.43 (1%)               0.97 (1%)

  passed gate DP(*G*\*)                                                      −0.64 (9%)               −0.61 (5%)               0.83 (0%)

  gate *G*~100~ of the logs                                                  −1.71 (26%)              −0.45 (12%)              0.16 (67%)

  oracle gate *G*\*                                                          −0.07 (0%)               −0.19 (0%)               1.13 (0%)

  oracle gate DP(*G*\*)                                                      −0.64 (13%)              −0.60 (10%)              0.77 (7%)

  no gate, tracer input ∅ (6 tracers)                                        −0.52 (16%)              −0.50 (12%)              0.40 (54%)

  no gate, tracer input *G*\* (6 tracers)                                    −0.44 (14%)              −0.39 (11%)              0.43 (50%)

  no gate, tracer input DP(*G*\*) (6)                                        −0.43 (15%)              −0.46 (12%)              0.36 (52%)

  *Frontier rule (24 tracers)*                                                                                                 

  no gate                                                                    −1.33 (7%)               −1.42 (6%)               −0.56 (32%)

  passed gate *G*\*                                                          −1.33 (2%)               −1.40 (1%)               −0.16 (1%)

  *Gain rule (24 tracers)*                                                                                                     

  no gate                                                                    0.06 (8%)                0.23 (9%)                0.93 (68%)

  passed gate *G*\*                                                          −0.10 (1%)               −0.01 (0%)               1.17 (1%)

  passed gate DP(*G*\*)                                                      −0.08 (4%)               0.00 (2%)                1.04 (0%)

  oracle gate *G*\*                                                          0.14 (0%)                0.29 (0%)                1.37 (0%)

  oracle gate DP(*G*\*)                                                      0.03 (5%)                0.17 (5%)                0.97 (9%)

  no gate, tracer input ∅ (6 tracers)                                        −0.08 (7%)               0.24 (8%)                0.97 (65%)

  no gate, tracer input *G*\* (6 tracers)                                    0.20 (7%)                0.23 (7%)                0.83 (68%)

  no gate, tracer input DP(*G*\*) (6)                                        0.00 (9%)                0.22 (9%)                1.02 (69%)

  *KC-rate rule (no tracer)*                                                                                                   

  gate none                                                                  −0.19 (14%)              −0.33 (15%)              0.88 (75%)

  passed gate *G*\*                                                          −1.01 (1%)               −0.77 (5%)               1.54 (0%)

  passed gate DP(*G*\*)                                                      −0.81 (6%)               −0.91 (10%)              1.30 (3%)

  gate *G*~100~ of the logs                                                  −1.63 (8%)               −0.33 (15%)              1.81 (57%)

  *Effects on net mastered, mean \[95% interval over six training cells\]*                                                     

  Passed gate *G*\* − passed gate DP(*G*\*), target rule                     +0.30 \[+0.20, +0.41\]   +0.17 \[+0.10, +0.25\]   +0.14 \[+0.02, +0.26\]

  Passed gate *G*\* − no gate, target rule                                   +0.13 \[−0.05, +0.31\]   +0.01 \[−0.10, +0.12\]   +0.58 \[+0.24, +0.92\]

  Passed gate *G*\* − passed gate DP(*G*\*), gain rule                       −0.02 \[−0.11, +0.07\]   −0.01 \[−0.04, +0.02\]   +0.13 \[−0.04, +0.31\]

  Passed gate *G*\* − no gate, gain rule                                     −0.16 \[−0.25, −0.07\]   −0.24 \[−0.36, −0.12\]   +0.24 \[−0.10, +0.58\]

  Input *G*\* − empty, gain rule, no gate                                    +0.28 \[+0.18, +0.38\]   0.00 \[−0.20, +0.19\]    −0.15 \[−0.37, +0.07\]

  Gain rule − target rule, no gate                                           +0.53 \[+0.37, +0.68\]   +0.67 \[+0.23, +1.12\]   +0.53 \[+0.22, +0.84\]

  Oracle gate *G*\* − no gate, target rule                                   +0.39 \[+0.28, +0.51\]   +0.25 \[+0.22, +0.29\]   +0.73 \[+0.44, +1.03\]

  Oracle gate *G*\* − no gate, gain rule                                     +0.08 \[+0.04, +0.13\]   +0.07 \[+0.02, +0.12\]   +0.44 \[+0.04, +0.84\]

  Oracle gate *G*\* − oracle gate DP(*G*\*), target rule                     +0.57 \[+0.48, +0.65\]   +0.40 \[+0.30, +0.50\]   +0.36 \[+0.24, +0.48\]

  Oracle gate *G*\* − oracle gate DP(*G*\*), gain rule                       +0.11 \[+0.07, +0.16\]   +0.12 \[+0.07, +0.18\]   +0.40 \[+0.21, +0.59\]

  Oracle gate *G*\* − passed gate *G*\*, gain rule                           +0.24 \[+0.13, +0.36\]   +0.30 \[+0.20, +0.40\]   +0.20 \[+0.09, +0.31\]
  -----------------------------------------------------------------------------------------------------------------------------------------------------

Net mastered: KCs mastered after the 40 adaptive steps minus before them; a learner who practised nothing would lose 2.51, 2.50 and 1.81 KCs to forgetting over the same steps (of 32.6, 32.5 and 23.5 mastered after the warm-up). Regret oracle: KC whose true success is closest to 0.65. Learning oracle: unmastered KC most likely to be learned at this step. Target rule: predicted success closest to 0.65; frontier rule: highest predicted success below 0.8; gain rule: largest predicted increase of the KC's own success after one practice step (one-step rollout of the tracer). Tracers: the probe trained on 10% and 25% of the learners, subsamples 0--2, with the empty graph, *G*, *G*\* or DP(*G*\*) as input (24 per world); input rows average the six tracers with that input. Passed gate: candidates restricted to KCs whose prerequisites in the gate graph the learner has passed (two correct answers in a row); oracle gate: whose prerequisites the simulated learner has truly mastered; if none is open, all KCs. In sim-DBE-mix no KC is ever open under *G*~100~, so that gate is degenerate there. All policies see the same random draws until their choices differ. Frustration, regret and every tracer: Section S21 of Online Resource 5.

*Answer for this section.* Where prerequisites govern learning, a correct graph improves decisions more as a gate than as a tracer input, for both rules once mastery is judged correctly, and a rule that targets predicted learning gain does better than a target-difficulty rule; every policy stays far below an oracle.


# S27.7 Agreement within the near-tie set, decision points and seed standard deviations

**Table S27.7** Target rule over all unattempted KCs at 25% of the training learners, subsample 0 (`r26_neartie.py`). Same: both models choose the same KC; in band: the second model's choice lies in the first model's band of near-ties {k : |p(k) − 0.65| ≤ min + ε}, averaged over both orders; chance: the expected in-band share for a uniformly drawn candidate. Seeds: three pairs of control seeds; crossed: six pairs of graph and control seeds.

| Corpus | Pairs, ε | Same | In band | Band size | Chance in band | Candidates |
|---|---|---|---|---|---|---|
| assist09 | seeds|0.01 | 0.018 | 0.080 | 4.6 | 0.045 | 104 |
| assist09 | crossed|0.01 | 0.025 | 0.080 | 4.6 | 0.044 | 104 |
| assist09 | seeds|0.02 | 0.018 | 0.137 | 8.2 | 0.079 | 104 |
| assist09 | crossed|0.02 | 0.025 | 0.137 | 8.1 | 0.078 | 104 |
| assist12 | seeds|0.01 | 0.006 | 0.066 | 11.1 | 0.045 | 249 |
| assist12 | crossed|0.01 | 0.009 | 0.065 | 10.9 | 0.044 | 249 |
| assist12 | seeds|0.02 | 0.006 | 0.119 | 21.0 | 0.084 | 249 |
| assist12 | crossed|0.02 | 0.009 | 0.117 | 20.5 | 0.083 | 249 |
| assist15 | seeds|0.01 | 0.019 | 0.074 | 4.4 | 0.047 | 94 |
| assist15 | crossed|0.01 | 0.021 | 0.079 | 4.4 | 0.047 | 94 |
| assist15 | seeds|0.02 | 0.019 | 0.126 | 7.7 | 0.082 | 94 |
| assist15 | crossed|0.02 | 0.021 | 0.136 | 7.8 | 0.082 | 94 |
| assist17 | seeds|0.01 | 0.140 | 0.192 | 2.0 | 0.031 | 68 |
| assist17 | crossed|0.01 | 0.164 | 0.215 | 2.0 | 0.030 | 68 |
| assist17 | seeds|0.02 | 0.140 | 0.243 | 3.0 | 0.046 | 68 |
| assist17 | crossed|0.02 | 0.164 | 0.270 | 2.9 | 0.046 | 68 |
| junyi | seeds|0.01 | 0.003 | 0.040 | 21.7 | 0.032 | 683 |
| junyi | crossed|0.01 | 0.002 | 0.042 | 22.2 | 0.033 | 683 |
| junyi | seeds|0.02 | 0.003 | 0.078 | 41.8 | 0.061 | 683 |
| junyi | crossed|0.02 | 0.002 | 0.082 | 43.0 | 0.063 | 683 |
| algebra05 | seeds|0.01 | 0.013 | 0.041 | 3.5 | 0.034 | 101 |
| algebra05 | crossed|0.01 | 0.016 | 0.051 | 3.6 | 0.035 | 101 |
| algebra05 | seeds|0.02 | 0.013 | 0.074 | 6.0 | 0.059 | 101 |
| algebra05 | crossed|0.02 | 0.016 | 0.084 | 6.1 | 0.061 | 101 |
| eedi | seeds|0.01 | 0.179 | 0.242 | 2.4 | 0.049 | 50 |
| eedi | crossed|0.01 | 0.150 | 0.208 | 2.4 | 0.049 | 50 |
| eedi | seeds|0.02 | 0.179 | 0.308 | 3.9 | 0.079 | 50 |
| eedi | crossed|0.02 | 0.150 | 0.267 | 3.9 | 0.079 | 50 |
| ednet | seeds|0.01 | 0.064 | 0.146 | 5.3 | 0.046 | 120 |
| ednet | crossed|0.01 | 0.067 | 0.159 | 5.3 | 0.046 | 120 |
| ednet | seeds|0.02 | 0.064 | 0.221 | 9.6 | 0.082 | 120 |
| ednet | crossed|0.02 | 0.067 | 0.242 | 9.5 | 0.082 | 120 |
| bridge06 | seeds|0.01 | 0.003 | 0.031 | 12.3 | 0.025 | 483 |
| bridge06 | crossed|0.01 | 0.002 | 0.030 | 12.6 | 0.026 | 483 |
| bridge06 | seeds|0.02 | 0.003 | 0.055 | 23.5 | 0.049 | 483 |
| bridge06 | crossed|0.02 | 0.002 | 0.058 | 24.1 | 0.050 | 483 |
| statics11 | seeds|0.01 | 0.016 | 0.051 | 2.6 | 0.038 | 70 |
| statics11 | crossed|0.01 | 0.021 | 0.057 | 2.5 | 0.037 | 70 |
| statics11 | seeds|0.02 | 0.016 | 0.076 | 4.3 | 0.061 | 70 |
| statics11 | crossed|0.02 | 0.021 | 0.087 | 4.1 | 0.060 | 70 |
| _mean | seeds|0.01 | 0.046 | 0.096 | 7.0 | 0.039 | 202 |
| _mean | crossed|0.01 | 0.048 | 0.099 | 7.0 | 0.039 | 202 |
| _mean | seeds|0.02 | 0.046 | 0.144 | 12.9 | 0.068 | 202 |
| _mean | crossed|0.02 | 0.048 | 0.148 | 13.0 | 0.068 | 202 |

Decision points with at least two candidates (all unattempted KCs; earlier real-data analysis, results_r25/pfa_sim.json): ASSISTments 2009 1,006; 2012 1,418; 2015 899; 2017 1,378; Junyi 1,190; Algebra 2005 449; Eedi 1,811; EdNet 1,069; Bridge to Algebra 1,219; Statics 2011 377. Seed standard deviation of decision quality (root mean square over corpora): causal PFA judge, target rule 0.0042 over all candidates and 0.0059 within the curriculum window, gain rule 0.0126 and 0.0040; Rasch, global-practice and MIRT judges, target rule, 0.0058 to 0.0081 (Section S20 of Online Resource 5).

# S27.8 Mixed-model intervals with t quantiles

**Table S27.8** Mixed-model 95% intervals with normal and with t quantiles (corpora − 1 degrees of freedom), and the two one-sided tests at ±0.003 with all three methods (`r26_stats.py mixed_t`)

| Term | Estimate | 95% normal | 95% t | TOST ±0.003, normal | TOST ±0.003, t | Largest 95% upper bound with t |
|---|---|---|---|---|---|---|
| E edges: support_emb - dp_emb | test_auc_first | +0.0008 | -0.0012, +0.0027 | -0.0015, +0.0030 | yes | yes | +0.0030 |
| E edges: support_emb - dp_emb | test_auc | +0.0013 | +0.0004, +0.0021 | +0.0003, +0.0023 | yes | yes | +0.0023 |
| E total: support_emb - empty | test_auc_first | +0.0036 | +0.0016, +0.0057 | +0.0012, +0.0060 | no | no | +0.0070 |
| E total: support_emb - empty | test_auc | +0.0027 | +0.0010, +0.0043 | +0.0008, +0.0046 | no | no | +0.0046 |
| both total: support - empty | test_auc_first | +0.0038 | +0.0022, +0.0054 | +0.0020, +0.0056 | no | no | +0.0070 |
| both total: support - empty | test_auc | +0.0021 | +0.0005, +0.0037 | +0.0003, +0.0040 | no | no | +0.0040 |
| E degrees: dp_emb - er_emb | test_auc_first | +0.0003 | -0.0018, +0.0025 | -0.0021, +0.0028 | yes | yes | +0.0034 |
| E degrees: dp_emb - er_emb | test_auc | +0.0003 | -0.0008, +0.0013 | -0.0010, +0.0015 | yes | yes | +0.0015 |
| E KC input: er_emb - uniform_emb | test_auc_first | +0.0033 | +0.0012, +0.0054 | +0.0008, +0.0057 | no | no | +0.0060 |
| E KC input: er_emb - uniform_emb | test_auc | +0.0007 | -0.0004, +0.0018 | -0.0005, +0.0020 | yes | yes | +0.0020 |
| E maps: uniform_emb - empty | test_auc_first | -0.0007 | -0.0015, +0.0001 | -0.0017, +0.0002 | yes | yes | +0.0002 |
| E maps: uniform_emb - empty | test_auc | +0.0005 | -0.0001, +0.0012 | -0.0002, +0.0013 | yes | yes | +0.0013 |
| state edges: st_support - st_dp | test_auc_first | +0.0017 | +0.0008, +0.0026 | +0.0006, +0.0028 | yes | yes | +0.0028 |
| state edges: st_support - st_dp | test_auc | +0.0009 | +0.0003, +0.0014 | +0.0002, +0.0015 | yes | yes | +0.0015 |
| state total: st_support - st_empty | test_auc_first | +0.0020 | +0.0007, +0.0033 | +0.0006, +0.0035 | no | no | +0.0035 |
| state total: st_support - st_empty | test_auc | +0.0004 | -0.0002, +0.0010 | -0.0003, +0.0011 | yes | yes | +0.0011 |
| state ER: st_er - st_empty | test_auc_first | -0.0001 | -0.0007, +0.0004 | -0.0008, +0.0005 | yes | yes | +0.0005 |
| state ER: st_er - st_empty | test_auc | -0.0009 | -0.0015, -0.0003 | -0.0016, -0.0002 | yes | yes | -0.0002 |

# S27.9 Corpus-matched positive control on Junyi

PA-PFA fitted on the training learners with the published map (η~p~ = +0.282, η~a~ = -0.041). Answers drawn along every real KC sequence (6,000 learners, first 200 interactions); learner ability SD σ~θ~ = 0.0 (grid 0 to 1.1; the generated per-learner spread already exceeds the real one at σ~θ~ = 0); α~match~ = 2.27 by interpolation of the contrast on the grid below; intercept shifted so that the overall proportion correct equals the corpus's (`r26_papfa.py gen`).

**Table S27.9a** Contrast of out-of-order first attempts against the prerequisite strength α (before the intercept shift)

| α | Share with some prerequisite not passed | Correct, not passed | Correct, all passed | Contrast |
|---|---|---|---|---|
| 0.0 | 0.740 | 0.653 | 0.787 | 0.134 |
| 1.0 | 0.735 | 0.655 | 0.821 | 0.165 |
| 2.0 | 0.731 | 0.657 | 0.849 | 0.192 |
| 3.0 | 0.727 | 0.660 | 0.875 | 0.215 |
| 4.0 | 0.725 | 0.662 | 0.896 | 0.234 |
| 6.0 | 0.720 | 0.665 | 0.929 | 0.264 |

**Table S27.9b** Real Junyi and the three generated corpora

| Corpus | α | Proportion correct | First attempts correct | SD of learner proportions | Out-of-order share | Contrast |
|---|---|---|---|---|---|---|
| Real Junyi | --- | 0.831 | 0.701 | 0.155 | 0.706 | 0.198 |
| junyi_cmpc_a0 | 0.0 | 0.836 | 0.736 | 0.156 | 0.732 | 0.124 |
| junyi_cmpc_a2p27 | 2.27 | 0.829 | 0.727 | 0.171 | 0.731 | 0.201 |
| junyi_cmpc_a6 | 6.0 | 0.825 | 0.726 | 0.185 | 0.729 | 0.288 |

**Table S27.9c** Ladder on the map in the corpus-matched corpora, 10% of the training learners, five subsamples (`r26_analyse.py cmpc`)

| Corpus | Control first-att. AUC | map − ∅ | DP(map) − ∅ | map − DP(map) (edges) | edges, all predictions | G − DP(G) (log-built) |
|---|---|---|---|---|---|---|
| junyi_cmpc_a0 | 0.7275 | +0.0119 [+0.0073, +0.0165] (5/5) | +0.0100 [+0.0062, +0.0137] (5/5) | +0.0025 [-0.0001, +0.0051] (8/10) | +0.0005 [-0.0006, +0.0017] (7/10) | --- |
| junyi_cmpc_a2p27 | 0.7403 | +0.0132 [+0.0092, +0.0173] (5/5) | +0.0113 [+0.0098, +0.0128] (5/5) | +0.0019 [-0.0017, +0.0055] (3/5) | +0.0008 [-0.0012, +0.0027] (4/5) | --- |
| junyi_cmpc_a6 | 0.7581 | +0.0132 [+0.0096, +0.0168] (5/5) | +0.0114 [+0.0079, +0.0148] (5/5) | +0.0028 [+0.0001, +0.0056] (8/10) | +0.0008 [-0.0003, +0.0019] (6/10) | +0.0015 [-0.0017, +0.0047] (4/5) |

Interval: t over subsamples; in parentheses subsamples with a positive difference.

# S27.10 Cross-fitted Junyi: every unit

Units are (fold, subsample); folds 0--4, subsamples 0--2 (`r26_controls.py --fold`, `r26_analyse.py crossfit`). Table 6 of the article gives the fold means, intervals and variance components. The archived single-split design over 20 subsamples (results_r25/junyi_map_r25.json) gave map − DP(map) +0.0034 (+0.0018 to +0.0050) and G − DP(G) +0.0045 (+0.0019 to +0.0071) on first attempts.

| Fold | Subsample | ∅ first | G − ∅ | DP(G) − ∅ | map − ∅ | DP(map) − ∅ | map − DP(map) | G − DP(G) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.7508 | +0.0108 | +0.0077 | +0.0133 | +0.0069 | +0.0064 | +0.0032 |
| 0 | 1 | 0.7447 | +0.0132 | +0.0155 | +0.0092 | +0.0117 | -0.0025 | -0.0024 |
| 0 | 2 | 0.7564 | +0.0112 | +0.0071 | +0.0042 | +0.0034 | +0.0008 | +0.0041 |
| 1 | 0 | 0.7500 | +0.0153 | +0.0037 | +0.0100 | +0.0073 | +0.0027 | +0.0116 |
| 1 | 1 | 0.7447 | +0.0092 | +0.0102 | +0.0183 | +0.0074 | +0.0109 | -0.0010 |
| 1 | 2 | 0.7452 | +0.0120 | +0.0069 | +0.0051 | +0.0109 | -0.0058 | +0.0051 |
| 2 | 0 | 0.7546 | +0.0051 | +0.0075 | +0.0120 | +0.0096 | +0.0024 | -0.0023 |
| 2 | 1 | 0.7560 | +0.0171 | +0.0120 | +0.0099 | +0.0141 | -0.0043 | +0.0051 |
| 2 | 2 | 0.7598 | +0.0154 | +0.0084 | +0.0126 | +0.0052 | +0.0074 | +0.0071 |
| 3 | 0 | 0.7533 | +0.0087 | +0.0047 | +0.0096 | +0.0032 | +0.0064 | +0.0040 |
| 3 | 1 | 0.7401 | +0.0184 | +0.0201 | +0.0150 | +0.0127 | +0.0023 | -0.0018 |
| 3 | 2 | 0.7483 | +0.0185 | +0.0119 | +0.0178 | +0.0179 | -0.0001 | +0.0066 |
| 4 | 0 | 0.7502 | +0.0169 | +0.0128 | +0.0196 | +0.0152 | +0.0044 | +0.0041 |
| 4 | 1 | 0.7497 | +0.0103 | +0.0113 | +0.0189 | +0.0131 | +0.0058 | -0.0010 |
| 4 | 2 | 0.7633 | +0.0140 | +0.0139 | +0.0194 | +0.0135 | +0.0059 | +0.0000 |

# S27.11 Decisions on Junyi judged by PA-PFA: every policy

Mean loss (regret for the target rule, shortfall for the gain rule; lower is better) and the share of choices with an unpassed map prerequisite, for every decision model and gate (`r26_papfa_dec.py`). ctrl0, ctrl1: control seeds 0 and 1; graph0: support graph at both entry points; map0: the map at entry point (E). Gate dp: passed gate on the rewired map.

| α | Candidates | Rule | Policy | Mean loss | Unpassed prerequisite |
|---|---|---|---|---|---|
| 1 | all | target | ctrl0|none | 0.1315 | 0.89 |
| 1 | all | target | ctrl0|map | 0.1127 | 0.00 |
| 1 | all | target | ctrl0|dp | 0.1157 | 0.08 |
| 1 | all | target | ctrl1|none | 0.1233 | 0.89 |
| 1 | all | target | ctrl1|map | 0.0984 | 0.00 |
| 1 | all | target | ctrl1|dp | 0.1025 | 0.06 |
| 1 | all | target | graph0|none | 0.1359 | 0.89 |
| 1 | all | target | map0|none | 0.1275 | 0.90 |
| 1 | all | gain | ctrl0|none | 0.1494 | 0.99 |
| 1 | all | gain | ctrl0|map | 0.1586 | 0.00 |
| 1 | all | gain | ctrl0|dp | 0.1582 | 0.05 |
| 1 | all | gain | ctrl1|none | 0.1555 | 0.97 |
| 1 | all | gain | ctrl1|map | 0.1609 | 0.00 |
| 1 | all | gain | ctrl1|dp | 0.1625 | 0.10 |
| 1 | all | gain | graph0|none | 0.1423 | 0.97 |
| 1 | all | gain | map0|none | 0.1371 | 0.99 |
| 1 | window | target | ctrl0|none | 0.1111 | 0.92 |
| 1 | window | target | ctrl0|map | 0.1499 | 0.45 |
| 1 | window | target | ctrl0|dp | 0.1505 | 0.49 |
| 1 | window | target | ctrl1|none | 0.1045 | 0.95 |
| 1 | window | target | ctrl1|map | 0.1486 | 0.45 |
| 1 | window | target | ctrl1|dp | 0.1495 | 0.49 |
| 1 | window | target | graph0|none | 0.1192 | 0.92 |
| 1 | window | target | map0|none | 0.1147 | 0.94 |
| 1 | window | gain | ctrl0|none | 0.0531 | 0.91 |
| 1 | window | gain | ctrl0|map | 0.0613 | 0.45 |
| 1 | window | gain | ctrl0|dp | 0.0603 | 0.48 |
| 1 | window | gain | ctrl1|none | 0.0537 | 0.95 |
| 1 | window | gain | ctrl1|map | 0.0605 | 0.45 |
| 1 | window | gain | ctrl1|dp | 0.0603 | 0.49 |
| 1 | window | gain | graph0|none | 0.0537 | 0.88 |
| 1 | window | gain | map0|none | 0.0558 | 0.92 |
| 6 | all | target | ctrl0|none | 0.1322 | 0.89 |
| 6 | all | target | ctrl0|map | 0.1172 | 0.00 |
| 6 | all | target | ctrl0|dp | 0.1157 | 0.08 |
| 6 | all | target | ctrl1|none | 0.1246 | 0.89 |
| 6 | all | target | ctrl1|map | 0.1035 | 0.00 |
| 6 | all | target | ctrl1|dp | 0.1025 | 0.06 |
| 6 | all | target | graph0|none | 0.1366 | 0.89 |
| 6 | all | target | map0|none | 0.1278 | 0.90 |
| 6 | all | gain | ctrl0|none | 0.2105 | 0.99 |
| 6 | all | gain | ctrl0|map | 0.1743 | 0.00 |
| 6 | all | gain | ctrl0|dp | 0.1736 | 0.05 |
| 6 | all | gain | ctrl1|none | 0.2051 | 0.97 |
| 6 | all | gain | ctrl1|map | 0.1723 | 0.00 |
| 6 | all | gain | ctrl1|dp | 0.1749 | 0.10 |
| 6 | all | gain | graph0|none | 0.2298 | 0.97 |
| 6 | all | gain | map0|none | 0.1810 | 0.99 |
| 6 | window | target | ctrl0|none | 0.1119 | 0.92 |
| 6 | window | target | ctrl0|map | 0.1521 | 0.45 |
| 6 | window | target | ctrl0|dp | 0.1511 | 0.49 |
| 6 | window | target | ctrl1|none | 0.1048 | 0.95 |
| 6 | window | target | ctrl1|map | 0.1509 | 0.45 |
| 6 | window | target | ctrl1|dp | 0.1496 | 0.49 |
| 6 | window | target | graph0|none | 0.1193 | 0.92 |
| 6 | window | target | map0|none | 0.1148 | 0.94 |
| 6 | window | gain | ctrl0|none | 0.0833 | 0.91 |
| 6 | window | gain | ctrl0|map | 0.0802 | 0.45 |
| 6 | window | gain | ctrl0|dp | 0.0780 | 0.48 |
| 6 | window | gain | ctrl1|none | 0.0908 | 0.95 |
| 6 | window | gain | ctrl1|map | 0.0877 | 0.45 |
| 6 | window | gain | ctrl1|dp | 0.0865 | 0.49 |
| 6 | window | gain | graph0|none | 0.0959 | 0.88 |
| 6 | window | gain | map0|none | 0.0903 | 0.92 |

1190 decision points of 400 test learners.

# S27.12 Closed loop in sim-PFA-mix: every policy

After the 20 warm-up steps, 0.05% of learner-KC pairs have a true success probability within 0.05 of 0.65 and 3.2% of learners have at least one such KC; quantiles 10%, 25%, 50%, 75%, 90% of the true probabilities: 0.21, 0.25, 0.85, 0.89, 0.91. The world's success probabilities are therefore bimodal as well, because the logistic link has slope 8 (`r26_pfaloop.py`).

**Table S27.12** References and the mean of the 24 tracers under each policy: net KCs mastered (skill ≥ 1), mean increase of the true success probability over all KCs (score, percentage points), share of blocked choices and regret

| Policy | Net mastered | Score (pp) | Blocked | Regret |
|---|---|---|---|---|
| reference: random | 14.09 | 1.58 | 0.55 | 0.155 |
| reference: curriculum | 6.60 | 1.22 | 0.54 | 0.122 |
| reference: oracle_regret | 9.58 | -0.07 | 0.56 | 0.000 |
| reference: oracle_learn | 8.82 | 10.99 | 0.51 | 0.118 |
| target|none (24 tracers) | 13.49 | 2.64 | 0.50 | 0.139 |
| target|true (24 tracers) | 9.50 | 2.98 | 0.03 | 0.120 |
| target|dp (24 tracers) | 9.50 | 2.53 | 0.21 | 0.120 |
| target|oracle (24 tracers) | 10.66 | 2.96 | 0.00 | 0.120 |
| gain|none (24 tracers) | 6.72 | 3.56 | 0.34 | 0.148 |
| gain|true (24 tracers) | 6.20 | 3.08 | 0.02 | 0.124 |
| gain|dp (24 tracers) | 6.38 | 2.95 | 0.15 | 0.128 |
| gain|oracle (24 tracers) | 6.32 | 3.10 | 0.00 | 0.124 |

**Table S27.12b** Effects with t intervals over the six training cells

| Effect | Mean | 95% interval | Cells > 0 |
|---|---|---|---|
| gain|target|true - none | -3.991 | -4.235, -3.746 | 0/6 |
| gain|target|dp - none | -3.995 | -4.138, -3.852 | 0/6 |
| gain|target|oracle - none | -2.832 | -3.134, -2.530 | 0/6 |
| gain|target|true - dp | +0.005 | -0.203, +0.212 | 3/6 |
| gain|target|input true_emb - empty | -1.058 | -1.533, -0.583 | 0/6 |
| gain|target|input true_emb - true_dp_emb | -0.843 | -1.118, -0.568 | 0/6 |
| gain|target|input support_emb - empty | -0.308 | -0.824, +0.208 | 2/6 |
| gain|gain|true - none | -0.521 | -1.001, -0.042 | 1/6 |
| gain|gain|dp - none | -0.342 | -0.672, -0.012 | 1/6 |
| gain|gain|oracle - none | -0.404 | -0.938, +0.129 | 1/6 |
| gain|gain|true - dp | -0.180 | -0.565, +0.206 | 1/6 |
| gain|gain|input true_emb - empty | -0.654 | -1.968, +0.659 | 2/6 |
| gain|gain|input true_emb - true_dp_emb | -0.265 | -1.214, +0.684 | 3/6 |
| gain|gain|input support_emb - empty | -0.315 | -1.358, +0.728 | 3/6 |
| gain|gain|none - target|none | -6.770 | -7.478, -6.062 | 0/6 |
| score|target|true - none | +0.340 | +0.275, +0.404 | 6/6 |
| score|target|dp - none | -0.111 | -0.202, -0.020 | 0/6 |
| score|target|oracle - none | +0.315 | +0.249, +0.381 | 6/6 |
| score|target|true - dp | +0.451 | +0.396, +0.506 | 6/6 |
| score|target|input true_emb - empty | +0.052 | -0.168, +0.271 | 4/6 |
| score|target|input true_emb - true_dp_emb | +0.067 | -0.248, +0.381 | 3/6 |
| score|target|input support_emb - empty | -0.088 | -0.191, +0.016 | 1/6 |
| score|gain|true - none | -0.480 | -0.638, -0.322 | 0/6 |
| score|gain|dp - none | -0.610 | -0.857, -0.362 | 0/6 |
| score|gain|oracle - none | -0.454 | -0.599, -0.309 | 0/6 |
| score|gain|true - dp | +0.129 | -0.160, +0.419 | 4/6 |
| score|gain|input true_emb - empty | +0.002 | -0.666, +0.670 | 4/6 |
| score|gain|input true_emb - true_dp_emb | -0.101 | -0.646, +0.445 | 3/6 |
| score|gain|input support_emb - empty | +0.109 | -0.214, +0.432 | 4/6 |
| score|gain|none - target|none | +0.917 | +0.247, +1.587 | 6/6 |

Score effects in percentage points; gain effects in KCs.

# S27.13 Runs of this release

168 runs (`results_r26/run_list_r26.csv`, columns dir, data, frac, sub, rep, seed, cond, split, fold, steps, test_auc, test_auc_first, secs):

| Directory | Runs |
|---|---|
| runs_r26/cf/cf0 | 15 |
| runs_r26/cf/cf1 | 15 |
| runs_r26/cf/cf2 | 15 |
| runs_r26/cf/cf3 | 15 |
| runs_r26/cf/cf4 | 15 |
| runs_r26/cmpc | 75 |
| runs_r26/dec | 1 |
| runs_r26/repro | 1 |
| runs_r26_sim | 15 |
| runs_r26_sim/repro | 1 |

The two reproduction runs (runs_r26/repro, runs_r26_sim/repro) reproduce the archived test AUC to the last digit: Junyi subsample 0, empty graph, 0.784623112957167; sim-PFA-mix subsample 0, empty graph, 0.7706985492822108.

