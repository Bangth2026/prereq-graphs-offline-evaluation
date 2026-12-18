# kt/: release notes

From version 4.0.0 this directory is the content of the repository `kt-null-graph-controls`. The release notes below are kept as
written when each release was made, inside the earlier repository; paths are relative to `kt/`. Notes that mention the
manuscript's earlier titles or the earlier repository describe the history of the code.

# Release 39.0.0: pre-submission revision for Computers & Education

New training runs (CPU, `python src/r39_runq.py <jobs> <workers>`; the runner skips finished runs and retries out-of-memory failures)
and analyses for the second revision. Part SI.7 to SI.10 of Supplementary Material 1 reports them.

| Analysis | Runs | Scripts | Output |
|---|---|---|---|
| Positive control on training subsamples 1 and 2 of both simulated worlds (probe and anchored model; GKT not retrained) | `jobs_r39_m5*.txt`, `runs_r39/simdec`, `runs_r39/judge` | `src/r39_simsub.py`, `src/r39_sens.py` | `results_r39/simdec_<world>_s<sub>.json`, `sensitivity_subsamples.json` |
| Minimal tuning: probe at four learning rates per input (empty, ER, DP, G) on ASSISTments 2009, Algebra 2005, ASSISTments 2017, rate chosen by validation AUC, three-seed ensembles at the chosen rate | `jobs_r39_m2a.txt`, `jobs_r39_m2b.txt`, `runs_r39/m2` (144 runs) | `src/r39_m2.py` | `results_r39/m2_tuning.json` |
| Target rule at tau = 0.55 and 0.75 on the Junyi and DBE-KT22 decision ladders (archived decision models rescored) | none | `src/r39_tau.py`, `src/r39_tau_summary.py` | `results_r39/ladder_tau*.json`, `tau_summary.json` |
| XES3G5M with every multi-KC answer duplicated once per KC (support against empty, five subsamples); rebuild of the replication corpus from the pyKT CSV release, checked against Table 1 and one archived run | `jobs_r39_xes.txt`, `runs_r39/xes`, `runs_r39/xes_repro` | `src/prep_r39_xes.py`, `src/r39_xes.py` | `results_r39/xes_multikc.json` |

`src/prep_junyi_lowmem.py` rebuilds `data/junyi.parquet` in chunks (it reproduces Table 1). `src/r20_sim.py` and `src/r22_sim.py`
gain a simulated world on the Junyi map (`sim_junyi`, `sim_junyi_mix`; `r20_sim.load_world` now names KCs that the log never visits);
the existing worlds are unchanged (identical files). The decision analysis of that world was not completed and is not reported;
its partial runs are not tracked. Score caches `results_r39/dec_scores_s*/` are rebuilt by the scripts and are not tracked.
`docs/Supplementary_Material_1_full.docx` is the untrimmed Supplementary Material 1 with the per-judge tables.

# Release 38.0.0: re-analysis for the Computers & Education manuscript

No new training runs. `src/r38_ce.py` re-analyses archived outputs (`results_r33/ladder_*.json`, `results_r30/simdec.json`,
`results_r31/simdec_pfa.json`, `runs_r13/junyi__f25__s0__*__steps_cand.npz`) and writes `results_r38/ce_r1.json` and
`results_r38/cells.csv` (every decision-ladder cell with absolute, relative and seed-SD effects, unadjusted status, Benjamini–Hochberg
status within the analysis and the crediting flag), `results_r38/gate_gain.csv` and `results_r38/dbe_rel_dp.csv`.
`src/r38_figs.py` draws Figs. 2 to 4 of the manuscript (`results_r38/fig*.png`). Part SI of Supplementary Material 1 reports these
analyses; Table S0c there maps every earlier release named in the supplements to its folders.

| Analysis | Output key in `ce_r1.json` |
|---|---|
| BH-adjusted cells and credited contrasts | `cells_summary` |
| Passed gate under the gain rule, against no gate and null gates | `gate_gain_none`, `gate_gain_null` |
| DBE-KT22 relations against their rewiring | `dbe_rel_dp` |
| d80 with bootstrap intervals and correlated judges | `d80` |
| Worked example of two training seeds | `example` |
| Absolute units | `units_per100`, `units_note` |

Run: `python src/r38_ce.py` then `python src/r38_figs.py` from `kt/` (about one minute on one CPU core).

# Release 19.0.0: sensitivity of the decision ladder, symmetric judges, undirected DBE-KT22 relations (UMUAI 30.11 V9)

Reviewer report on V8. New training runs in `runs_r33/` (`jobs_r33*.txt`, CPU, one thread, `bash src/r32_runq.sh <jobs> 2`):

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Neural judges outside the decision subsample, with a graph (M2) and for Junyi subsample 1 (M6.4) | Junyi f75: map_emb, map_dp_emb (sub 0), empty, map_emb (sub 1); DBE-KT22 f51: expert_emb, expert_dp_emb, sym_emb | `runs_r33/judge` | `src/r33_judge_train.py` |
| DBE-KT22 decision models with the relations undirected (M5) | sym_emb, symrw_emb, 50%, subsample 0, 3 seeds | `runs_r33/dec_dbe` | `src/r33_controls.py` |
| Junyi decision models on subsample 1 (M6.4) | empty, map_emb, map_dp_emb and anchored versions, 25%, 3 seeds | `runs_r33/dec_s1` | `src/r33_controls.py` |
| Free-form learning-level control with undirected relations (M5) | dbe_kt22_bkc_free: sym_emb, symrw_emb, 50%, 5 subsamples | `runs_r33/bkc` | `src/r33_controls.py` |
| Simulated twin without the learning-level effect (M4.1) | sim_pfa_mix0 (`src/r33_sim0.py`): empty, true_emb, true_dp_emb, 10%, 5 subsamples | `runs_r33/sim0` | `src/r21_controls.py` |
| Reproduction of both batches of the Junyi control (M4.2) | junyi_c2t_a0, map_emb, subsamples 0 and 5 | `runs_r33/repro` | `src/r24_controls.py` |

Analyses: `src/r33_ladder.py` (decision ladders with PA-PFA as fitted and refitted outside the decision subsample, and neural judges without and with a graph; `results_r33/ladder_*.json`), `src/r33_replay.py` (replay judge; `replay_*.json`), `src/r33_sensitivity.py` (power of the crediting criterion in the simulated worlds; `sensitivity.json`), `src/r33_reanalysis.py` (100% interval with seeds, Junyi batches, detectable paired changes, slopes with models as units, seed SDs, multiplicity; `reanalysis.json`), `src/r33_controls_analyse.py` (simulated change against change, undirected relations, reproduction; `controls_r33.json`), `src/r33_figs.py` (Figs. 4 and 5 of the article), `src/r33_or6.py` (Section S33 of Online Resource 6). `src/r33_pykt_gkt.py` trains the GKT of pykt-toolkit 0.0.38 under the same protocol (M8); it was not run for this release. Score caches `results_r33/dec_scores/` are rebuilt by the scripts and are not tracked.

# Release 18.0.0: GKT as a decision model, a neural judge for DBE-KT22 (UMUAI 30.11 V8)

New training runs (19), CPU, one thread, `jobs_r32.txt` and `jobs_r32_gkt.txt`, run with `bash src/r32_runq.sh <jobs file> 2` (GKT with `--bs 64` to fit two workers in 8 GB).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Neural judge of DBE-KT22 (training learners outside subsample 0 of 50%) | `empty` with `--save` | 1 run, `runs_r32/judge` | `src/r32_judge_train.py --frac 0.51` |
| GKT decision models on DBE-KT22 | `gkt_empty`, `gkt_auth` (oriented instructor relations), `gkt_authdp` (rewiring, seed 1000) | 50%, subsample 0, 3 seeds (9 runs, `runs_r32/gkt`) | `src/r32_gkt.py` |
| GKT decision models in sim_pfa_mix | `gkt_empty`, `gkt_auth` (G*), `gkt_authdp` | 25%, subsample 0, 3 seeds (9 runs, `runs_r32/gkt`) | `src/r32_gkt.py` |

Analyses: `src/r32_dbe.py` (results_r32/dbe_ladder.json: probe and GKT decision ladders on DBE-KT22 under PA-PFA at alpha 0, 1, 6 and the neural judge), `src/r32_simworld.py sim_pfa_mix` (results_r32/simdec_gkt_sim_pfa_mix.json: the positive control of release 17.0.0 with GKT as a third family), `src/r32_extra.py` (extra.json: variance of GKT's scores over KCs and learners), `src/r32_or6.py` (Section S32 of Online Resource 6). GKT's exact one-step own-KC gain is computed in `r32_gkt.gkt_scores` from its self-message update. Score caches `results_r32/gkt_scores_*.npz` are rebuilt by the analysis scripts and are not tracked.

# Release 17.0.0: positive control in a graded world, orientation in simulation, regularised anchored residual, ten Junyi control subsamples (revision after the review of UMUAI 30.11 V6)

New training runs (120), CPU, one thread, update budget of release 3.10.0, `jobs_r31.txt`, run with `bash src/r31_runq.sh jobs_r31.txt 2` after the worlds of release 16.0.0, `python -c "import r25_sim as R; R.gen('sim_pfa_mix')"` and `python src/r31_orient_data.py`:

| Run set | Conditions | Units | Script |
|---|---|---|---|
| sim_pfa_mix neural judge and decision models | judge `empty` (75%); `empty`, `true_emb`, `true_dp_emb` (3 seeds), `anc_*` (5 seeds) | 25%, subsample 0 (25 runs, `runs_r31/judge`, `runs_r31/simdec`) | `src/r30_judge_train.py`, `src/r31_controls.py` |
| sim_dbe_mix, G* reversed / randomly oriented for the tracer; one archived run reproduced | `true_emb`, `true_dp_emb` | 10%, subsamples 0-4 (21 runs, `runs_r31/orient`, `runs_r31/repro`) | `src/r20_controls.py` |
| Junyi regularised anchored tracer (residual penalty 0.1) | `ancreg_empty`, `ancreg_map_emb` (10 seeds) | 25%, subsample 0 (20 runs, `runs_r31/ancreg`) | `src/r31_controls.py` |
| Junyi calibrated answer-level control, subsamples 4-9 | `empty`, `map_emb`, `map_dp_emb` at alpha 0, 0.64, 2.13 | 10% (54 runs, `runs_r31/cmpc`) | `src/r24_controls.py`, `src/r27_controls.py` |

Analyses: `src/r31_simdec.py` (results_r31/simdec_pfa.json), `src/r31_analyse.py` (controls_r31.json), `src/r31_ancreg.py` (ancreg.json), `src/r31_extra.py` (extra.json), `src/r31_figs.py` (fig3_sensitivity.png), `src/r31_or6.py` (online_resource_6_s31.md). Caches (`dec_scores/`, `dec_scores_*.npz`) are not committed.

# Release 16.0.0: positive control of the decision ladder, orientation of the DBE-KT22 relations (revision after the review of UMUAI 30.11 V5)

New training runs (44), CPU, one thread, update budget of release 3.10.0, `jobs_r30.txt`, run with `bash src/r30_runq.sh jobs_r30.txt 2` after `python src/r20_sim.py world sim_dbe`, `python src/r22_sim.py world` (both reproduce the archived world parameters exactly) and `python src/r30_orient_data.py`:

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Neural judge of sim_dbe_mix (training learners outside subsample 0 of 25%) | `empty` with `--save` | 1 run, `runs_r30/judge` | `src/r30_judge_train.py` |
| sim_dbe_mix decision models, weights saved | `empty`, `true_emb`, `true_dp_emb` (3 seeds); `anc_empty`, `anc_true_emb`, `anc_true_dp_emb` (5 seeds) | 25%, subsample 0 (24 runs, `runs_r30/simdec`) | `src/r30_controls.py` |
| Calibrated free form of the DBE-KT22 learning-level control, relations reversed or randomly oriented | `true_emb`, `true_dp_emb` | 50%, subsamples 0-4 (20 runs, `runs_r30/bkc`) | `src/r20_controls.py` |

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Positive control of the decision ladder: offline judges (PA-PFA alpha 0, 1; neural) and the truth (replayed hidden states; one-step gain, with successors), effects, KC-identity shares, rank agreement with the truth | `src/r30_simdec.py` | `results_r30/simdec.json` (`dec_scores/` is a cache, not committed) |
| Orientation of the relations; correlations along edges | `src/r30_analyse.py` | `results_r30/orientation.json` |
| Held-out quality of the Junyi judges | `src/r30_judgefit.py` | `results_r30/judge_fit.json` |
| Probe seeds under the neural judge; P_J shares; DBE-KT22 learner-independent gain policies | `src/r30_extra.py` | `results_r30/extra.json` |
| Section S30 of Online Resource 6 | `src/r30_or6.py` | `results_r30/online_resource_6_s30.md` |

# Release 15.0.0: decisions under four judges, anchored seed regimes, learner-independent policies, calibrated learning-level control (revision after the review of UMUAI 30.11 V3)

New training runs, CPU, one thread, update budget of release 3.10.0 (67 runs):

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Neural judge: empty-graph probe on the Junyi training learners not in subsample 0 of the 25% design, weights saved | `empty` with `--save`, `--frac 0.75` (patched to mean the complement) | 1 run, `runs_r29/judge` | `src/r29_judge_train.py` |
| Junyi anchored decision models, seeds 3 to 9, weights saved | `anc_empty`, `anc_map_emb`, `anc_map_dp_emb` with `--save` | 25%, subsample 0 (21 runs, `runs_r29/dec_anc`) | `src/r27_controls.py` |
| Calibrated learning-level control on DBE-KT22 (free, learnonly, gated) | `empty`, `true_emb`, `true_dp_emb` | 50%, subsamples 0-4 (45 runs, `runs_r29/bkc`) | `src/r29_bktcal.py`, `src/r24_controls.py`, `src/r20_controls.py` |

Run with `PYTHONPATH=<checkout>/kt/src NT=1 bash src/r29_runq.sh jobs_r29.txt 2` and `jobs_r29_b.txt`.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Decision ladder on Junyi under PA-PFA (alpha 0, 1, 6) and the neural judge; probe (3 seeds) and anchored (10 seeds for empty, map, DP(map)); learner-independent policies; share of V_J explained by KC; seed SD with chi-square interval propagated into seed-SD intervals; anchored seed diagnostics | `src/r29_decision.py` | `results_r29/decision_junyi_r29.json` (`judge_scores.npz` is a cache, not committed) |
| Calibrated learning-level control: edge terms, totals, paired changes | `src/r29_analyse.py` | `results_r29/controls_r29.json`, `bktcal.json` |
| Figs. 3 and 5; Section S30 of Online Resource 6 | `src/r29_figs.py`, `src/r29_or6.py` | `results_r29/fig*.png`, `online_resource_6_s30.md` |

Earlier content is unchanged.

# Release 14.0.0: decision ladder with anchored decision models and roots gates (revision after the review of UMUAI 30.11 V2)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r28/run_list_r28.csv` (73 run files: 72 new training runs and 1 reproduction, `expert_emb` on DBE-KT22 subsample 0 through `r27_controls.py`, matching the archived test AUC to the last digit).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Junyi anchored decision models, five inputs, three seeds, weights saved | `anc_empty`, `anc_support_emb`, `anc_dp_emb`, `anc_map_emb`, `anc_map_dp_emb` with `--save` | 25%, subsample 0 (15 runs, `runs_r28/dec_anc`) | `src/r27_controls.py` |
| DBE-KT22 decision models, three inputs, three seeds, weights saved | `empty`, `expert_emb`, `expert_dp_emb` with `--save` (conditions added to `r27_controls.py`) | 50%, subsample 0 (9 runs, `runs_r28/dec_dbe`) | `src/r27_controls.py` |
| Learning-mediated corpus-matched control on DBE-KT22: the gated BKT learner of sim-DBE along the real sequences, gated and free | `empty`, `true_emb`, `true_dp_emb` | 50%, subsamples 0-3 (24 runs, `runs_r28/bkt`) | `src/r28_bktgen.py`, `src/r24_controls.py`, `src/r20_controls.py` |
| alpha_match of the calibrated controls (Junyi 0.64, DBE-KT22 0.30) | as release 13.0.0 | subsamples 0-3 (24 runs, `runs_r27/cmpc2`) | `src/r24_controls.py`, `src/r27_controls.py`, `src/r20_controls.py` |

Run with `PYTHONPATH=<checkout>/kt/src NT=1 bash src/r28_runq.sh jobs_r28.txt 2`.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Decision ladder on Junyi (probe and anchored decision models, PFA reference alone, gates none/map/DP(map)/random/easy/roots/difficulty-matched, three judges, anchors, roots descriptives, seed SD re-estimated in each bootstrap replicate, AUC translations with intervals, effects by position) and on DBE-KT22 | `src/r28_decision.py junyi`, `src/r28_decision.py dbe_kt22` | `results_r28/decision_<corpus>.json`, candidate scores cached in `results_r28/dec_scores/` (not in the repository) |
| Independent recomputation of the gain-rule easy-gate cell | `src/r28_check_cell.py` | `results_r28/check_easy_cell.json` |
| Controls at every strength, learning-mediated control, headroom | `src/r28_analyse.py` | `results_r28/controls_r28.json`, `bktgen.json` |
| Figs. 3 and 5; Section S29 of Online Resource 6; run list | `src/r28_figs.py`, `src/r28_or6.py` | `results_r28/fig*.png`, `online_resource_6_s29.md`, `run_list_r28.csv` |

Unit tests: `tests/test_r28.py` (the anchored one-step rollout equals re-running the model on the extended history); 36 tests, of which one needs the regenerated simulated world `data/sim_dbe_world.npz`. Earlier content is unchanged.

# Release 13.0.0: null-graph audit in decision units (revision after the review of the first UMUAI 30.11 version)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r27/run_list_r27.csv` (93 run files: 90 new training runs and 3 reproductions, each matching the archived test AUC to the last digit).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Junyi decision models, five inputs at entry point (E) only, three seeds each, weights saved | `empty` (rep 2), `support_emb`, `dp_emb`, `map_emb` (rep 1, 2), `map_dp_emb` (rep 0-2) with `--save` | 25%, subsample 0 (12 runs, `runs_r27/dec`; control rep 0, 1 in `runs_r24/dec`, map rep 0 in `runs_r26/dec`) | `src/r27_controls.py`, `jobs_r27_dec.txt` |
| Corpus-matched control, first version, balanced: alpha_match = 2.27 on subsamples 5-9 | `empty`, `map_emb`, `map_dp_emb` | 10% (15 runs, `runs_r26/cmpc`) | `src/r24_controls.py`, `src/r20_controls.py` |
| Calibrated corpus-matched control on Junyi, threshold form, alpha = 0 and alpha_strong = 2.13 | `empty`, `map_emb`, `map_dp_emb` | 10%, subsamples 0-3 (24 runs, `runs_r27/cmpc2`) | `src/r27_cmpc.py gen junyi threshold`, `src/r24_controls.py`, `src/r27_controls.py` |
| Calibrated corpus-matched control on DBE-KT22 (instructor relations oriented by first encounter), threshold form, alpha = 0 and alpha_strong = 7.44 | `empty`, `true_emb`, `true_dp_emb` | 50%, subsamples 0-3 (24 runs, `runs_r27/cmpc2`) | `src/r27_cmpc.py gen dbe_kt22 threshold`, `src/r24_controls.py`, `src/r20_controls.py` |
| Anchored probe on Junyi (probe + fixed PFA reference fitted on the subsample) | `anc_empty`, `anc_support_emb`, `anc_dp_emb`, `anc_map_emb`, `anc_map_dp_emb` | 10%, subsamples 0-2 (15 runs, `runs_r27/anc`) | `src/r27_controls.py` |
| Reproduction of archived runs | `empty` on Junyi subsample 0; `expert_emb` on DBE-KT22 subsample 0; `map_dp_emb` on Junyi subsample 0 through `r27_controls.py` | 3 runs (`runs_r27/repro`) | |

Run with `PYTHONPATH=<checkout>/kt/src NT=1 bash src/r27_runq.sh <jobs file> 2` (`jobs_r27_dec.txt`, `jobs_r27_main3.txt`).

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Decision ladder on Junyi: 15 decision models x judges PA-PFA alpha = 0, 1, 6 x gain and target rules x gates (none, passed gate on the map and on DP(map), random and easy gates of the same size); seed SD; two-level bootstrap; AUC translations (fixed-size slope, noise injection); gate fallback | `src/r27_decision.py` | `results_r27/decision_ladder_junyi.json`, cached candidate scores `results_r27/dec_scores/` |
| Calibrated corpus-matched controls: edge terms pooled and within KC, paired changes from alpha = 0, calibration statistics | `src/r27_analyse.py cmpc` | `results_r27/cmpc2.json`, `results_r27/cmpc2_<corpus>_<form>.json` |
| Anchored tracer: reference AUC, ladder terms against the probe | `src/r27_analyse.py anchored` | `results_r27/anchored.json` |
| Within-KC edge terms on cross-fitted Junyi with fold-mean intervals; within-KC map - G | `src/r27_withinkc_cf.py` | `results_r27/withinkc_cf.json` |
| The 100% gain by corpus and seed from the run files, with a name/content check | `src/r27_seedcheck.py` | `results_r27/seeds100_check.json` |
| Intervals for the near-tie agreement | `src/r27_neartie_ci.py` | `results_r27/neartie_ci.json` |
| Figs. 3, 4 and 5 of the article; Section S28 of Online Resource 6; run list | `src/r27_figs.py`, `src/r27_or6.py` | `results_r27/fig*.png`, `online_resource_6_s28.md`, `run_list_r27.csv` |

Data: Junyi rebuilt with `src/prep_junyi_lowmem.py`, DBE-KT22 with `src/prep_r20.py dbe` (both reproduce the archived runs to the last digit); the corpus-matched corpora of release 12.0.0 regenerated with `src/r26_papfa.py gen` (identical statistics). Unit tests: `tests/test_r27.py` (the anchored offset equals the PFA reference computed from the interaction features; threshold and linear forms coincide at alpha = 0; the threshold effect raises success; the first-attempt offset acts on first attempts). Earlier content is unchanged.

# Release 12.0.0: decision-calibrated audit (revision after the review of the eighth UMUAI version)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r26/run_list_r26.csv` (168 runs: 166 new training runs and 2 reproductions). One CMPC run (alpha = 6, subsample 5, `map_emb`) failed on a race over the shared graph cache with its parallel `map_dp_emb` run and was rerun alone.

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Junyi, cross-fitted learner splits: five folds, each learner a test learner once (hash `cf` + learner id, band = h // 20; test band f, validation half of band f + 1, training the rest) | `empty`, `support_emb`, `dp_emb`, `map_emb`, `map_dp_emb` | 10%, folds 0-4, subsamples 0-2 (75 runs, `runs_r26/cf/cf<f>`) | `src/r26_controls.py --fold f`, `jobs_r26_cf.txt` |
| Corpus-matched positive control: Junyi's learners, KC sequences and split with answers drawn from PA-PFA fitted with the published map at prerequisite strength alpha = 0, alpha_match (contrast of the real corpus) and 6 (contrast of the DBE-based worlds) | `empty`, `map_emb`, `map_dp_emb`; at alpha = 6 also `support_emb`, `dp_emb`; at alpha = 0 and 6, `map_emb` and `map_dp_emb` on subsamples 5-9 | 10%, subsamples 0-4 (75 runs, `runs_r26/cmpc`) | `src/r26_papfa.py gen`, `src/r24_controls.py`, `src/r20_controls.py`, `jobs_r26_b.txt`, `jobs_r26_c.txt` |
| sim-PFA-mix tracers for the closed loop | `empty`, `support_emb`, `true_emb`, `true_dp_emb` (those not archived in `runs_r25_sim`) | 10% and 25%, subsamples 0-2 (15 runs, `runs_r26_sim`) | `src/r21_controls.py` |
| Junyi decision model with the published map as tracer input, weights saved | `map_emb --save` | 25%, subsample 0 (1 run, `runs_r26/dec`) | `src/r24_controls.py` |
| Reproduction of archived runs | `empty` on Junyi subsample 0; `empty` on sim-PFA-mix subsample 0 | 2 runs, both reproduce the archived test AUC to the last digit | `runs_r26/repro`, `runs_r26_sim/repro` |

Run with `PYTHONPATH=<checkout>/kt/src NT=1 bash src/r26_runq.sh <jobs file> 2`.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| PA-PFA (prerequisite-aware PFA) fitted on Junyi with no graph, the map, DP(map), G100, DP(G100); held-out log-likelihood and AUC; generation of the corpus-matched corpora (`data/junyi_cmpc_a*.parquet`) | `src/r26_papfa.py fit`, `src/r26_papfa.py gen` | `results_r26/papfa_fit.json`, `papfa_map.npz`, `cmpc_corpora.json` |
| Cross-fitted edge terms with fold variance components; corpus-matched control; Figs. 3 and 4 of the article | `src/r26_analyse.py` | `results_r26/crossfit.json`, `cmpc.json`, `fig3_sensitivity.png`, `fig4_decision.png` |
| Next-KC decisions on Junyi judged by PA-PFA: graph and map as tracer input, passed gate on the map and on its rewiring, target and gain rules | `src/r26_papfa_dec.py` | `results_r26/papfa_dec_junyi.json` |
| Closed loop in sim-PFA-mix (graded success probabilities): 24 tracers, target and gain rules with no gate, passed gate on G* and DP(G*), oracle gate; references | `src/r26_pfaloop.py` | `results_r26/pfaloop_sim_pfa_mix.json` |
| Properties of every true graph and their correlation with the edge term | `src/r26_graphdiag.py` | `results_r26/graphdiag.json` |
| Absolute AUC; estimates with and without the four small corpora and edges at 10%; mixed-model intervals with t quantiles; seeds at 100% | `src/r26_stats.py` | `results_r26/absolute.json`, `small.json`, `mixed_t.json`, `seeds100.json` |
| Agreement of target-rule choices within the near-tie band | `src/r26_neartie.py` | `results_r26/neartie.json` |
| Within-KC edge terms of the map in the corpus-matched worlds and on cross-fitted real Junyi; difficulty correlation of map neighbours; paired alpha = 6 minus alpha = 0 | `src/r26_withinkc.py` | `results_r26/withinkc.json` |
| Run list | `src/r26_runlist.py` | `results_r26/run_list_r26.csv` |

Data: Junyi rebuilt with `src/prep_junyi_lowmem.py`, DBE-KT22 with `src/prep_r20.py dbe`; the simulated worlds regenerated with `src/r20_sim.py world sim_dbe`, `src/r22_sim.py world`, `src/r24_sim.py world` and `src/r25_sim.py world`. Unit tests: `tests/test_r26.py` (folds partition the learners; with alpha = 0 the generator ignores the graph; alpha raises success after prerequisites; the PA-PFA judge credits successors only when alpha > 0); 31 tests pass. Earlier content is unchanged.

# Release 11.0.0: runs and analyses of the eighth UMUAI version (fifth revision)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r25/run_list_r25.csv` (259 runs: 248 new training runs and 11 reproductions).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Two further worlds for the positive control: sim-RNDloc-mix (a random prerequisite graph with the curriculum distances of the DBE-KT22 graph, no shared edge) and sim-PFA-mix (the DBE-KT22 graph with a graded, PFA-style learning model) | `empty`, `true_dp_emb`, `true_emb` | 10%, subsamples 0-4 (30 runs) | `src/r25_sim.py world`, `src/r21_controls.py`, `jobs_r25_a.txt` |
| Junyi, the published prerequisite map against its degree-preserving rewiring at the embedding entry point | `map_emb` (`src/r24_controls.py`), `map_dp_emb` (`src/r20_controls.py`) | 10%, subsamples 5-19 (30 runs; 0-4 archived) | `jobs_r25_a.txt` |
| Junyi, the log-built graph and its rewiring on the same 15 subsamples | `support_emb`, `dp_emb` | 10%, subsamples 5-19 (30 runs) | `src/r24_controls.py`, `jobs_r25_c.txt` |
| simpleKT-E: simpleKT at KC level with the refined KC table of Eq. (2); the core ladder | `skt_empty`, `skt_er`, `skt_dp`, `skt_support` | 10%, the 32 units of the primary design (128 runs, `runs_r25/skt`) | `src/r25_controls.py`, `jobs_r25_b.txt` |
| A second learner split (hash with the salt `split2`) | `empty`, `dp_emb`, `support_emb` with `--split2` | 10%, subsample 0, ten corpora (30 runs, `runs_r25/split2`) | `src/r25_controls.py --split2` |
| Reproduction of archived runs | `empty` on subsample 0 of nine corpora, `dp_emb` on Junyi subsample 1, `true_emb` on sim-RND-mix subsample 0 | 11 runs, each reproducing the archived test AUC to the last digit | `runs_r25/repro`, `runs_r25_sim/repro` |

Run with `PYTHONPATH=<checkout>/kt/src NT=1 bash src/r25_runq.sh <jobs file> 2` (each line of a jobs file names its script).

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Positive control in the two new worlds; out-of-order share, contrast and edge term across all seven worlds with Spearman correlations; the Junyi map, the log-built graph and the map against the log-built graph over 20 subsamples; the ladder in simpleKT-E with three interval methods and TOST; the second learner split; the 100% gain with a *t* interval; decision-derived smallest effects of interest; reproduction checks | `src/r25_analyse.py` | `results_r25/positive_control_r25.json`, `junyi_map_r25.json`, `simplekt_r25.json`, `split2_r25.json`, `curve100_r25.json`, `sesoi_r25.json`, `repro_r25.json` |
| Shares of out-of-order first attempts in the two new worlds | `src/r25_sim.py share` | `results_r25/prereq_share_r25.json` |
| Overlap of the log-built graph with first-encounter succession, curriculum units and authored maps | `src/r25_overlap.py` | `results_r25/overlap.json` |
| Next-KC decisions under the causal PFA simulator (fitted to training learners, applied with answers before the decision only): regret of the target rule, shortfall of the gain rule, acceptable choices; the KC-rate rule under it | `src/r25_pfa_sim.py`, `src/r25_pfa_kcrate.py` | `results_r25/pfa_sim.json` |
| Oracle gate (true mastery of the gate graph's prerequisites) in the closed loop of sim-DBE, sim-DBE-mix and sim-A09, on *G*\* and on DP(*G*\*), target and gain rules, 24 tracers per world | `src/r25_oracle_gate.py <world> [dp]` | `results_r25/oracle_gate_<world>.json` |
| Fig. 7 of the manuscript | `src/r25_fig7.py` | `results_r25/fig7_summary.png` |
| Run list | `src/r25_runlist.py` | `results_r25/run_list_r25.csv` |

Data: the corpora were rebuilt from the public copies listed in the top-level README (Junyi with `src/prep_junyi_lowmem.py`, DBE-KT22 with `src/prep_r20.py dbe`); the simulated worlds of releases 6.0.0 to 10.0.0 were regenerated from the archived world files in `graphs_r20/` (`sim_dbe`, `sim_a09`) with `src/r20_sim.py`'s log generator, then `src/r22_sim.py world` and `src/r24_sim.py world`. Unit tests: `tests/test_kt_graphs.py` adds tests of simpleKT-E (empty-graph control keeps every parameter; causal), of the distance-matched random graph, of the first-encounter succession graph and of the oracle gate (27 tests pass). Earlier content is unchanged.

# Release 10.0.0: runs and analyses of the seventh UMUAI version (fourth revision)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r24/run_list_r24.csv`.

| Run set | Conditions | Units | Script |
|---|---|---|---|
| sim-DBE-mix, the intermediate rungs of the ladder on subsamples 3-4, so that every rung of Table S17.2 rests on five subsamples | `uni_emb`, `er_emb`, `true_er_emb` | 5%, 10%, 25%, subsamples 3-4 (18 runs) | `src/r21_controls.py`, `jobs_r24_sim.txt` |
| Two further worlds for the positive control: sim-DBE-mix with a softer prerequisite gate (learning floor 0.3), and a world with a random acyclic prerequisite graph of 50 edges | `empty`, `true_dp_emb`, `true_emb` | 10%, subsamples 0-4 (30 runs) | `src/r24_sim.py world`, `src/r21_controls.py`, `jobs_r24_sim2.txt` |
| Junyi, the log-built graph against its degree-preserving rewiring at the embedding entry point | `dp_emb` | 10%, subsamples 2-4 (3 runs; 0-1 archived) | `src/r24_controls.py`, `jobs_r24.txt` |
| XES3G5M without multi-KC questions | `empty`, `support` on `xes3g5m1` | 10%, subsamples 2-4 (6 runs; 0-1 from release 5.0.0) | as above |
| Decision models for the gain rule on the real corpora, with weights saved | `empty` (seeds 0 and 100), `support` (seed 0) | 25%, subsample 0, ten corpora (30 runs, `runs_r24/dec`) | `src/r24_controls.py --save` |
| Early stopping on the validation AUC of first attempts | `empty`, `support` with `--es_first` | 10%, subsample 0, ten corpora (20 runs) | `src/r24_controls.py` |
| Entry point (B) alone, attention biases at ten times the learning rate | `battn_lr10` | 10%, subsample 0, ten corpora (10 runs) | `src/r24_controls.py` |
| Reproduction of archived runs | `empty` on Statics 2011; `dp_emb` on Junyi subsample 1; `empty` on sim-DBE-mix subsample 3 | 3 runs, each reproduces the archived test AUC to the last digit | `runs_r24/repro`, `runs_r24_sim/repro` |

Run with `PYTHONPATH=<checkout>/kt/src NT=1 bash src/r24_runq.sh <script> <jobs file> 2`.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Intervals (mixed, t, cluster bootstrap with 10,000 draws), 95% and 90%, largest upper bound and two one-sided tests at 0.001, 0.002 and 0.003 for every term of the embedding and state-channel ladders | `src/r24_stats.py` | `results_r24/stats_r24.json` |
| Positive control with balanced sim-DBE-mix ladder and the two further worlds; Junyi log-built edges; early stopping on first attempts; entry point (B) at a higher learning rate; H1 on XES3G5M under both rules for multi-KC questions | `src/r24_analyse.py` | `results_r24/positive_control_r24.json`, `junyi_edges.json`, `es_first.json`, `attention_bias.json`, `xes_rules.json` |
| Out-of-order shares on Junyi for learners whose logged history is more likely complete (left censoring) | `src/r24_order.py` | `results_r24/prereq_order_junyi.json` |
| Share of first attempts before the true prerequisites are mastered in the two further worlds | `src/r24_sim.py share` | `results_r24/prereq_share_r24.json` |
| Online Resource 5 (Sections S17-S25) as built for the manuscript | assembled from the outputs above | `results_r24/online_resource_5.md` |
| Gain rule on the real corpora: one-step rollout of the probe at the decision points of Section 6.6, agreement of seeds and of graph and control for the target and gain rules, over all unattempted KCs and within the curriculum window | `src/r24_gain_real.py` | `results_r24/gain_real.json` |

Earlier content is unchanged.

# Release 9.0.0: runs and analyses of the sixth UMUAI version (third revision)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r23/run_list_r23.csv` (34 runs).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| sim-DBE-mix, two more subsamples for the terms of Table 2 | `empty`, `true_emb`, `true_dp_emb`, `support_emb`, `dp_emb` | 5%, 10%, 25%, subsamples 3-4 (30 runs) | `src/r21_controls.py`, `jobs_r23_sim.txt` |
| Junyi published prerequisite map against its degree-preserving rewiring | `map_dp_emb` | 10%, subsamples 1-4 (4 runs; subsample 0 from release 6.0.0) | `src/r20_controls.py`, `jobs_r23_map.txt`, `src/r23_runq20.sh` |

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Out-of-order shares: first attempts at a KC made before a mapped prerequisite is attempted or passed, and their correctness, in Junyi, DBE-KT22, XES3G5M and the three worlds | `src/r23_order.py` | `results_r23/prereq_order.json` |
| Positive control by world with sim-DBE-mix at five subsamples; edge terms pooled over sizes within each world; Junyi map over five subsamples | `src/r23_analyse.py` | `results_r23/positive_control.json`, `results_r23/junyi_map.json` |
| Gain rule for the closed loop (largest predicted one-step increase of a KC's own success, exact rollout of the probe), gates none / G* / DP(G*), 24 tracers per world; structure of G100 and how often no KC is open under it | `src/r23_gain.py <world>` | `results_r23/decisions_sim_<world>.json` (merged with the release 8.0.0 policies) |
| Closed loop of sim-DBE-mix with its own (perturbed) learners; release 8.0.0 had used the learners of sim-DBE there | `src/r23_mixloop.py` | `results_r23/decisions_sim_sim_dbe_mix.json` |
| Seed variance of first-attempt predictions and AUC with and without the graph | `src/r23_seedvar.py` | `results_r23/seed_variance.json` |
| Fig. 3 of the manuscript | `src/r23_figures.py` | `results_r23/fig3_positive_control.png` |
| Online Resource 5 (Sections S17-S23) and the run list | `src/r23_supplement.py` | `results_r23/online_resource_5.md`, `results_r23/run_list_r23.csv` |

Corrections against release 8.0.0: asterisks in table cells of Online Resource 5 are escaped (G* had been read as
emphasis); the pooled positive-control table, labelled as two worlds but pooling three, is withdrawn; transfer terms are
listed once; MIRT regret at 100% is added to Table S20.3; the closed loop of sim-DBE-mix uses its own learners.

Unit tests: `tests/test_kt_graphs.py` adds tests of the gain rollout and of the out-of-order counts (23 tests pass).
Earlier content is unchanged.

# Release 8.0.0: runs and analyses of the fifth UMUAI version (second revision)

New training runs, CPU, one thread, update budget of release 3.10.0, listed in `kt/results_r22/run_list_r22.csv` (92 runs).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Third simulated world, sim-DBE-mix: the world of sim-DBE with each learner's curriculum position perturbed (Gaussian noise, SD = K/3, separate random stream), so that more first attempts come before the prerequisites are mastered; full ladder on G* and G | `empty`, `uni_emb`, `true_er_emb`, `true_dp_emb`, `true_emb`, `er_emb`, `dp_emb`, `support_emb` | 5%, 10%, 25%, subsamples 0-2 (72 runs) | `src/r22_sim.py` (world and logs), `src/r21_controls.py`, `jobs_r22_sim.txt` |
| Partial perturbation of the Q-matrix (item-level probe): the KCs of a random 10% or 20% of the questions are permuted among those questions | `q_pqm10`, `q_pqm20` (`perturb_q` in `src/r20_controls.py`) | assist09, assist12, assist17 (2), eedi, ednet, statics11 (2), dbe_kt22 (2) at 10% (20 runs) | `src/r20_controls.py`, `jobs_r22_q.txt` |
| Reproduction | `q_qm` on Statics 2011, subsample 0 | 1 run, reproduces the archived first-attempt AUC exactly | `runs_r22/repro/` |

Rebuild sim-DBE-mix with `python3 src/r22_sim.py world sim_dbe_mix` (it copies the parameters and true graph of sim-DBE and
generates the logs with seed 4242).

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Share of first attempts made before the true prerequisites are mastered, per world | `src/r22_sim.py share` | `results_r22/prereq_share.json` |
| Positive control by world with t intervals over subsamples; partial Q-matrix perturbation | `src/r22_analyse.py` | `results_r22/positive_control.json`, `results_r22/q_partial.json` |
| Corpus mean, mixed-model estimate, t and cluster-bootstrap intervals and t-based MDE for every term; the primary comparison with the graph at (E) only; other graph constructions; forest plot | `src/r22_stats.py` | `results_r22/stats_r22.json`, `results_r22/fig6_forest.png` (Fig. 5 of the manuscript) |
| Next-KC decisions: two-dimensional IRT simulator, chance-corrected agreement (kappa), curriculum-window and unit candidate sets | `src/r22_decisions.py` | `results_r22/decisions_r22.json` |
| Closed loop in three worlds with 24 tracers each (3 subsamples x 2 sizes x 4 graph inputs), random policy, both oracles, forgetting calibration, effects with t intervals over training cells | `src/r22_simdec.py <world>` | `results_r22/decisions_sim_<world>.json` |
| Figures 3 and 6 of the manuscript | `src/r22_figures.py`, `src/r22_fig_decisions.py` | `results_r22/fig3_positive_control.png`, `results_r22/fig6_decisions.png` |
| Online Resource 5 (Sections S17-S23) and the run list | `src/r22_supplement.py` | `results_r22/online_resource_5.md`, `results_r22/run_list_r22.csv` |

Corrections against release 7.0.0: Online Resource 5 no longer shifts the columns of rows whose term contains `|`; the recall
of G100 in sim-A09 is reported against both denominators (438 true edges among KCs that occur in the logs, 557 in all); the
log-fitted simulator formerly labelled `pfa` is called the global-practice simulator. `src/r21_runq.sh` (the job queue used
since release 7.0.0) is added.

Unit tests: `tests/test_kt_graphs.py` adds tests of the partial Q-matrix perturbation, the perturbed learners of sim-DBE-mix
and the curriculum-window candidate set (21 tests pass). Earlier content is unchanged.

# Release 7.0.0: runs and analyses of the third UMUAI version

New training runs, CPU, one thread, update budget of release 3.10.0 (at most 2,000 updates, validation every 25, patience 8),
graph in the embedding refinement (attention bias off), listed in `kt/results_r21/run_list_r21.csv` (143 runs).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Positive control in the simulated worlds of release 6.0.0 (prerequisite-gated BKT with forgetting): full ladder on the true graph G* and on the log-built graph G | `empty`, `uni_emb` (U), `true_er_emb` (ER(G*)), `true_dp_emb`, `true_emb`, `er_emb`, `dp_emb`, `support_emb` | `sim_dbe`, `sim_a09` at 5%, 10%, 25%, subsamples 0-2 (132 runs; 10% subsample 0 of six conditions from release 6.0.0) | `src/r21_controls.py`, `jobs_r21_sim.txt` |
| XES3G5M KC routes (authored structure on a held-out corpus) | `route_emb`, `route_dp_emb` | 10%, subsamples 0-4 (10 runs) | `src/r21_controls.py`, `jobs_r21_xes.txt` |
| Reproduction | `empty` on XES3G5M, subsample 0 | 1 run, reproduces the archived first-attempt AUC exactly | `runs_r21/repro/` |

The KC routes come from `metadata/questions.json` and `kc_routes_map.json` of the original XES3G5M release (the pyKT concept ids
index `kc_routes_map.json`); leaf KCs that share a parent node are grouped in `graphs_r21/xes3g5m_route.json` (copy it to
`data/`). Rebuilding the simulated worlds with `src/r20_sim.py world <name>` reproduces `graphs_r20/<name>_world.npz` exactly,
and a rerun of `sim_a09`, 10%, subsample 0, `empty` reproduces its archived test AUC to the last digit.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| Positive control by world and size; XES3G5M routes | `src/r21_analyse.py` | `results_r21/positive_control.json`, `results_r21/xes_routes.json` |
| Decisions in the simulated worlds: target, frontier and KC-rate rules with a gate on the candidate set (none, G*, DP(G*), G100 of the logs), tracers given empty, G, G* or DP(G*) at 10% and 25% | `src/r21_sim.py <world>` | `results_r21/decisions_sim_<world>.json` |
| KC-rate decision rule, set-level agreement (Jaccard of near-tie sets, top-5 overlap), sensitivity to the target tau, seed ensembles of candidate scores | `src/r21_decisions.py` | `results_r21/decisions_more.json` |
| Minimum detectable effect of every exploratory term; seed ensembles on prediction; first-attempt references on one set of corpora; regret against AUC at 25% | `src/r21_stats.py` | `results_r21/stats_more.json` |
| G100 recomputed on every corpus; sensitivity of the support graph to s; recovery of G* | `src/r21_graphs.py` | `results_r21/graphs.json` |
| Figs. 2 and 3 of the manuscript | `src/r21_figures.py` | `results_r21/fig2_ladder.png`, `results_r21/fig3_positive_control.png` |
| Online Resource 5 and the run list | `src/r21_supplement.py` | `results_r21/online_resource_5.md`, `results_r21/run_list_r21.csv` |

Unit tests: `tests/test_kt_graphs.py` adds tests of the gate, the passed criterion, the support rule of Eq. (2) and the route
graph (18 tests pass). Release 6.0.0 content (NCA-KT, item level, DBE-KT22) is unchanged; the third UMUAI version uses its
item-level, DBE-KT22 and simulated-world runs.

# Release 6.0.0: runs and analyses of the second UMUAI version

New training runs: 304 on real corpora (kt/runs_r20) and 58 in two simulated worlds (kt/runs_r20_sim), all on a CPU
with one thread, under the update budget of release 3.10.0 (at most 2,000 updates, validation every 25, patience 8). Every
condition of r19_controls.py (and so of r14 and r13) is passed through r20_controls.py unchanged; the empty-graph control on
Statics 2011, subsample 0, was rerun on the rebuilt corpus and reproduces the archived test AUC to the last digit
(kt/runs_r20/repro).

| Run set | Conditions | Units | Script |
|---|---|---|---|
| NCA-KT: null-calibrated (three degree-preserving rewirings), mastery-conditioned prerequisite edges at the target, gate on the calibrated message, margin term on first attempts (constants fixed before the runs, not tuned) | `nca`, `nca_dp` (given DP(G)), ablations `nca_static`, `nca_nonull`, `nca_nogate`, `nca_nomargin`; `nca_map` (Junyi), `nca_expert`, `nca_llm` (DBE-KT22) | 10%: subsample 0 of eleven corpora (ablations), further units of the primary design (`nca`); 100%: subsample 0 | `src/r20_models.py`, `src/r20_controls.py` |
| Graph-free control of the margin term: empty-graph probe with 0.5 x cross-entropy of first attempts added to the loss | `empty_fa` | 10%: units of the primary design; 100% | `src/r20_controls.py` |
| Item-level probe (Q-matrix ladder) on corpora prepared with item identifiers | `q_kc`, `q_id`, `q_qm`, `q_rqm` (size-preserving random Q-matrix), `q_qm_g`, `q_qm_dp`, `q_diff` | ASSISTments 2009, 2012, 2017, Eedi, EdNet, Statics 2011, DBE-KT22 at 10%, subsample 0 (and 1 for the three smallest) | `src/prep_r20.py`, `src/r20_controls.py` |
| DBE-KT22 (new corpus): primary comparison, ladder, state channel, instructor relations (oriented by curriculum order) and a generated prerequisite graph with their rewirings, NCA-KT | `empty`, `support`, `support_emb`, `uniform_emb`, `er_emb`, `dp_emb`, `st_support`, `st_er`, `st_dp`, `expert_emb`, `expert_dp_emb`, `llm_emb`, `llm_dp_emb`, `nca`, `nca_dp`, `nca_expert`, `nca_llm` | five subsamples at 10%; 100% | `src/prep_r20.py dbe`, `src/r20_controls.py` |
| Simulated worlds with a known prerequisite graph (prerequisite-gated BKT with forgetting on the KCs of DBE-KT22 and ASSISTments 2009) | `empty`, `support_emb`, `er_emb`, `dp_emb`, `true_emb`, `true_dp_emb`, `st_true`, `st_true_dp`, `nca`, `nca_dp`, `nca_true` (models saved as `.pt`) | 10% (two seeds), 100% | `src/r20_sim.py world`, `src/r20_controls.py` |

Job lists: `jobs_r20_a.txt` to `jobs_r20_d.txt` (b and c were replaced by d before they finished; d is the list that was run to the
end). Queue: `bash src/r20_runq.sh <jobs file> 2`.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| NCA-KT terms, ablations, reweighting control, gate values; item-level ladder; DBE-KT22 terms; simulated-world prediction terms | `src/r20_analyse.py` | `results_r20/analysis.json` |
| Closed loop: 500 new simulated learners, 20 warm-up and 40 adaptive steps; target, stabilized (Algorithm 4), frontier, oracle, oracle-frontier, curriculum and random policies; gain, steps to five new masteries, frustration, regret, seed agreement | `src/r20_sim.py loop <world>` | `results_r20/closed_loop_<world>.json` |
| Online Resource 5 of the revision and the list of runs | `src/r20_supplement.py` | `results_r20/online_resource_5.md`, `results_r20/run_list_r20.csv` |

Data: `src/prep_r20.py` writes, for the corpora whose release names an item below the KC, the KC-level file of prep.py (checked
identical to it with `--check`) and `data/<name>_q.parquet` with the item of every interaction; it also prepares DBE-KT22 from the
public copy `Unggi/dbe-kt22_raw_data` (first KC per question; 140 of 212 questions carry more than one KC). `data/dbe_kt22_llm.json` (copy in `graphs_r20/`)
is the generated prerequisite graph (written by the generative AI assistant used in this study from KC names and descriptions;
unedited). `data/sim_<world>.parquet`, `_true.json` and `_world.npz` are regenerated by `src/r20_sim.py world <world>`; the graphs and parameters of both worlds, and the instructor relations of DBE-KT22 as prepared, are copied to `graphs_r20/`.
Unit tests: `tests/test_kt_graphs.py` adds five tests (NCA-KT with a closed gate equals the empty-graph read-out; its nulls keep
degrees; all-KC scoring equals the forward pass; the random Q-matrix keeps items per KC; simulated learners share random numbers).

# Release 5.0.0: runs and analyses of the revision for User Modeling and User-Adapted Interaction (UMUAI)

New training runs (kt/runs_r19, 142 run files; 11 more in kt/runs_r19/repro), all on a CPU with one thread, under the
update budget of release 3.10.0 (at most 2,000 updates, validation every 25, patience 8), 10% of the training learners unless stated.
Every condition of r14_controls.py is passed through r19_controls.py unchanged, so archived conditions reproduce their test AUC.

| Run set | Conditions | Units | Script |
|---|---|---|---|
| Transfer of structure: support graph of all training learners (G100) given to the probe at 10% | `g100_emb`, `dp100_emb` (its degree-preserving rewiring), `st_g100`, `st_dp100` | subsample 0 of ten corpora | `src/r19_controls.py` |
| PDKT (Chen et al. 2018): graph in the training loss, KC-level ranking penalty, lambda = 1, at most 512 edges per update | `pdkt_empty` (= DKT), `pdkt_er`, `pdkt_dp`, `pdkt_support` | subsample 0 of ten corpora | `src/r19_controls.py` |
| Three training seeds per subsample | `empty`, `support` with `--rep 1, 2` (seeds 100, 200) | subsample 0 of the six larger corpora (the four small corpora have them since release 3.6.0) | `src/r19_controls.py` |
| 5% probes for the decision analysis, with candidate scores (`_cand.npz`) | `empty`, `--rep 0, 1, 2`, `--dump` | subsample 0 of ten corpora | `src/r19_controls.py` |
| 500-interaction cap on two larger corpora | `KT_MAXLEN=500`: `empty`, `support_emb` | ASSISTments 2012 and Eedi, subsample 0 | `src/r19_controls.py` |
| XES3G5M without multi-KC questions | `empty`, `support` on `xes3g5m1` | subsamples 0 and 1 | `src/prep_r19.py`, `src/r19_controls.py` |
| Reproduction of archived runs on the rebuilt corpora | `empty` | subsample 0 | `runs_r19/repro/` |

Job lists: `jobs_r19.txt`, `jobs_r19_len500.txt`, `jobs_r19_xes.txt`, `jobs_r19_b.txt` (the last was only partly run: extensions to
subsample 1, not used by the manuscript). Queue: `bash src/r19_runq.sh <jobs file> 2`.

Analyses (no training):

| Analysis | Script | Output |
|---|---|---|
| First-attempt references (KC rate, PFA-style logistic model) and pooled, per-learner and within-KC AUC on the 32 units at 10%; graph quality by training size (edges, recall and precision against G100, reciprocal pairs of G and DP(G)) | `src/r19_baselines.py` | `results_r19/baselines.json`, `results_r19/graph_quality.json` |
| Primary comparison with four interval methods, balanced 50-unit design, three-seed design and delta_seed, Benjamini-Hochberg over the exploratory terms, transfer, PDKT, cap 500, XES3G5M without multi-KC questions | `src/r19_stats.py` | `results_r19/stats.json` |
| Next-KC decisions: 28 decision models per corpus (5%, 25%, 100%), Rasch and PFA-style learning simulators, target, easiest and stabilized target rules (tolerance band and curriculum tie-break), agreement, regret against first-attempt AUC | `src/r19_decisions.py` | `results_r19/decisions.json`, `results_r19/decisions_rows.csv` |
| Fig. 5 of the revision | `src/r19_figures.py` | `results_r19/fig5_decisions.png` |
| Online Resource 4 of the revision | `src/r19_supplement.py` | `results_r19/online_resource_4.md` |
| List of the runs of this release | `src/r19_run_list.py` | `results_r19/run_list_r19.csv` |

Data: the corpora were rebuilt from the public copies listed in the top-level README (Hugging Face); every rebuilt corpus
matches Table 1 of the manuscript, and the empty-graph control on subsample 0 reproduces the archived test AUC to the last digit
(`runs_r19/repro/`; EdNet against the rebuilt copy of release 3.7.0). Unit tests: `tests/test_kt_graphs.py` adds tests of the
PDKT penalty, the stabilized rule and DP(G) of a larger graph (9 tests pass).

# Release 4.1.0: reference points for decision agreement, inventory of every run

No new runs and no changed results. Two scripts for the seventh version of the IEEE TLT manuscript:

| Analysis | Script | Output |
|---|---|---|
| Chance agreement (1 / number of candidates) and tolerance-based agreement (within 0.01 of the other model's best value; in its top five) of next-KC choices, same decisions and crossed-seed pairs as `r14_analyse.py` (25%, subsample 0, `runs_r13`/`runs_r14` `*_cand.npz`) | `src/r18_decision_agreement.py` | `results_r18/r18_decision_agreement.json` |
| Inventory of the 2,025 runs of releases 2.0.0 to 3.4.0 (learning curve `r2/runs` with `src = R2`, `runs_r5`, `runs_r6`) by set, model and fraction; manifest of every run file in the archive | `src/r18_run_sets.py` | `results_r18/run_sets_r18.csv`, `results_r18/run_manifest.csv` |

With 3,908 training runs in all: 2,025 (releases 2.0.0 to 3.4.0) + 721 (3.5.0 to 3.8.0) + 630 (3.10.0) + 315 (3.11.0) + 217 (3.13.0).
The manifest also lists run files that the article does not count (reruns in `*/repro`, `*/base`, and `r2/pyktp/runs`).

# Release 4.0.0: standalone repository

No new runs and no changed results. The code and run files of this study move to their own repository and Zenodo record. The
imports of a separate graph package in four release-2.0.0-era scripts became optional (see the top-level README), and
`theory/` is not included. A rerun of `r16_controls.py --data statics11 --sub 0 --cond empty` without that package reproduces
the archived test AUC (0.74711) to the last digit, and `tests/test_kt_graphs.py` passes.

# Release 2.0.0: fuzzy prerequisite KGs for neural knowledge tracing

Adds the knowledge-tracing experiments of the Neurocomputing manuscript.

| Step | Script | Output |
|---|---|---|
| Download public corpora (USTC EduData mirror) and preprocess: 8 corpora, <=6,000 learners, first 200 interactions | `src/prep.py a09 a12 a15 a17 junyi alg05 eedi ednet` | `data/<corpus>.parquet` |
| Fuzzy KGs from training learners (order-preserving, co-practice), candidate graphs, audits; `FRAC=0.1` for the sparse regime | `src/graphs.py <corpora>` | `graphs/<corpus>[_f10]_{transition,copractice}.npz`, `_audit.json` |
| Expert structures | `src/expert.py junyi eedi algebra05 ednet` | `graphs/<corpus>_expert.npy` |
| DKT, SAKT, GKT, FKG-KT training (CPU) | `src/train.py --data <c> --frac <f> --model {dkt,sakt,gkt,fkgkt2} [--construction ..] [--graph ..] --seed s`; queue runner `src/runner.py` | `runs/<tag>.json`, `_pred.npz` |
| DKT-influence (neural) KG | `src/dktgraph.py <corpora>` (after DKT seed 0) | `graphs/<corpus>_dktinf.npz` |
| Algorithm 1 on the new graphs | `src/nulltests.py <corpora>` | `results/graphs/nulltests_all.json` |
| Lemma 1 covariance term, Proposition 1 bound and certificate, counterexamples | `theory/covbound.py`, `theory/covbound_new.py`, `theory/counterexample.py` | `theory/*.json` |
| Tables, bootstrap, Wilcoxon, figures | `src/final.py`, `src/figures.py`, `assemble.py` | `results/results.json` |

Per-run JSON files of all 527 training runs are in `results/runs/`. Prediction files are not included (size); `train.py` regenerates them.

# Release 2.1.0: recency and degree-preserving controls

Adds the runs of Section 6.6 of the manuscript (recency and degree-preserving controls), the
rerun empty-graph control of Table 4, a repetition of the support-versus-control comparison at 5%,
10%, 25% and 100% of the training learners, one cell with a larger learning rate for the graph
scalars, and two corpora (Bridge to Algebra 2006, Statics 2011). The model is `models.FKGKT2` of
release 2.0.0; `r5_controls.FKGKT3` only adds the optional recency term and logs the learned scalars.
Seed 0 on sample 0 of the 10% regime reproduces the archived run (Algebra 2005, support graph:
test AUC 0.7379, first attempts 0.7088).

| Step | Script | Output |
|---|---|---|
| Preprocess (adds `bridge06`, `statics`; raw files from base.ustc.edu.cn/data/) | `src/prep.py a09 a15 alg05 statics bridge06 eedi ednet a12 a17` | `data/<corpus>.parquet` |
| Junyi with little memory (same learners as release 2.0.0) | `src/prep_junyi_lowmem.py` | `data/junyi.parquet` |
| One run (graph of the subsample built on the fly) | `src/r5_controls.py --data <c> --frac <f> --sub <s> --cond {empty,support,recency,suprec,rewired} [--seed k] [--lr_scalar x]` | `runs_r5/<tag>.json`, `_pred.npz`; `graphs_r5/` |
| Queue | `src/r5_runner.py jobs_a.txt 2` (then `jobs_b.txt`, `jobs_c.txt`) | |
| Table 5, learning-curve repetition, mixed model with leave-one-corpus-out, diagnostics | `src/r5_analyse.py` | `results_r5/r5_results.json` |
| Table 4 (graph inputs of release 2.0.0 against the rerun control), per-seed Algebra 2005 and Eedi | `src/r5_table4.py` (reads `results/runs/`) | `results_r5/table4_r5.json` |

Every run file records test AUC on all predictions and on first attempts, ACC, RMSE, ECE (15 bins),
the number of first-attempt predictions, the share of first attempts whose preceding KC is a
prerequisite of the target in the support graph, epochs run and whether the 30-epoch cap was hit,
the learned beta_pre, beta_suc, beta_same, beta_rec and the mean norm of the graph message.
Subsample s >= 1 is drawn with seed 12345 + s, without replacement and independently of the others;
subsample 0 is the 10% sample of release 2.0.0. Prediction files (`*_pred.npz`) are not included
(size); their SHA-256 checksums are in `results_r5/pred_checksums_sha256.txt`.

# Release 3.1.0: training budget by updates, and two further graph controls

Adds `src/r6_controls.py` (training and evaluation), `src/r6_analyse.py` (all statistics), run files in
`runs_r6/` and results in `results_r6/r6_results.json`. The model and data pipeline are those of
`src/r5_controls.py`; with `--budget epochs` and an existing condition the script reproduces the run
of release 2.1.0 exactly (Statics 2011, 10%, subsample 0, support graph: test AUC 0.7450).

| Step | Script | Output |
|---|---|---|
| One run, budget by epochs (30 epochs, patience 3) or by updates (at most 2,000 updates, validation every 25, patience 8 evaluations) | `src/r6_controls.py --data <c> --frac <f> --sub <s> --cond {empty,support,rewired,er,degfeat} --budget {epochs,steps}` | `runs_r6/<tag>.json`, `_pred.npz` |
| Queue (two workers) | `src/r6_runq.sh runs_r6/jobs/jobs_e.txt` (job lists of the original run in `runs_r6/jobs/`, run in the order a, c, d, e; finished runs are skipped) | |
| Update counts of every learning-curve run, pooled support-versus-control comparison (kt/r2 runs and runs_r5), bootstrap and mixed-model intervals, step-budget table, controls table, run counts by set | `src/r6_analyse.py` | `results_r6/r6_results.json` |

Conditions added: `er`, a directed Erdős–Rényi graph with as many edges as the support graph of the
subsample (uniform over ordered pairs, no self-loops, no reciprocal pairs, seed 2000 + s); `degfeat`,
the empty graph plus the standardised log in- and out-degree of every KC in the support graph,
mapped by a learned linear layer into the KC embedding before the layer normalisation.
Subsamples are drawn as in release 2.1.0 (subsample s >= 1 with seed 12345 + s). The learning-curve
runs of `kt/r2` draw subsample s >= 1 with seed 12345 + 1000 s, so the two sets share subsample 0
only; the pooled comparison averages the two runs on subsample 0. Prediction files are not
included (size); their SHA-256 checksums are in `results_r6/pred_checksums_sha256.txt`.

# Release 3.2.0: zero-initialised degree feature, complete random-graph controls

Adds the condition `degfeat0` to `src/r6_controls.py`: the degree-feature control with its linear map
initialised at zero (weight and bias), so that at the first update the model is the empty-graph
control and departs from it only through training. With `degfeat` (release 3.1.0) the map has
PyTorch's default random initialisation and adds a fixed random vector to every KC embedding, which
the tracers on the smallest corpora, with a few dozen updates, do not undo. Also adds the Erdős–Rényi
control on subsamples 3 and 4 at 10% under the epoch budget (so that it is paired with every
subsample of release 2.1.0), and, under the update budget, the Erdős–Rényi control on the six larger
corpora and the degree-preserving control on their subsample 1. Every other condition and run file is
unchanged; with an existing condition the script reproduces the archived runs (Statics 2011, 10%,
subsample 0, support graph: 0.7450 under the epoch budget, 0.7557 under the update budget; EdNet,
update budget, 0.6736; ASSISTments 2012, epoch budget, 0.7049).

| Step | Script | Output |
|---|---|---|
| Preprocessing: `src/prep.py` with one corpus per call (`a12` and `ednet` draw their learners from a fresh generator); Junyi with `src/prep_junyi_lowmem.py` | | `data/<corpus>.parquet` |
| Runs of this release (job list in `runs_r6/jobs/jobs_f.txt`) | `src/r6_runq.sh runs_r6/jobs/jobs_f.txt` | `runs_r6/<tag>.json` |
| Controls table at 10% (lower block), update-budget table with rows of four corpora reported as descriptive and outside the Holm family, comparisons of the graph controls pooled over both budgets with bootstrap and mixed-model intervals, recency control with intervals, learned scalars under the update budget, share of first attempts by corpus, run counts by set | `src/r32_analyse.py` | `results_r6/r32_results.json`, `results_r6/run_counts.csv` |

`results_r6/r6_results.json` (release 3.1.0) is left as it was.

# Release 3.3.0: channel-separating controls and analyses of the training budget

Adds four conditions to `src/r6_controls.py` that read a graph at one of the probe's two entry points
only: `support_emb` and `er_emb` (the graph in the embedding refinement of Eq. (2), with the
prerequisite and successor terms of the attention bias of Eq. (3) given a zero matrix) and
`support_att` and `er_att` (the graph in the attention bias only, with the neighbour matrices of
Eq. (2) set to zero). Each variant is built from the full-graph model and then has one matrix
zeroed, so its initial weights are those of the full-graph run with the same graph. 128 runs under
the update budget at 10% (job list `runs_r6/jobs/jobs_g.txt`).

`src/r33_analyse.py` writes `results_r6/r33_results.json`, `results_r6/table6_upper_by_corpus.csv`
and `results_r6/checkpoint_updates.csv`: the rise of the graph gain from 5% to 10% under the two
budgets on the same corpus x subsample units, with a bootstrap interval for the difference of the
rises; the updates to the selected checkpoint by corpus under the two budgets; the per-corpus values
of the upper rows of Table 6; the graph controls pooled over both budgets with a fixed effect for
the budget; and the channel-separating controls. These are the tables of Supplementary Section S8.
Earlier results files are unchanged.

# Release 3.4.0: robustness of the main comparisons and decision-level metrics

Adds `src/r34_analyse.py`, which reads the archived run files only (no new training runs) and writes
`results_r6/r34_results.json`:

- for the main comparisons (the support graph against the empty-graph control, pooled over the two
  sets of epoch-budget runs at 10% and 25%, and under the update budget at 10%; the recency,
  degree-preserving and Erdos-Renyi controls on first attempts at 10%): the mean of corpus means, a
  corpus-then-subsample bootstrap interval, a mixed-model interval (random intercept per corpus) and
  leave-one-corpus-out summaries (range of the mean, smallest number of corpora with a positive
  difference, largest Wilcoxon p over the nine remaining corpora);
- accuracy at the 0.5 threshold, RMSE and ECE of the support graph against the control on all test
  predictions, by training budget and size;
- the number of test predictions and first attempts per corpus at 10%;
- the expected overlap between two subsamples of one corpus (m^2 / N learners, a share m / N of each).

- refits of the learning-curve mixed model (random slope; regressor centred within corpus; without
  the 100% cell);
- the learned attention scalars in the channel-separating runs of release 3.3.0.

These are the values of Table 9 and Sections 6.2, 6.7 and 6.10 of the manuscript. The mixed model needs
`statsmodels` (added to `requirements.txt`). Run with `KT_ROOT=<checkout>/kt python kt/src/r34_analyse.py`.

New runs of this release (update budget, 10% of the training learners, the subsamples of Table 6:
five on Statics 2011, Algebra 2005, Bridge to Algebra and ASSISTments 2017, two on the other six):

| Step | Script | Output |
|---|---|---|
| One run | `src/r7_controls.py --data <c> --frac 0.1 --sub <s> --cond {empty,support,uniform_emb,empty_l2,support_l2} [--l2 x] [--lr x]` | `runs_r7/<tag>.json`, `_pred.npz` |
| Queue (two workers; job list `runs_r7/jobs/jobs_h.txt`) | `src/r7_runq.sh runs_r7/jobs/jobs_h.txt` | |
| Analysis | `src/r7_analyse.py` | `results_r7/r7_results.json` |

Conditions: `uniform_emb`, the complete graph read in the embedding refinement only (every KC mixed with
the mean embedding of all other KCs; the attention bias gets a zero matrix); `empty_l2` and
`support_l2`, the control and the support graph with the penalty lambda * mean_k ||E_k - mean_j E_j||^2
on the KC embedding table, lambda in {1e-4, 1e-3, 1e-2, 1e-1}; `--lr 0.005` and `--lr 0.01` for the
control and the support graph (default 0.002). On the six larger corpora the shrinkage grid is
{1e-3, 1e-2, 1e-1} and both grids were run on subsample 0 only; 396 runs in all. Per-prediction files keep the target KC, which the
analysis uses to split first attempts by the training interactions on the target KC (terciles within
corpus), to decompose first-attempt AUC into within-KC and between-KC parts, and to score a trivial
predictor (training-set correct rate of the target KC). `empty` and `support` reproduce the archived
runs of release 3.1.0 on the same subsamples. Prediction files are not included (size); their SHA-256
checksums are in `results_r7/pred_checksums_sha256.txt`. Raw corpora: the Junyi archive on the EduData
mirror holds a problem log over 2 GB that some RAR extractors cannot unpack; `unrar` works.
Earlier results files are unchanged.

# Release 3.14.0: analyses for the fifth version of the IEEE TLT manuscript

Not archived on its own: releases 3.13.0 and 3.14.0 are archived as part of version 4.0.0 (see the top-level README). No new training runs.

| Analysis | Script | Output |
|---|---|---|
| The first-attempt gain across the ten corpora: mean and median over corpora (32 and 50 units), corpus features (KCs, training interactions per KC at 10%, share of first attempts, edges of G per KC, share of edges inside one unit) and their Spearman correlations with the gain, exact or Monte Carlo permutation p | `src/r17_between_corpora.py` | `results_r17/r17_between_corpora.json` |

# Release 3.13.0: runs and analyses for the fourth version of the IEEE TLT manuscript

Not archived on its own; part of version 4.0.0.

New runs (CPU, one thread, torch 2.15.0+cpu, update budget at 10% of the training learners, training seed = subsample), on the ten
corpora rebuilt from the public copies listed under release 3.7.0. A rerun of the empty-graph control on subsample 0 of Statics 2011,
ASSISTments 2012, ASSISTments 2015, Bridge to Algebra, Junyi and EdNet (`runs_r16/repro/`) reproduces the archived test AUC to the last
digit on every corpus (EdNet: the rebuilt copy of release 3.7.0, `runs_r13`).

| Set | Conditions | Units | Script |
|---|---|---|---|
| Balanced subsamples | `empty`, `support` (both entry points) | subsamples 2-4 of the six larger corpora (36 runs), so that every corpus has five | `src/r16_controls.py` (passes through to `r14_controls.py`) |
| Junyi with five subsamples | `support_emb`, `map_emb`, `st_empty`, `st_support`, `st_map` | Junyi, subsamples 2-4 (15 runs) | as above |
| Other log-based constructions | `dkt_emb`, `corr_emb`, `st_dkt`, `st_corr`, `st_dpdkt` | the 32 units of the ladders (160 runs) | `src/r16_controls.py` |

`dkt`: conditional-influence graph of a DKT trained on the subsample (same budget and seed), the |E(G)| pairs with the largest
J[i, j] = y(j | i) / sum_k y(j | k), the larger direction of each pair; the DKT graph and the DKT AUC are cached in
`graphs_r16/`. `corr`: the |E(G)| pairs whose proportions correct are most correlated across training learners (at least 10 in
common), directed from the KC met earlier to the one met later. `dpdkt`: degree-preserving rewiring of `dkt`. Both new graphs have
as many edges as the support graph G of the subsample and no reciprocal pair.

| Analysis | Script | Output |
|---|---|---|
| Balanced subsamples, other constructions, Junyi with five subsamples; classes at delta = 0.001, 0.002, 0.003 | `src/r16_analyse.py` | `results_r16/r16_results.json` |
| Decision-based reference point for delta: regret of the target and easiest-KC rules under a Rasch simulated learner against first-attempt AUC, 16 decision models per corpus at 25% | `src/r16_decision.py` | `results_r16/r16_decision.json` |
| Unit tests of the graph constructions | `tests/test_kt_graphs.py` (repository root) | |

Run with `PYTHONPATH=<checkout> KT_ROOT=<kt dir with data/> KT_RAW=<raw dir> bash src/r14_runq.sh jobs_r16_e1.txt 2` (then
`jobs_r16_e2.txt`, `jobs_r16_e3.txt`; the condition `dpdkt_emb` is implemented but was not run), then the two analysis scripts. Prediction
files are included.

# Release 3.12.0: third version of the IEEE TLT manuscript (analyses only)

Zenodo: 10.5281/zenodo.24435807 (concept DOI 10.5281/zenodo.24131157); this deposit also holds release 3.11.0.

Analyses for the third version of *When Does a Concept Graph Help a Knowledge Tracer? Null-Graph Controls for
First-Attempt Predictions on Ten Corpora* (IEEE TLT). No model is trained: every number comes from run files of
releases 3.7.0 to 3.11.0. Supplementary Section S10 of the manuscript reports them.

| Analysis | Script | Output |
|---|---|---|
| Entry point x edge term: (G - DP) in the state channel minus (G - DP) in the embedding refinement, and the same for the degree, KC-input and total terms, on the 32 units at 10% that carry both ladders (`runs_r9`, `runs_r7`, `runs_r13`); every ladder term with its 90% interval, TOST p and class at delta = 0.001, 0.002, 0.003; the update-budget gain at 10% (`runs_r6`) | `src/r15_analyse.py` | `results_r15/r15_results.json` |
| Each claim of Table VI at delta = 0.001, 0.002, 0.003 (classes B, N, S, E, U; intervals of release 3.11.0 taken from Supplementary Section S9) | `src/r15_delta.py` | `results_r15/r15_delta.json` |
| Regret of next-KC choices at 25% (support graph and control, seeds 0, 100, 200; candidate files of `runs_r13`, `runs_r14`) under six simulated learners: the empty, support and random-code probes at 100% (seed 0), the three-seed means of the empty and support probes (reproducing Supplementary Table S9.19) and a Rasch model fitted to the test learners' answers | `src/r15_regret.py` | `results_r15/r15_regret.json` |
| Update-budget gain at 10% with subsamples 0 and 1 only on every corpus | `src/r15_subsample2.py` | `results_r15/r15_subsample2.json` |

Run with `python src/r15_analyse.py && python src/r15_delta.py && python src/r15_regret.py && python src/r15_subsample2.py`
from `kt/` (numpy, pandas, scipy, statsmodels). The recomputed terms reproduce Tables III and IV of the manuscript to the
fourth decimal.

`prereg/replication_plan_r14.md` is the analysis plan of the replication of release 3.11.0. Its SHA-256,
a6dd03b238f8cbd948150103fd2b8bd43a79ab223d5fac7d72758432acdd2f6d (`prereg/replication_plan_r14.sha256`), is the checksum
written at 2026-11-21 04:30 UTC, four minutes before the first replication run; the checksum was recorded in the author's
working copy and first published with the runs, without a third-party timestamp. The run files, scripts and results of
release 3.11.0 (`runs_r14`, `src/r14_*.py`, `src/prep_r14.py`, `results_r14`) were merged from the author's archive of
that release without change; its plan file is identical to the one above.
# Release 3.11.0: second revision for IEEE Transactions on Learning Technologies

Runs and analyses for the second revision of the manuscript *When Does a Concept Graph Help a Knowledge Tracer? Null-Graph
Controls for First-Attempt Predictions on Ten Corpora* (IEEE TLT). Every run is on a CPU with one thread (`NT=1`), under the
update budget (at most 2,000 updates, validation every 25, patience 8), on the corpora rebuilt as under release 3.7.0, and
pairs with runs on the same corpus x subsample unit and device. `src/r14_controls.py` reproduces every condition of
`src/r13_controls.py` (Statics 2011, 10%, subsample 0, empty graph: 0.74711, as archived).

Confirmatory replication. `prereg/replication_plan_r14.md` was written before any run on the two held-out corpora; its SHA-256
(`prereg/replication_plan_r14.sha256`, a6dd03b238f8cbd948150103fd2b8bd43a79ab223d5fac7d72758432acdd2f6d) was recorded at
2026-11-21 04:30 UTC and the queue started at 04:34 UTC. The plan was not changed afterwards.

| Set | Conditions | Units | Script |
|---|---|---|---|
| Next-KC decisions with seeds crossed, 25% | `support` and `empty` with `--rep 1`/`--rep 2` and `--dump` (seed 0 and `empty --rep 1` from `runs_r13`) | 10 corpora, subsample 0 | `src/r14_controls.py` |
| Replication on XES3G5M and Eedi tasks 1-2 (held out) | `empty`, `support`, `support_emb`, `rvec_emb`, `st_empty`, `st_er`, `st_dp`, `st_support` | 2 corpora x 5 subsamples at 10% | `src/prep_r14.py`, `src/r14_controls.py` |
| All training learners, three seeds | `empty`, `support`, `rvec_emb` with `--rep 1`/`--rep 2` and `--dump` (seed 0 from `runs_r13`) | 10 corpora at 100% | `src/r14_controls.py` |
| Curriculum-unit null and authored graphs | `unit_emb`, `st_unit` (unit-preserving random graph), `clique_emb`, `st_clique` (authored grouping); `map_emb`, `st_map` (Junyi prerequisite map) | 21 units of six corpora at 10% (Junyi map: 2) | `src/r14_controls.py` |
| Cap of 500 interactions | `empty`, `support_emb`, `support` with `KT_MAXLEN=500` | Statics 2011, Algebra 2005, 5 subsamples | `src/r14_controls.py` |
| GKT on one device (CPU) | `gkt_er`, `gkt_rewired` on the nine CPU units that lacked them; `gkt_clique` | 16 units (complete ladder); 9 units (grouping) | `src/r9_controls.py`, `src/r14_controls.py`, `--out runs_r14/gkt` |

Graphs added in `src/r14_controls.py`: `unit` (UR(G)) has as many edges as the support graph G, as many of them inside one
curriculum unit as G, each drawn uniformly among the unlinked pairs of its class and directed from the KC that training learners
meet earlier (mean index of first encounter) to the later one (seed 7000 + s); `clique` links every pair of KCs in one unit
(units from `data/<corpus>_groups.json`, written by `prep.py`); `map` is the Junyi prerequisite map (`junyi_Exercise_table.csv`).

Data of the replication (`src/prep_r14.py`): XES3G5M from Hugging Face `Atomi/XES3G5M_interaction_sequences` (pyKT form;
rows with `selectmasks = 1` and `is_repeat = 0`, i.e. the first KC of each answered question); Eedi tasks 1-2 from
`Lucy9999/NIPS34` (`train_data/train_task_1_2.csv`, `metadata/answer_metadata_task_1_2.csv`,
`metadata/question_metadata_task_1_2.csv`; KC = level-3 subject, unit = its level-2 parent). Same caps and draws as `prep.py`.

| Analysis | Script | Output |
|---|---|---|
| Equivalence (two one-sided tests against 0.002 AUC), minimal detectable effects and bootstrap intervals for every ladder term; crossed-seed decisions; regret under simulated learners (mean of three 100% probes); 100% with three seeds; the replication by the rules of the plan; the twelve corpora pooled; curriculum null and authored graphs; cap of 500; GKT ladder on one device; Fig. 4 values | `src/r14_analyse.py` (with `src/r14_common.py`) | `results_r14/r14_results.json` |
| Figs. 2-4 of the article | `src/r14_figures.py` | `results_r14/fig2_learning_curve.png`, `fig3_ladder.png`, `fig4_effect_scale.png` |
| Run inventory (Supplementary Table S6.10, lowest block) | `src/r14_inventory.py` | `results_r14/run_sets_r14.csv` |

Run with `PYTHONPATH=<checkout> KT_ROOT=<kt dir with data/> bash src/r14_runq.sh jobs_r14.txt 2`, then
`KT_ROOT=<kt dir> python src/r14_analyse.py`. Prediction and candidate files are included.

# Release 3.10.0: revision runs for IEEE Transactions on Learning Technologies

Zenodo: 10.5281/zenodo.24410983 (concept DOI 10.5281/zenodo.24131157).

New runs and analyses for the revision of the manuscript *When Does a Concept Graph Help a Knowledge Tracer? Null-Graph
Controls for First-Attempt Predictions on Ten Corpora* (IEEE TLT). Every run is on a CPU with one thread (`NT=1`,
torch 2.15.0+cpu), on the ten corpora rebuilt as under release 3.7.0, under the update budget (at most 2,000 updates,
validation every 25, patience 8), and pairs with runs on the same corpus x subsample unit and device. A rerun of an archived
condition reproduces its test AUC to the last digit (Statics 2011, 10%, subsample 0, empty graph: 0.74711; the four EdNet
reruns reproduce `runs_r10` exactly). 630 runs: 600 in `runs_r13`, 30 GKT runs in `runs_r13/gkt`.

| Set | Conditions | Units | Script |
|---|---|---|---|
| State-routing channel inside the probe (entry point S) | `st_empty`, `st_uniform`, `st_er`, `st_dp`, `st_support` | 32 units at 10% | `src/r13_controls.py` |
| SAKT-E on a CPU | `sakte_empty`, `sakte_uniform`, `sakte_er`, `sakte_support`, `sakte_rvec`, `sakte_rvecF` | 24 units at 10% (six corpora) | `src/r13_controls.py` |
| Capacity controls | `empty_d128` (every width doubled), `tvec_emb` (random codes made trainable) | 32 units at 10% | `src/r13_controls.py` |
| Learning rate for the random code | `rvec_emb` with `--lr 0.005` and `--lr 0.01` (empty-graph control from `runs_r7`) | 32 units at 10% | `src/r13_controls.py` |
| EdNet reruns on the data rebuilt for this release | `empty`, `rvec_emb`, `empty --lr 0.005`, `empty --lr 0.01` | 2 units | `src/r13_controls.py` |
| Update budget at 25% and 100% | `empty`, `support`, `support_emb`, `rvec_emb` (25%, subsamples 0-2); `empty`, `support`, `rvec_emb` (100%); `empty --rep 1` (25%, subsample 0) | 30 + 10 units | `src/r13_controls.py --dump` |
| GKT with the complete graph, on a CPU | `gkt_uniform` on the five CPU units of releases 3.5.0/3.6.0; `gkt_empty`, `gkt_support`, `gkt_uniform` rerun on a CPU on the GPU units of release 3.5.0 (16 units in all) | 16 units at 10% | `src/r9_controls.py --out runs_r13/gkt` |

`--dump` writes `<tag>_cand.npz`: for at most 400 test learners at positions t in {10, 25, 50, 100, 150}, the predicted
probability of a correct first attempt at every KC the learner has not attempted by then (float16), and the mask of the
KCs already attempted. A position-t score at the KC actually attempted next equals the per-prediction file to float16
precision. The per-prediction files of this release also keep `uid`, the index of the test learner.

| Analysis | Script | Output |
|---|---|---|
| Update budget along the learning curve (Holm over six tests); capacity, learning-rate, SAKT-E, state-channel and GKT ladders; the reordered ladder empty -> RV(F) -> RV -> ER -> DP -> G; next-KC decision agreement and 0.5-threshold flips; weighting by first attempts and leaving out the four small corpora | `src/r13_analyse.py` | `results_r13/r13_results.json` |
| What the support graph encodes: edges within a curriculum unit against an Erdos-Renyi graph, Junyi edges in the published prerequisite map, ASSISTments 2009/2017 transitions inside one assignment; KCs per learner, run length and the share of first attempts per corpus | `src/r13_graph_audit.py` (needs the raw Junyi exercise table and the raw ASSISTments 2009/2017 files) | `results_r13/graph_audit.json` |
| Run inventory of this release (Supplementary Table S6.10, lower block) | `src/r13_inventory.py` | `results_r13/run_sets_r13.csv` |
| Figs. 2 and 3 of the TLT article: the learning curve with the update-budget points at 5%, 10%, 25% and 100%, and the ladder for every entry point (embedding refinement, state channel, SAKT-E, GKT with the CPU rows for the complete graph) | `src/r13_figures.py` | `results_r13/fig2_learning_curve.png`, `results_r13/fig3_ladder.png` |

Run with `PYTHONPATH=<checkout> KT_ROOT=<kt dir with data/> bash src/r13_runq.sh jobs_r13.txt 2`, then
`KT_ROOT=<kt dir> python src/r13_analyse.py`. Prediction and candidate files are included.

# Release 3.9.0: first-attempt contrasts of the random-vector controls by training data on the target KC

No new training runs. `src/r12_analyse.py` reads the run and per-prediction files of `runs_r7`, `runs_r9`, `runs_r10` and
`runs_r11` (the same 32 units and the same choice of runs per corpus as `src/r11_analyse.py`) and the rebuilt corpora of
release 3.7.0, from which it counts n_k, the training interactions on KC k in each subsample. Before any number is computed,
the test targets and responses of each rebuilt corpus are compared with the per-prediction files of every condition; all 32
units agree at every test prediction.

1. First attempts at KCs with n_k = 0 against first attempts at KCs with n_k > 0, for `rvec_emb`, `rvecF_emb`, `rvec1_emb`,
   `rvec1F_emb`, `erR_emb` and `support_emb` against `empty`, and for `rvec_emb - rvecF_emb` and `rvec1_emb - rvec1F_emb`
   (the values of `r11_analyse.py`, section 3, are reproduced exactly).
2. Pooled quintiles of log10(n_k + 1) over the first attempts of all units, as in `r9_analyse.py` (section 5), with cuts
   computed once on the empty-graph control: the AUC difference per unit and quintile, its summary per quintile, and the slope
   per decade of n_k from a mixed model with a random intercept per corpus (153 unit-quintiles).
3. Inventory of the run sets of Section 5.4 of the manuscript, releases 3.5.0 to 3.8.0 (721 runs: 268 on a GPU, 453 on a
   CPU), in `results_r12/r12_results.json` and as `results_r12/run_sets_section54.csv` (Supplementary Table S6.10).

| Step | Script | Output |
|---|---|---|
| Rebuild the corpora (as in release 3.7.0) | `src/prep.py <corpus>` one corpus per call; `src/prep_junyi_lowmem.py` | `data/<corpus>.parquet` |
| Analysis | `PYTHONPATH=<checkout> KT_ROOT=<kt dir with data/> python src/r12_analyse.py` | `results_r12/r12_results.json`, `results_r12/run_sets_section54.csv` |

Names of run and result directories. The suffixes r5 to r11 of `runs_r*` and `results_r*`, and r12 of `results_r12`, number
the run sets and analyses in the order in which they were made. `kt/r2` holds the runs of release 2.0.0 and the learning-curve
runs. The scripts `src/r32_analyse.py`, `src/r33_analyse.py` and `src/r34_analyse.py` are the analysis scripts of releases
3.2.0, 3.3.0 and 3.4.0 (r3x = release 3.x); they read the run sets of `runs_r5` to `runs_r7` and write to `results_r6/`.

# Release 3.8.0: random-vector controls with frozen maps, graph against the controls without a graph

## Runs (`src/r11_controls.py`, `runs_r11/`)

Same 32 units as release 3.7.0 (10% of the training learners, update budget, training seed 0, CPU with one thread, graph read
in the embedding refinement only), on the corpora rebuilt as described under release 3.7.0:

| Condition | Runs | |
|---|---|---|
| `rvecF_emb` | 32 | `rvec_emb` with W_in, W_out and their biases frozen at their initial values (`requires_grad=False`). The model is built with the same generator calls as `rvec_emb`, so the component tanh(W_in q_in,k + b_in) + tanh(W_out q_out,k + b_out) equals the one `rvec_emb` starts from, but stays fixed. |
| `rvec1F_emb` | 32 | the same for `rvec1_emb` |
| `support_emb` on EdNet (`runs_r11/base/`, with `src/r9_controls.py`) | 2 | so that the support graph is compared with the controls without a graph on the rebuilt EdNet data |
| `empty` on Statics 2011 and Junyi, subsample 0 (`runs_r11/repro/`) | 2 | reruns; both reproduce the test AUC of `runs_r9` exactly |

Job list: `jobs_r11.txt` (run with `NT=1`, two jobs at a time).

## Analysis (`src/r11_analyse.py`, `results_r11/r11_results.json`)

1. `support_emb` against `rvec_emb` and `rvec1_emb`, first attempts and all predictions (Table 6, third block). On EdNet every
   condition comes from the rebuilt data (`runs_r10/repro`, `runs_r10/base`, `runs_r11/base`); on the other corpora from
   `runs_r9` and `runs_r7`, which the reruns reproduce exactly.
2. Frozen maps: `rvecF_emb`, `rvec1F_emb` against `empty`, `uniform_emb` and their trainable counterparts.
3. First attempts at KCs with no training interaction in the subsample (n_k = 0) against the others, for `rvec_emb`,
   `rvecF_emb`, `erR_emb` and `support_emb` against `empty`, and `rvec_emb - rvecF_emb`.
4. Share of KCs without an in-neighbour, without an out-neighbour and without either in the Erdos-Renyi graph (zero rows of
   `rvec_emb`), and share of first attempts at KCs without training interactions.
5. Neighbour split of `r10_analyse.py` per unit: units that enter the analysis within terciles of position, the units that
   drop out (fewer than 30 first attempts with a practised neighbour in every tercile) and every summary with Junyi left out.

Summaries as in `r10_analyse.py`. The suffixes r5 to r11 of the run and result directories number the run sets in the order
in which they were made; every release keeps the directories of the earlier ones unchanged.

# Release 3.7.0: controls without a graph, neighbour split for the frozen table, run inventory

## Controls without a graph (`src/r10_controls.py`, `runs_r10/`)

Does the gain of sparse mixing need a graph? Three controls on the 32 units of release 3.6.0 (10% of the training learners,
update budget, training seed 0, CPU with one thread, graph read in the embedding refinement only), 96 runs. The KC embedding is
LN(E_k + tanh(W_in q_in,k) + tanh(W_out q_out,k)) with the learned table E kept:

- `rvec_emb`: q_in, q_out fixed random matrices drawn without a graph (seed 5000 + subsample), never trained; row k has the
  variance of row k of A_in R in `erR_emb` (1 / in-degree, resp. 1 / out-degree, of KC k in the Erdos-Renyi graph; 0 without
  neighbours), rows drawn independently.
- `rvec1_emb`: the same with unit variance for every KC (seed 6000 + subsample).
- `erE2_emb`: Erdos-Renyi mixing (seed 2000 + s) of a second table initialised as R (seed 4000 + s) and trained.

Data. These runs use the ten corpora rebuilt with `src/prep.py` and `src/prep_junyi_lowmem.py` from public copies of the raw
files on Hugging Face: `Lucy9999/assist2009` (`skill_builder_data.csv`, used as `skill_builder_data_corrected.csv`),
`Lucy9999/assist2012`, `Lucy9999/assist2015`, `Lucy9999/assist2017`, `Lucy9999/junyi2015`, `Lucy9999/AL2005`,
`Lucy9999/BD2006`, `Lucy9999/NIPS34` (Eedi tasks 3-4), `Lucy9999/statics2011`, `Lucy9999/EdNet-KT1` and
`Unggi/ednet5000_raw_data` (`ednet_content/questions.csv`). Each rebuilt corpus matches Table 1 (learners, interactions after
the cap, correct rate). Corpora with more than 6,000 eligible learners (ASSISTments 2012 and 2015, EdNet) are drawn by
`prep.py` with a fresh generator (each run separately); Junyi with `prep_junyi_lowmem.py`.

Reproduction. The empty-graph control was rerun on subsample 0 of every corpus (`runs_r10/repro/`): the test AUC of
`runs_r9` is reproduced to the last digit on nine corpora. On EdNet the rebuilt copy of EdNet-KT1 differs in under 0.5% of the
test interactions (largest difference in test AUC 6.5e-6), so on EdNet `empty`, `uniform_emb`, `er_emb` and `erR_emb` were
rerun on the rebuilt data with `src/r9_controls.py` (`runs_r10/base/`) and the EdNet comparisons are made within those data.

| Step | Script | Output |
|---|---|---|
| One run | `src/r10_controls.py --data <c> --sub <s> --cond {rvec_emb,rvec1_emb,erE2_emb,empty}` | `runs_r10/<tag>.json`, `_pred.npz` |
| Job lists | `jobs_r10.txt`, `jobs_r10_junyi.txt`, `jobs_r10_ednet_base.txt` (the last with `src/r9_controls.py`) | |

## Analyses (`src/r10_analyse.py`, `results_r10/`)

`src/r10_analyse.py` reads run and per-prediction files only and writes `results_r10/r10_results.json`:

1. First attempts split by whether an in- or out-neighbour of the target KC (Erdos-Renyi graph `er`, support graph `sup`)
   occurs earlier in the learner's sequence, for `support_emb`, `er_emb` and `erR_emb` against `empty`, and for the contrast
   `er_emb - erR_emb` (learned against frozen neighbour table over the same graph), on each group and seen - unseen within
   unit (a group enters a unit only with more than 20 first attempts and both outcome classes, as in `r9_analyse.py`).
   The `er_emb` and `support_emb` rows reproduce section 4 of `r9_analyse.py`.
2. AUC of the empty-graph control, base rate and median position of each group.
3. The seen - unseen difference within terciles of the position of first attempts (strata with at least 30 first attempts
   in each group, weighted by stratum size).
4. Spearman correlation of the first-attempt gain of `erR_emb` over `empty` with the update of the control's selected
   checkpoint (`best_step`), over units and within corpus.
5. Inventory of the run files of `runs_r8/`, `runs_r9/` and `runs_r10/` by release, model, training seed and device
   (Supplementary Table S6.10).
6. The controls without a graph against `empty`, `uniform_emb` (`runs_r7`), `er_emb` and `erR_emb` on the same units, and
   the reproduction check (Table 6, third block; Supplementary Table S6.11).

Summaries as in `r9_analyse.py`: mean over corpora of subsample means, corpora with a positive value, unadjusted Wilcoxon p
over corpora, 95% mixed-model interval (random intercept per corpus) and corpus-then-subsample bootstrap interval.

| Step | Script | Output |
|---|---|---|
| Analysis | `src/r10_analyse.py` (`R9_RUNS`, `R8_RUNS` default to `runs_r9`, `runs_r8`) | `results_r10/r10_results.json` |
| Fig. 4 with the rungs ER(R) - U and RV - U | `src/r10_figures.py` (reads `results_r9/r9_results.json`, `results_r8/r8_results.json`) | `results_r10/fig4_ladder.png` |

In the manuscript that accompanies this release the ladder tables are Tables 6 (probe; third block: controls without a graph)
and 7 (beyond the probe), the
robustness table is Table 8, the telescoping identity is Eq. (1) and the graph, the refinement and the attention logit are
Eqs. (2) to (4); the epoch-budget graph controls are Supplementary Table S5.2. Earlier sections of this file keep the
numbering of the manuscript at their release.

# Release 3.6.0: complete null-graph ladder, frozen random table, neighbour split, seed replicates

New runs for Sections 5.4, 6.4 to 6.6 and Supplementary Section S6 of the Neural Networks manuscript. All runs on a
CPU with one thread (`NT=1`), at 10% of the training learners under the update budget (at most 2000 updates, evaluation every
25, patience 8), so that they pair with the archived CPU runs of `runs_r6` and `runs_r7`; every rerun of an archived condition
reproduces its test AUC exactly (128 runs compared). 260 run files in `runs_r9/`, each with a
per-prediction file `<tag>_pred.npz` (p, y, new = first attempt, kc = target KC, nb_sup / nb_er = an in- or out-neighbour of
the target KC in the support / Erdos-Renyi graph occurs earlier in the learner's sequence, pos = position).

| Condition | Runs |
|---|---|
| `dp_emb` | 32 |
| `empty` | 32 |
| `empty` (seed replicate 1) | 8 |
| `empty` (seed replicate 2) | 8 |
| `erR_emb` | 32 |
| `er_emb` | 32 |
| `gkt_empty` | 4 |
| `gkt_er` | 4 |
| `gkt_rewired` | 4 |
| `gkt_rewired` (seed replicate 1) | 4 |
| `gkt_rewired` (seed replicate 2) | 4 |
| `gkt_support` | 4 |
| `gkt_support` (seed replicate 1) | 4 |
| `gkt_support` (seed replicate 2) | 4 |
| `gkt_uniform` | 4 |
| `support` | 32 |
| `support` (seed replicate 1) | 8 |
| `support` (seed replicate 2) | 8 |
| `support_emb` | 32 |

- `dp_emb`: degree-preserving rewiring read in the embedding refinement only; completes the ladder empty -> uniform -> ER -> DP
  -> support on 32 units of 10 corpora (`uniform_emb` from `runs_r7`).
- `erR_emb`: frozen-random-table control. The refinement mixes, over the Erdos-Renyi graph, a table R drawn once from N(0, 1)
  (seed 4000 + subsample) and never trained, instead of the learned table E; E, W_in, W_out are trained.
- `--rep j`: training seed sub + 100 j, same subsample and graphs (seed replicates on subsamples 0-1 of the four small corpora for the probe, of Statics 2011 and ASSISTments 2017 for GKT).
- `gkt_uniform`: GKT with the complete graph (Statics 2011, ASSISTments 2017, subsamples 0-1).

| Step | Script | Output |
|---|---|---|
| One run | `src/r9_controls.py --data <c> --sub <s> --cond <cond> [--rep j]` | `runs_r9/<tag>.json`, `_pred.npz` |
| Job list | `jobs_r9.txt` | |
| Analysis | `src/r9_analyse.py` | `results_r9/r9_results.json` |
| Figures 3 and 4 | `src/r9_figures.py` | `results_r9/fig3_learning_curve.png`, `fig4_ladder.png` |

Data: the ten corpora are rebuilt with `src/prep.py` (Junyi with `src/prep_junyi_lowmem.py`); the Junyi archive of the
mirror is RAR with a problem log over 2 GB, which this release extracted with the `unrar-cffi` Python package by streaming the
file to disk.

# Release 3.5.0: the null-graph ladder beyond the probe

New runs for Section 6.6 of the manuscript: update budget (at most 2000 updates, evaluation every 25,
patience 8), 10% of the training learners, six corpora (Statics 2011, Algebra 2005, Bridge to Algebra
and ASSISTments 2017 with subsamples 0-4; ASSISTments 2009 and 2015 with subsamples 0-1). 280 runs:

| Family | Conditions | Units |
|---|---|---|
| Probe (FKG-KT, graph in the embedding refinement only) | `empty`, `uniform_emb`, `er_emb`, `support_emb` | 24 |
| Parameter-sharing control | `hash`: each KC embedding is the mean of k rows of a shared table (k = clip(round(2E/K), 2, 8), rows drawn with seed 3000+s), no graph | 24 |
| SAKT-E (SAKT with the refined KC table) | `sakte_empty`, `sakte_uniform`, `sakte_er`, `sakte_support` | 24 |
| GKT (graph routes the state) | `gkt_empty`, `gkt_er`, `gkt_rewired`, `gkt_support` | 16 (subsamples 0-2 / 0-1) |

Graphs: support of the order-preserving graph of the subsample; Erdős–Rényi with as many edges (seed 2000+s);
degree-preserving rewiring of the support graph (seed 1000+s). GKT batch size 32/16/8 by number of KCs.

| Step | Script | Output |
|---|---|---|
| One run | `src/r8_controls.py --data <c> --frac 0.1 --sub <s> --cond <cond>` | `runs_r8/<tag>.json` |
| Job list | `jobs_r8.txt` | |
| All runs on Google Colab (resumable, writes to Drive) | `FKG_KT_r8_runs.ipynb` | |
| Analysis | `R8_RUNS=<dir> src/r8_analyse.py` | `results_r8/r8_results.json` |

The runs were made on a Colab T4 GPU, except the GKT runs on ASSISTments 2009 subsample 1 and on
ASSISTments 2015 (CPU); all conditions of one unit ran on the same device (field `device` of each run
file). Against the archived CPU runs of the same probe conditions (runs_r6, runs_r7) the GPU runs differ
by 0.0014 AUC on first attempts on average (at most 0.020; 96 runs), so the analysis pairs runs within
runs_r8 only. Per-prediction files (`_pred.npz`) were not archived for this release.
