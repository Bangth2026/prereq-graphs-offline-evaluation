[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24492979.svg)](https://doi.org/10.5281/zenodo.24492979)

# Null-graph controls for concept graphs in knowledge tracing

Code, run files and analysis scripts for

> Hai Bang Truong. *Prerequisite graphs in adaptive practice: what model-based offline evaluation can and cannot show about next-step decisions.* Manuscript submitted to Computers & Education. Release 39.0.0 is the version cited by the manuscript; see `kt/README.md`.

The study fixes a KC-level probe tracer, changes only the graph it receives and measures the graph against an empty-graph
control that keeps every other parameter, a ladder of null graphs (uniform mixing, Erdős–Rényi, degree-preserving and
unit-preserving rewiring), fixed random codes per KC and capacity controls, on ten public corpora, with a replication on two
held-out corpora under an analysis plan written by the author before the runs (`kt/prereg/`). Release 20.0.0 adds `kt/src/r34_*.py` and `kt/results_r34/`: causal effects of meeting one KC before another in ASSISTments problem sets presented in random order (2009-10 non-skill-builder and 2012-13 releases, not redistributed), the edge term of a transition-built graph in causal units, and a split-half test of the logistic judges (Section 6.5, Table SC.11); it also adds the DBE-KT22 decision ladder on a second subsample and the GKT of pyKT over three seeds. Release 5.0.0 adds the runs and analyses of the UMUAI revision:
a graph built from all training learners given to a tracer trained on 10% of them (transfer of structure), the null-graph
ladder inside PDKT (graph in the training loss), three training seeds per subsample, a 500-interaction cap on two larger
corpora, XES3G5M without multi-KC questions, simple first-attempt references (KC rate, PFA-style model) with pooled,
per-learner and within-KC AUC, graph quality by training size, and next-KC decisions under a Rasch and a learning
simulator, with a stabilized target rule (tolerance band and curriculum tie-break).

## Layout

Everything is under `kt/` so that the paths cited in the manuscript and its Supplementary Material (`kt/src/...`,
`kt/runs_r*/...`, `kt/results_r*/...`) hold as written.

| Path | Content |
|---|---|
| `kt/src/` | data preparation (`prep.py`, `prep_junyi_lowmem.py`, `prep_r14.py`), models (`models.py`), the probe and its controls (`r5_controls.py` to `r16_controls.py`), analyses (`r*_analyse.py`, `r15_regret.py`, `r16_decision.py`, `r17_between_corpora.py`), figures |
| `kt/runs*/`, `kt/r2/` | one JSON file per training run (and prediction files where kept) |
| `kt/results*/` | analysis outputs behind every table and figure |
| `kt/src/r19_*.py`, `kt/runs_r19/`, `kt/results_r19/` | release 5.0.0 (UMUAI revision): runs, analyses and their outputs |
| `kt/src/r20_*.py`, `kt/src/prep_r20.py`, `kt/runs_r20/`, `kt/runs_r20_sim/`, `kt/results_r20/` | release 6.0.0 (second UMUAI version): NCA-KT, item level, DBE-KT22, simulated worlds and closed loop |
| `kt/src/r21_*.py`, `kt/runs_r21_sim/`, `kt/runs_r21/`, `kt/results_r21/`, `kt/graphs_r21/` | release 7.0.0 (third UMUAI version): positive control in the simulated worlds, gated decisions, XES3G5M KC routes, power, seed ensembles, KC-rate rule |
| `kt/src/r22_*.py`, `kt/runs_r22_sim/`, `kt/runs_r22/`, `kt/results_r22/` | release 8.0.0 (fifth UMUAI version): third simulated world, MIRT simulator, chance-corrected agreement and restricted candidate sets, closed loop with 24 tracers per world, partial Q-matrix perturbation, t-based power |
| `kt/src/r23_*.py`, `kt/runs_r23_sim/`, `kt/runs_r23/`, `kt/results_r23/` | release 9.0.0 (sixth UMUAI version): gain rule, out-of-order shares in real corpora, sim-DBE-mix with five subsamples and its own learners in the closed loop, Junyi map over five subsamples, seed variance |
| `kt/src/r24_*.py`, `kt/runs_r24/`, `kt/runs_r24_sim/`, `kt/results_r24/` | release 10.0.0 (seventh UMUAI version): intervals and equivalence tests for the ladder terms, two further simulated worlds, the balanced sim-DBE-mix ladder, Junyi log-built edges, the gain rule on the real corpora, early stopping on first attempts, the attention bias at a higher learning rate, XES3G5M under both rules for multi-KC questions |
| `kt/src/r25_*.py`, `kt/runs_r25/`, `kt/runs_r25_sim/`, `kt/results_r25/` | release 11.0.0 (eighth UMUAI version): two further simulated worlds (random graph with matched curriculum distances; graded PFA-style learner), the Junyi map and log-built graph over 20 subsamples, the core ladder in simpleKT-E, a second learner split, overlap with curriculum order, the causal PFA simulator for next-KC decisions, the oracle gate in the closed loop |
| `kt/src/r26_*.py`, `kt/runs_r26/`, `kt/runs_r26_sim/`, `kt/results_r26/` | release 12.0.0 (decision-calibrated audit): PA-PFA, the corpus-matched positive control on Junyi, cross-fitted Junyi splits, decisions judged by PA-PFA (input against gate), the closed loop in the graded world, graph properties, absolute AUC, small corpora, near-tie agreement |
| `kt/src/r27_*.py`, `kt/runs_r27/`, `kt/results_r27/` | release 13.0.0 (audit in decision units): decision ladder on Junyi with three seeds per input, three judges and null gates; calibrated corpus-matched controls on Junyi and DBE-KT22; the anchored tracer; within-KC fold-mean intervals |
| `kt/src/r28_*.py`, `kt/runs_r28/`, `kt/results_r28/` | release 14.0.0: anchored and DBE-KT22 decision ladders, roots and difficulty-matched gates, learning-mediated control, alpha_match |
| `kt/src/r31_*.py`, `kt/runs_r31/`, `kt/results_r31/` | release 17.0.0: positive control in the graded world sim_pfa_mix, orientation of G* in sim_dbe_mix, regularised anchored residual, Junyi calibrated control with ten subsamples, consolidated Online Resource 6 |
| `kt/src/r32_*.py`, `kt/runs_r32/`, `kt/results_r32/` | release 18.0.0: GKT as a decision model on DBE-KT22 and in sim_pfa_mix, a neural judge for DBE-KT22, Section S32 of Online Resource 6 |
| `kt/src/r33_*.py`, `kt/runs_r33/`, `kt/results_r33/` | release 19.0.0: sensitivity of the decision ladder, refitted and graph-fed judges, replay judge, undirected DBE-KT22 relations, second Junyi subsample, simulated twin without the learning-level effect, re-analyses; Section S33 of Online Resource 6 |
| `kt/src/r30_*.py`, `kt/runs_r30/`, `kt/results_r30/` | release 16.0.0: positive control of the decision ladder in sim-DBE-mix (truth from replayed hidden states), orientation of the DBE-KT22 relations, judge quality, probe seed regimes under the neural judge |
| `kt/src/r29_*.py`, `kt/runs_r29/`, `kt/results_r29/` | release 15.0.0: decision ladder under four judges (neural judge on disjoint learners), anchored tracer with ten seeds and seed regimes, learner-independent policies, calibrated learning-level control |
| `kt/prereg/` | the analysis plan of the replication and its SHA-256 checksum |
| `kt/README.md` | every release, script and run set, in the order in which they were made |
| `tests/test_kt_graphs.py` | unit tests of the graph constructions and null graphs |

The probe is called FKG-KT in file names, after its first release; Supplementary Table S7.0 maps condition names to the
symbols of the manuscript.

## Running

```bash
pip install -r requirements.txt torch==2.15.0 --extra-index-url https://download.pytorch.org/whl/cpu
export KT_ROOT=$PWD/kt KT_RAW=/path/to/raw NT=1
python kt/src/prep.py statics      # one corpus per call; sources in kt/README.md (release 3.7.0)
python kt/src/r16_controls.py --data statics11 --sub 0 --cond empty   # reproduces runs_r6/statics11__f10__s0__empty__steps.json
PYTHONPATH=. pytest tests/test_kt_graphs.py
```

The scripts expect the checkout at `/home/claude/kt` (as when the runs were made) or `KT_ROOT` set; data files are not
redistributed.

## Release 2.0.0 scripts

A few scripts of the first release (`kt/src/graphs.py` beyond `load`, `kt/src/nulltests.py`, `kt/r2/src/`, `kt/r2/pyktp/`)
built weighted graphs and community partitions with a separate graph package that is not part of this repository and is not
used by any current analysis; their imports are optional, and their run files are kept. Every number of the current
manuscript is produced by scripts that run without it.

## Provenance

Releases 2.0.0 to 3.14.0 of this code were developed in the directory `kt/` of the author's repository
`fuzzy-kg-modularity` and archived on Zenodo with it. Version 4.0.0 moves the code of this study to its own repository and
Zenodo record, as a copy of `kt/` without the commit history of the earlier repository; the content of `kt/` is unchanged except for the optional imports above, and the release-2.0.0-era file
`kt/theory/`, which belongs to another study, is not included.

## Archive

Zenodo: https://doi.org/10.5281/zenodo.24492979 (all versions); version 4.0.0: https://doi.org/10.5281/zenodo.24492980. Version 4.1.0 adds `kt/src/r18_*.py` and
`kt/results_r18/` (no new runs). Version 5.0.0 adds `kt/src/r19_*.py`, `kt/src/prep_r19.py`, `kt/runs_r19/` and `kt/results_r19/`
(new runs; see `kt/README.md`, release 5.0.0). Version 6.0.0 adds `kt/src/r20_*.py`, `kt/src/prep_r20.py`, `kt/runs_r20/`, `kt/runs_r20_sim/` and `kt/results_r20/` (new runs; see `kt/README.md`, release 6.0.0). Version 7.0.0 adds `kt/src/r21_*.py`, `kt/runs_r21_sim/`, `kt/runs_r21/`, `kt/results_r21/` and `kt/graphs_r21/` (new runs; see `kt/README.md`, release 7.0.0). Version 8.0.0 adds `kt/src/r22_*.py`, `kt/runs_r22_sim/`, `kt/runs_r22/` and `kt/results_r22/` (new runs; see `kt/README.md`, release 8.0.0). Version 9.0.0 adds `kt/src/r23_*.py`, `kt/runs_r23_sim/`, `kt/runs_r23/` and `kt/results_r23/` (new runs; see `kt/README.md`, release 9.0.0). Version 10.0.0 adds `kt/src/r24_*.py`, `kt/runs_r24/`, `kt/runs_r24_sim/` and `kt/results_r24/` (new runs; see `kt/README.md`, release 10.0.0). Version 11.0.0 adds `kt/src/r25_*.py`, `kt/runs_r25/`, `kt/runs_r25_sim/` and `kt/results_r25/` (new runs; see `kt/README.md`, release 11.0.0). Version 12.0.0 adds `kt/src/r26_*.py`, `kt/runs_r26/`, `kt/runs_r26_sim/` and `kt/results_r26/` (new runs; see `kt/README.md`, release 12.0.0). Version 13.0.0 adds `kt/src/r27_*.py`, `kt/runs_r27/` and `kt/results_r27/` (new runs; see `kt/README.md`, release 13.0.0). Version 14.0.0 adds `kt/src/r28_*.py`, `kt/runs_r28/` and `kt/results_r28/` (new runs; see `kt/README.md`, release 14.0.0). Version 15.0.0 adds `kt/src/r29_*.py`, `kt/runs_r29/` and `kt/results_r29/` (new runs; see `kt/README.md`, release 15.0.0). Version 16.0.0 adds `kt/src/r30_*.py`, `kt/runs_r30/` and `kt/results_r30/` (new runs; see `kt/README.md`, release 16.0.0). Version 17.0.0 adds `kt/src/r31_*.py`, `kt/runs_r31/` and `kt/results_r31/` (new runs; see `kt/README.md`, release 17.0.0). Version 18.0.0 adds `kt/src/r32_*.py`, `kt/runs_r32/` and `kt/results_r32/` (new runs; see `kt/README.md`, release 18.0.0). Version 19.0.0 adds `kt/src/r33_*.py`, `kt/runs_r33/` and `kt/results_r33/` (new runs; see `kt/README.md`, release 19.0.0).

## Raw data used to rebuild the corpora (releases 5.0.0 to 19.0.0)

Public copies on Hugging Face: `Lucy9999/assist2009` (`skill_builder_data.csv`, used as `skill_builder_data_corrected.csv`),
`Lucy9999/assist2012` (zip of the 2012-2013 file), `Lucy9999/assist2015`, `Lucy9999/assist2017`
(`Released Full Dataset/anonymized_full_release_competition_dataset.csv`), `Lucy9999/junyi2015`, `Lucy9999/AL2005`,
`Lucy9999/BD2006`, `Lucy9999/NIPS34` (`data.zip`), `Lucy9999/statics2011`, `Lucy9999/EdNet-KT1`, `Unggi/ednet5000_raw_data`
(`ednet_content/questions.csv`), `Atomi/XES3G5M_interaction_sequences` and, from release 6.0.0, `Unggi/dbe-kt22_raw_data` (DBE-KT22). Release 7.0.0 uses the KC routes of the original XES3G5M release (`metadata/questions.json`, `kc_routes_map.json`; github.com/ai4ed/XES3G5M). Every rebuilt corpus matches Table 1 of the
manuscript, and the empty-graph control on subsample 0 reproduces its archived test AUC to the last digit (`kt/runs_r19/repro/`).

## Citation

See `CITATION.cff`. License: MIT (code); the corpora keep their own licenses.
