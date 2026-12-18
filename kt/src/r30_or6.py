"""Release 16.0.0: Section S30 of Online Resource 6 (replaces the release 15.0.0 file), written from the result files.
Output: results_r30/online_resource_6_s30.md"""
import os, json, glob
import r29_or6 as O
from r28_or6 import table, iv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r30'
jl = lambda p: json.load(open(p))


def s0():
    return ('# S30.0 Index of the claims supported by Section S30\n\n| Claim (article) | Table | Script | Result file |\n|---|---|---|---|\n'
            '| Anchored seed regimes; probe seeds under the neural judge (Section 6.4, Fig. 5a) | S30.1 | `r29_decision.py`, `r30_extra.py` | `results_r29/decision_junyi_r29.json`, `results_r30/extra.json` |\n'
            '| Decision ladder under four judges, learner-independent policies (Table 6) | S30.2 | `r29_decision.py` | `results_r29/decision_junyi_r29.json` |\n'
            '| Calibrated learning-level control: statistics (Section 4.4) | S30.3 | `r29_bktcal.py` | `results_r29/bktcal.json` |\n'
            '| Learning-level control: edge terms; orientation of the DBE-KT22 relations; correlations along edges (Table 5, Section 6.2) | S30.4 | `r29_analyse.py`, `r30_analyse.py` | `results_r29/controls_r29.json`, `results_r30/orientation.json` |\n'
            '| Neural judge and held-out quality of every Junyi judge (Section 6.4) | S30.5 | `r29_judge_train.py`, `r30_judgefit.py` | `runs_r29/judge/`, `results_r30/judge_fit.json` |\n'
            '| Positive control of the decision ladder in sim-DBE-mix (Section 6.5, Table 8) | S30.6 | `r30_controls.py`, `r30_judge_train.py`, `r30_simdec.py` | `results_r30/simdec.json` |\n'
            '| Share of P_J explained by KC; DBE-KT22 learner-independent gain policies (Section 6.4) | S30.7 | `r30_extra.py` | `results_r30/extra.json` |\n\n')


def s1():
    s = O.s1().replace('# S30.1 Seed regimes of the anchored decision models', '# S30.1 Seed regimes of the anchored and probe decision models')
    E = jl(f'{OUT}/extra.json'); rows = []
    for k, v in E['probe_seeds_junyi'].items():
        c, r = k.split('|'); rows.append([c, r, f"{v['neural']['gain_shortfall']:.3f}", f"{v['neural']['gain_agree_with_judge']:.3f}", f"{v['papfa_1']['gain_shortfall']:.3f}", f"{v['papfa_1']['gain_agree_with_judge']:.3f}", f"{v['neural']['target_regret']:.3f}", f"{v['papfa_1']['target_regret']:.3f}"])
    s += ('Fisher\'s exact test, below-median seeds at α = 1, map (2 of 10) against rewired map (8 of 10): p = 0.023 (two-sided); χ² over the three ten-seed inputs: p = 0.024; under the neural judge (3, 5, 7 of 10): p = 0.20. Post hoc, uncorrected.\n\n'
          f"Probe decision models under the neural judge (`r30_extra.py`): Spearman correlation over the 15 models between agreement with the judge's own gain choice and gain-rule shortfall {E['probe_seeds_junyi_spearman_agree_shortfall_neural']:+.2f}.\n\n")
    return s + table(['Input', 'Seed', 'Shortfall, neural', 'Agreement, neural', 'Shortfall, α = 1', 'Agreement, α = 1', 'Regret, neural', 'Regret, α = 1'], rows, '**Table S30.1b** Probe decision models: shortfall and agreement with the judge\'s own choice')


def s4():
    s = O.s4(); R = jl(f'{OUT}/orientation.json')
    s += '\n**Orientation of the DBE-KT22 relations in the calibrated free form** (`r30_analyse.py`; 50%, five subsamples)\n\n'
    rows = [['first encounter (Table S30.4a)', iv(R['edge_first_encounter']['pooled']), iv(R['edge_first_encounter']['within_kc'])],
            ['reversed', iv(R['edge_rev']['pooled']), iv(R['edge_rev']['within_kc'])], ['random', iv(R['edge_rnd']['pooled']), iv(R['edge_rnd']['within_kc'])]]
    rows += [[k, iv(v['pooled']), iv(v['within_kc'])] for k, v in R['paired'].items()]
    s += table(['Orientation', 'Edge term, pooled', 'Edge term, within KC'], rows, '**Table S30.4c** Edge term by orientation and paired changes')
    rows = []
    for f in ('free', 'learnonly', 'gated'):
        for k, v in R[f'correlations_{f}'].items(): rows.append([f, k, f"{v['graph']:.3f}", f"{v['rewired']:.3f}"])
    return s + table(['Form', 'Quantity', 'Along edges', 'Along rewired edges (mean of 5)'], rows, '**Table S30.4d** Correlation across linked KCs (first-attempt proportion correct; world parameters g, s, l, pi) and mean first-encounter rank gap')


def s5():
    s = O.s5(); J = jl(f'{OUT}/judge_fit.json')
    rows = [[k, f"{v['auc_first']:.4f}", f"{v['ll_first']:.4f}", f"{v['auc_all']:.4f}", f"{v['ll_all']:.4f}", v['n_first']] for k, v in J.items() if k != 'note']
    return s + J['note'] + ' PA-PFA counts first attempts from its own features (every first answer of a learner on a KC); the probe\'s prediction file excludes the first step of each sequence, hence the different numbers.\n\n' + table(['Judge', 'AUC, first', 'Log-lik., first', 'AUC, all', 'Log-lik., all', 'First attempts'], rows, '**Table S30.5** Held-out quality of the Junyi judges (test learners)')


def s6():
    D = jl(f'{OUT}/simdec.json'); s = ('# S30.6 Positive control of the decision ladder in sim-DBE-mix\n\n`r30_simdec.py`. Decision models at 25% (subsample 0) of the sim-DBE-mix training learners; 2,000 decision points of 400 test learners; '
                                       'hidden states replayed with the generating random numbers (checked against the logs). First-attempt AUC of the decision models: ' + ', '.join(f'{k} {v:.4f}' for k, v in D['auc_first'].items()) + '.\n\n')
    s += 'Share of the judge\'s value explained by KC: ' + ', '.join(f'{k} {v:.3f}' for k, v in D['kc_identity_share'].items()) + '.\n\n'
    s += 'Rank agreement with the truth over policy configurations: ' + ', '.join(f"{k} ρ = {v['spearman']:+.3f} (n = {v['n']})" for k, v in D['rank_agreement_with_truth'].items()) + '.\n\n'
    for jn, R in D['judges'].items():
        for rule in ('gain', 'target'):
            a = R[rule]['anchors']; s += f"## {jn}, {rule} rule\n\nAnchors: " + ', '.join(f'{k} {v:.4f}' for k, v in a.items()) + '.\n\n'
            for fam, F in R[rule]['families'].items():
                s += f"*{fam}:* control loss {F['control_loss']:.4f}; seed SD {F['seed_sd']:.4f} [{F['seed_sd_ci'][0]:.4f}, {F['seed_sd_ci'][1]:.4f}], {F['seed_df']} df.\n\n"
                rows = [[k, iv(e), f"{100 * e['relative']:+.0f}%", f"{e['in_seed_sd']:+.1f} [{e['sd_lo']:+.1f}, {e['sd_hi']:+.1f}]".replace('-', '−')] for k, e in F['effects'].items()]
                s += table(['Comparison', 'Effect', 'Relative', 'Seed SDs'], rows, f'**Table S30.6-{jn}-{rule}-{fam}**')
    return s


def s7():
    E = jl(f'{OUT}/extra.json'); s = '# S30.7 Further descriptive statistics\n\n`r30_extra.py`.\n\nShare of the variance of P_J over learner–candidate pairs explained by KC on Junyi: ' + ', '.join(f'{k} {v:.3f}' for k, v in E['P_share_explained_by_KC_junyi'].items()) + '.\n\n'
    d = E['dbe_gain_anchors']; rows = [[k] + [f"{v[x]:.4f}" for x in ('random', 'easiest', 'largest_gamma', 'probe_control')] for k, v in d.items() if k != 'points']
    return s + table(['Judge', 'Random', 'Easiest KC', 'Largest γ_k', 'Probe control'], rows, f"**Table S30.7** DBE-KT22, gain-rule shortfall of learner-independent policies under PA-PFA ({d['points']} decision points)")


def s8():
    n29 = len(glob.glob(f'{REPO}/runs_r29/*/*.json')); n30 = len(glob.glob(f'{REPO}/runs_r30/*/*.json'))
    return f'# S30.8 Runs of releases 15.0.0 and 16.0.0\n\n{n29} training runs in `runs_r29/` (release 15.0.0) and {n30} in `runs_r30/` (release 16.0.0: one neural judge, 9 probe and 15 anchored decision models in sim-DBE-mix; 20 runs of the calibrated free form with reversed and random orientation).\n\n'


if __name__ == '__main__':
    open(f'{OUT}/online_resource_6_s30.md', 'w').write(s0() + s1() + O.s2() + O.s3() + s4() + s5() + s6() + s7() + s8()); print('ok')
