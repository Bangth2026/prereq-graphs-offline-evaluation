"""Release 15.0.0: Section S30 of Online Resource 6, written from the result files. Output: results_r29/online_resource_6_s30.md"""
import os, json, glob
from r28_or6 import table, f4, iv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r29'
jl = lambda p: json.load(open(p))
JN = {'papfa_0': 'PA-PFA α = 0', 'papfa_1': 'PA-PFA α = 1', 'papfa_6': 'PA-PFA α = 6', 'neural': 'neural judge'}


def s0():
    return ('# S30.0 Index of the claims supported by Section S30\n\n'
            '| Claim (article) | Table | Script | Result file |\n|---|---|---|---|\n'
            '| Anchored decision models split into seed regimes (Section 6.4, Fig. 5a) | S30.1 | `r29_decision.py` | `results_r29/decision_junyi_r29.json` (anchored_diagnostics) |\n'
            '| Decision ladder under four judges, learner-independent policies, share of V_J explained by KC (Table 6) | S30.2 | `r29_decision.py` | `results_r29/decision_junyi_r29.json` |\n'
            '| Calibrated learning-level control: statistics (Section 4.4, Table 5) | S30.3 | `r29_bktcal.py` | `results_r29/bktcal.json` |\n'
            '| Calibrated learning-level control: edge terms and paired changes (Table 5, Fig. 3) | S30.4 | `r29_analyse.py` | `results_r29/controls_r29.json` |\n'
            '| Neural judge trained on learners disjoint from the decision models (Section 4.5) | S30.5 | `r29_judge_train.py` | `runs_r29/judge/` |\n\n')


def s1():
    D = jl(f'{OUT}/decision_junyi_r29.json'); dg = D['anchored_diagnostics']; m = D['papfa_1']['gain']['families']['anchored']['means']; mn = D['neural']['gain']['families']['anchored']['means']
    rows = []
    for k, v in dg.items():
        c, r = k.split('|'); rows.append([c, r, f"{v['auc_first']:.4f}", f"{v['residual_ratio']:.3f}", f"{v['agree_with_reference']:.3f}", f"{m[f'{c}|none|{r}']:.4f}", f"{mn[f'{c}|none|{r}']:.4f}"])
    s = ('# S30.1 Seed regimes of the anchored decision models\n\n`r29_decision.py`. For each of the 36 anchored decision models on Junyi (25%, subsample 0): first-attempt AUC; mean absolute residual logit '
         'relative to the PFA reference\'s mean absolute logit at the candidates; share of the 1,190 decision points at which its gain-rule choice equals the reference\'s; gain-rule shortfall under PA-PFA (α = 1) and under the neural judge. '
         'Spearman correlation over the 36 models between agreement and shortfall at α = 1: −0.88; between residual ratio and shortfall: +0.54.\n\n')
    s += table(['Input', 'Seed', 'AUC, first', 'Residual ratio', 'Agreement with reference', 'Shortfall, α = 1', 'Shortfall, neural'], rows, '**Table S30.1** Anchored decision models')
    for jn in JN:
        F = D[jn]['gain']['families']['anchored']
        s += f"Regimes under {JN[jn]} (gain rule; threshold = median shortfall {F['regime_threshold']:.4f}): models below the threshold by input {F['regime_counts']}.\n\n"
    return s


def s2():
    D = jl(f'{OUT}/decision_junyi_r29.json'); s = '# S30.2 Decision ladder on Junyi under four judges: every effect, anchors and seed SDs\n\n`r29_decision.py`. 1,190 decision points of 400 test learners; all unattempted KCs as candidates. Effects: mean [95% interval], relative to the control, in seed SDs [95% interval with the seed SD drawn from its χ² distribution].\n\n'
    for jn, name in JN.items():
        R = D[jn]; s += f"## {name}\n\nShare of the variance of V_J over learner–candidate pairs explained by KC fixed effects: {R['V_share_explained_by_KC']:.3f}.\n\n"
        for rule in ('gain', 'target'):
            a = R[rule]['anchors']
            s += f"*{rule} rule, anchors:* random {a['random']:.4f}; KC-rate rule {a['kc_rate_rule']:.4f}; KC-rate rule within the roots gate {a['kc_rate_rule_in_roots_gate']:.4f}; easiest KC {a['easiest']:.4f}; largest γ {a['largest_gamma']:.4f}; PFA reference: " + ', '.join(f"{g} {v:.4f}" for g, v in a['reference'].items()) + '.\n\n'
            for fam, F in R[rule]['families'].items():
                s += f"*{fam}:* control loss {F['control_loss']:.4f}; seed SD {F['seed_sd']:.4f} [{F['seed_sd_ci'][0]:.4f}, {F['seed_sd_ci'][1]:.4f}], {F['seed_df']} df; slope of loss on first-attempt AUC across models {F['slope_models']:+.2f}, across input means {F['slope_inputs']:+.2f}.\n\n"
                rows = [[k, iv(e), f"{100 * e['relative']:+.0f}%", f"{e['in_seed_sd']:+.1f} [{e['sd_lo']:+.1f}, {e['sd_hi']:+.1f}]".replace('-', '−')] for k, e in F['effects'].items()]
                s += table(['Comparison', 'Effect', 'Relative', 'Seed SDs'], rows, f"**Table S30.2-{jn}-{rule}-{fam}**")
    return s


def s3():
    B = jl(f'{OUT}/bktcal.json'); rows = [[k] + [f"{v[m]:.3f}" for m in ('correct', 'correct_first', 'learner_sd', 'share_unmet', 'correct_unmet', 'correct_met', 'contrast')] + [f"{v['lam']:.2f}" if 'lam' in v else '---'] for k, v in B.items()]
    return ('# S30.3 Calibrated learning-level control on DBE-KT22\n\n`r29_bktcal.py`. The prerequisite-gated learner of sim-DBE drawn along the real KC sequences in three forms with common random numbers '
            '(free: no role for prerequisites; learnonly: learning slowed by unmastered prerequisites, initial mastery independent of the graph; gated: slowed learning and graph-consistent initial mastery); '
            'P(correct) = σ(logit p_BKT + b0 + c_first·first + θ_u), θ_u ~ N(0, λ²), calibrated to the overall and first-attempt proportions correct and the learner SD.\n\n' +
            table(['Corpus', 'Correct', 'Correct, first', 'Learner SD', 'Share out of order', 'Correct, unmet', 'Correct, met', 'Contrast', 'λ'], rows, '**Table S30.3** Statistics of the real and generated corpora'))


def s4():
    C = jl(f'{OUT}/controls_r29.json'); rows = []
    for form in ('free', 'learnonly', 'gated'):
        v = C[form]; rows.append([form, v['pooled'].get('n'), iv(v['pooled']), iv(v['within_kc']), iv(v['total']['pooled']), iv(v['dp_total']['pooled']), f"{v['control_auc_first']:.4f}" if v['control_auc_first'] else '---'])
    s = '# S30.4 Calibrated learning-level control: edge terms\n\n`r29_analyse.py`, `results_r29/controls_r29.json`. 50% of the training learners, five subsamples; t intervals over subsamples.\n\n'
    s += table(['Form', 'n', 'Edge term, pooled', 'Edge term, within KC', 'True graph − ∅', 'DP(true) − ∅', 'Control AUC, first'], rows, '**Table S30.4a** Edge terms and total gains')
    rows = [[k, v['n'], iv(v['pooled']), iv(v['within_kc'])] for k, v in C['paired'].items()]
    return s + table(['Paired comparison', 'n', 'Pooled', 'Within KC'], rows, '**Table S30.4b** Paired changes of the edge term')


def s5():
    j = jl(f'{REPO}/runs_r29/judge/junyi__f75__s0__empty__steps.json')
    return ('# S30.5 The neural judge\n\n`r29_judge_train.py`: the empty-graph probe trained on the Junyi training learners that are not in subsample 0 of the 25% design (the decision models\' training learners), '
            f"same budget and settings as every probe. Test AUC on first attempts {j['test_auc_first']:.4f}, on all predictions {j['test_auc']:.4f}. P_J: its predicted success; V_J(k): expected one-step increase of its predicted success on k after an attempt at k (exact rollout). Scores cached in `results_r29/judge_scores.npz`.\n\n")


def s6():
    runs = sorted(glob.glob(f'{REPO}/runs_r29/*/*.json'))
    return f'# S30.6 Runs of this version\n\n{len(runs)} training runs in `runs_r29/` (`jobs_r29.txt`, `jobs_r29_b.txt`): one neural judge, 21 anchored decision models (seeds 3 to 9 for ∅, the map and its rewiring), 45 runs of the calibrated learning-level control.\n\n'


if __name__ == '__main__':
    open(f'{OUT}/online_resource_6_s30.md', 'w').write(s0() + s1() + s2() + s3() + s4() + s5() + s6()); print('ok')
