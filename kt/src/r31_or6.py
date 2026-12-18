"""Release 17.0.0: Section S31 of Online Resource 6 (analyses added after the review of V6), from the result files.
Output: results_r31/online_resource_6_s31.md"""
import os, json, glob
from r28_or6 import table, iv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r31'
jl = lambda p: json.load(open(p))


def s1():
    R = jl(f'{OUT}/controls_r31.json'); rows = []
    for w, a in (('junyi_c2t_a0', '0'), ('junyi_c2t_a0p64', '0.64 (matched)'), ('junyi_c2t_a2p13', '2.13 (strong)')):
        rows.append([a, R[w]['edge']['pooled'].get('n'), iv(R[w]['edge']['pooled']), iv(R[w]['edge']['within_kc']), iv(R[w]['total']['pooled']), iv(R[w]['edge_first4']['pooled']), iv(R[w]['edge_new6']['pooled'])])
    s = ('# S31.1 Junyi calibrated answer-level control with ten subsamples per strength\n\n`r31_analyse.py`, `results_r31/controls_r31.json`. Threshold form, 10% of the training learners; subsamples 0-3 from release 13.0.0 '
         '(`runs_r27/cmpc2`), 4-9 added (`runs_r31/cmpc`). t intervals over subsamples.\n\n')
    s += table(['α', 'n', 'Edge term, pooled', 'Within KC', 'Map − ∅', 'Edge, subsamples 0-3', 'Edge, subsamples 4-9'], rows, '**Table S31.1a** Edge term of the map and total gain')
    rows = [[k, v['n'], iv(v['pooled']), iv(v['within_kc'])] for k, v in R['junyi_paired'].items()]
    return s + table(['Paired change', 'n', 'Pooled', 'Within KC'], rows, '**Table S31.1b** Paired changes of the edge term from α = 0')


def s2():
    R = jl(f'{OUT}/controls_r31.json'); rows = [[k, iv(v['pooled']), iv(v['within_kc'])] for k, v in R['sim_dbe_mix_orientation'].items()]
    rows += [[k, iv(v['pooled']), iv(v['within_kc'])] for k, v in R['sim_dbe_mix_orientation_paired'].items()]
    rp = R['reproduction']
    return ('# S31.2 Orientation of the true graph in sim-DBE-mix\n\n`r31_analyse.py`. The generator is unchanged; the tracer is given G* in its prerequisite direction (archived runs, `runs_r22_sim`, `runs_r23_sim`), '
            'reversed or randomly oriented (`runs_r31/orient`; seed 0), 10% of the training learners, five subsamples. '
            f"A rerun of one archived condition reproduced its first-attempt AUC exactly ({rp['archived']:.6f} and {rp['rerun']:.6f}).\n\n" +
            table(['Orientation', 'Edge term, pooled', 'Within KC'], rows, '**Table S31.2** Edge term of G* by orientation, and paired changes'))


def s3():
    R = jl(f'{OUT}/ancreg.json'); s = ('# S31.3 Regularised anchored residual\n\n`r31_controls.py`, `r31_ancreg.py`. The anchored tracer of Eq. (5) trained with the loss BCE + 0.1 × mean squared residual logit, '
                                       'ten seeds for the empty graph and the map (Junyi, 25%, subsample 0), beside the unregularised anchored models with the same seeds; 1,190 decision points.\n\n')
    for fam, F in R['families'].items():
        s += (f"*{fam}:* agreement with the reference's gain choice {F['agree_range'][0]:.3f} to {F['agree_range'][1]:.3f}; Spearman with shortfall (α = 1) {F['spearman_agree_shortfall_papfa1']:+.2f}; "
              f"shortfall at α = 1 {F['gain_shortfall_range_papfa1'][0]:.3f} to {F['gain_shortfall_range_papfa1'][1]:.3f}; first-attempt AUC {F['auc_range'][0]:.4f} to {F['auc_range'][1]:.4f}.\n\n")
        rows = [[k, f"{v['control']:.4f}", f"{v['map']:.4f}", f"{v['seed_sd']:.4f} [{v['seed_sd_ci'][0]:.4f}, {v['seed_sd_ci'][1]:.4f}]", f"{v['effect']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]", f"{100 * v['relative']:+.0f}%", f"{v['in_seed_sd']:+.1f} [{v['sd_lo']:+.1f}, {v['sd_hi']:+.1f}]"] for k, v in F.items() if isinstance(v, dict)]
        s += table(['Judge and rule', 'Control', 'Map', 'Seed SD', 'Map − ∅', 'Relative', 'Seed SDs'], rows, f'**Table S31.3-{fam}**')
    rows = [[k, f"{v['auc_first']:.4f}", f"{v['agree_with_reference']:.3f}", f"{v['residual_ratio']:.3f}", f"{v['papfa_1']['gain']:.4f}", f"{v['neural']['gain']:.4f}"] for k, v in R['per_seed'].items()]
    return s + table(['Model', 'AUC, first', 'Agreement with reference', 'Residual ratio', 'Shortfall, α = 1', 'Shortfall, neural'], rows, '**Table S31.3c** Every model')


def s4():
    D = jl(f'{OUT}/simdec_pfa.json'); s = (f"# S31.4 Positive control of the decision ladder in sim-PFA-mix\n\n`r31_simdec.py`. Graded learner (r25_sim.py); τ = {D['tau']:.4f}, the median true success probability of the candidates at the decision points; "
                                           f"{D['points']} decision points of {D['learners']} test learners; hidden states replayed with the generating random numbers (checked against the logs). First-attempt AUC: " + ', '.join(f'{k} {v:.4f}' for k, v in D['auc_first'].items()) + '.\n\n')
    s += 'Share of the judge\'s value explained by KC: ' + ', '.join(f'{k} {v:.3f}' for k, v in D['kc_identity_share'].items()) + '.\n\n'
    s += 'Rank agreement with the truth: ' + ', '.join(f"{k} ρ = {v['spearman']:+.3f}" for k, v in D['rank_agreement_with_truth'].items()) + '.\n\n'
    for jn, R in D['judges'].items():
        for rule in ('gain', 'target'):
            s += f"## {jn}, {rule} rule\n\nAnchors: " + ', '.join(f'{k} {v:.4f}' for k, v in R[rule]['anchors'].items()) + '.\n\n'
            for fam, F in R[rule]['families'].items():
                s += f"*{fam}:* control loss {F['control_loss']:.4f}; seed SD {F['seed_sd']:.4f} [{F['seed_sd_ci'][0]:.4f}, {F['seed_sd_ci'][1]:.4f}].\n\n"
                rows = [[k, iv(e), f"{100 * e['relative']:+.0f}%", f"{e['in_seed_sd']:+.1f} [{e['sd_lo']:+.1f}, {e['sd_hi']:+.1f}]"] for k, e in F['effects'].items()]
                s += table(['Comparison', 'Effect', 'Relative', 'Seed SDs'], rows, f'**Table S31.4-{jn}-{rule}-{fam}**')
    return s


def s5():
    E = jl(f'{OUT}/extra.json'); s = '# S31.5 Rank agreement on platform configurations, the PA-PFA prerequisite term, gate fallback\n\n`r31_extra.py`.\n\n'
    for k in [k for k in E if k.startswith('rank_agreement_platform')]:
        s += f"{k.replace('rank_agreement_platform_', 'Rank agreement with the truth over the configurations a platform would compare (decision models × no gate, gate on G*, on DP(G*), roots gate), ')}: " + ', '.join(f"{a} ρ = {v['spearman']:+.2f} (n = {v['n']})" for a, v in E[k].items()) + '.\n\n'
    m = E['papfa1_mechanism_sim_dbe_mix']
    s += (f"PA-PFA in sim-DBE-mix: fitted prerequisite weights η_pass = {m['eta'][0]:+.3f}, η_att = {m['eta'][1]:+.3f}; share of |V_J| at α = 1 due to successor terms {m['successor_share_of_V']:.2f}; "
          f"correlation of the successor part with the candidate's out-degree {m['corr_successor_part_outdegree']:+.2f}; mean out-degree of the chosen KC {m['mean_outdegree_of_choice_alpha1']:.3f} at α = 1 and {m['mean_outdegree_of_choice_alpha0']:.3f} at α = 0 (mean over KCs {m['mean_outdegree']:.3f}); 200 test learners × five positions.\n\n")
    for c in ('junyi', 'dbe_kt22'):
        g = E[f'gate_fallback_{c}']; s += f"Passed gate on the map, {c}: {g['fallback']} of {g['points']} decision points open no candidate (fallback); mean share of candidates open {g['mean_open_share']:.3f}.\n\n"
    return s


def s6():
    return ('# S31.6 The easy-gate interaction on Junyi\n\nThe full account of the interaction summarised in Section 6.4; the cell is recomputed independently in Section S29.7.\n\n'
            + open(f'{OUT}/easygate_paragraph.md').read() + '\n')


def s7():
    return f"# S31.7 Runs of release 17.0.0\n\n{len(glob.glob(f'{REPO}/runs_r31/*/*.json'))} training runs in `runs_r31/` (`jobs_r31.txt`): neural judge and 24 decision models in sim-PFA-mix, 20 orientation runs and one reproduction in sim-DBE-mix, 20 regularised anchored models on Junyi, 54 runs of the Junyi calibrated control (subsamples 4-9).\n\n"


if __name__ == '__main__':
    open(f'{OUT}/online_resource_6_s31.md', 'w').write(s1() + s2() + s3() + s4() + s5() + s6() + s7()); print('ok')
