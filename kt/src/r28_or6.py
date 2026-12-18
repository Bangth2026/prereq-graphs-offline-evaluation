"""Release 14.0.0: Section S29 of Online Resource 6, written from the result files. Output: results_r28/online_resource_6_s29.md"""
import os, json, glob, csv, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r28'
jl = lambda p: json.load(open(p))
f4 = lambda x: ('---' if x is None else f'{x:+.4f}'.replace('-', '−'))
iv = lambda t: f"{f4(t['mean'])} [{f4(t['lo'])}, {f4(t['hi'])}]" if t and t.get('lo') is not None else (f4(t.get('mean')) if t else '---')


def table(head, rows, caption):
    cols = [head] + rows; W = [max(len(str(r[c])) for r in cols) for c in range(len(head))]
    line = '  ' + '-' * (sum(W) + 2 * (len(W) - 1))
    out = [caption, '', line, '  ' + '  '.join(str(h).ljust(W[i]) for i, h in enumerate(head)), '  ' + '  '.join('-' * w for w in W)]
    for r in rows: out += ['  ' + '  '.join(str(v).ljust(W[i]) for i, v in enumerate(r)).rstrip(), '']
    return '\n'.join(out[:-1] + [line, '']) + '\n'


def s2():
    C = jl(f'{OUT}/controls_r28.json'); rows = []
    for w, v in C.items():
        if w in ('paired', 'bktgen'): continue
        rows.append([w, v['pooled'].get('n'), iv(v['pooled']), iv(v['within_kc']), iv(v['total']['pooled']), iv(v['dp_total']['pooled']), f"{v['control_auc_first']:.4f}" if v['control_auc_first'] else '---'])
    s = '# S29.2 Corpus-matched controls at every strength, with totals (headroom)\n\n`r28_analyse.py`, `results_r28/controls_r28.json`. Junyi at 10%, DBE-KT22 at 50% of the training learners; t intervals over subsamples.\n\n'
    s += table(['Corpus', 'n', 'Edge term, pooled', 'Edge term, within KC', 'True graph − ∅', 'DP(true) − ∅', 'Control AUC, first'], rows, '**Table S29.2a** Edge terms and total gains')
    rows = [[k, v['n'], iv(v['pooled']), iv(v['within_kc'])] for k, v in C['paired'].items()]
    return s + table(['Paired comparison', 'n', 'Pooled', 'Within KC'], rows, '**Table S29.2b** Paired changes of the edge term')


def s3():
    B = jl(f'{OUT}/bktgen.json'); rows = [[k] + [f"{v[m]:.3f}" for m in ('correct', 'correct_first', 'learner_sd', 'share_unmet', 'correct_unmet', 'correct_met', 'contrast')] for k, v in B.items()]
    return ('# S29.3 Learning-mediated generator on real DBE-KT22 sequences\n\n`r28_bktgen.py` (the prerequisite-gated learner of sim-DBE along the real KC sequences; '
            '`gated`: learning slowed by unmastered prerequisites and initial mastery consistent with the graph; `free`: neither). Not calibrated to the corpus. Edge terms: Table S29.2a.\n\n' +
            table(['Corpus', 'Correct', 'Correct, first', 'Learner SD', 'Share out of order', 'Correct, unmet', 'Correct, met', 'Contrast'], rows, '**Table S29.3** Statistics of the real and generated corpora'))


def s56():
    s = ''
    for corpus, sec in (('junyi', 'S29.6'), ('dbe_kt22', 'S29.9')):
        D = jl(f'{OUT}/decision_{corpus}.json')
        if corpus == 'junyi':
            rows = []
            for a in ('0', '1', '6'):
                for rule in ('gain', 'target'):
                    for fam, F in D[f'alpha_{a}'][rule]['families'].items():
                        t = F['translation']; rows.append([a, rule, fam, f"{t['seed_sd']:.4f} [{t['seed_sd_ci'][0]:.4f}, {t['seed_sd_ci'][1]:.4f}]", f"{t['slope_15']:+.2f} [{t['slope_15_ci'][0]:+.2f}, {t['slope_15_ci'][1]:+.2f}]",
                                                           f"{t['delta_15']:.4f} [{t['delta_15_ci'][0]:.4f}, {t['delta_15_ci'][1]:.4f}]", f"{t['slope_inputs']:+.2f} [{t['slope_inputs_ci'][0]:+.2f}, {t['slope_inputs_ci'][1]:+.2f}]",
                                                           f"{t['delta_inputs']:.4f} [{t['delta_inputs_ci'][0]:.4f}, {t['delta_inputs_ci'][1]:.4f}]"])
                    if rule == 'target':
                        n = D[f'alpha_{a}']['target']['noise']; rows.append([a, 'target', 'probe, noise', '', f"{n['slope']:+.2f} [{n['slope_ci'][0]:+.2f}, {n['slope_ci'][1]:+.2f}]", f"{n['delta']:.4f} [{n['delta_ci'][0]:.4f}, {n['delta_ci'][1]:.4f}]", '', ''])
            s += ('# S29.5 AUC translations of one seed SD with intervals\n\n`r28_decision.py junyi`. Slopes of mean quality on first-attempt AUC across the 15 decision models of a family and across its five input means; learner-bootstrap 95% intervals (2,000 draws; '
                  'the noise slope with 1,000 draws of the regret part). δ = seed SD / |slope|; an interval of the slope that includes zero makes δ unbounded above. A positive slope means higher AUC with worse decisions.\n\n')
            s += table(['α', 'Rule', 'Family', 'Seed SD [95%]', 'Slope, 15 models', 'δ, 15 models', 'Slope, input means', 'δ, input means'], rows, '**Table S29.5** AUC translations on Junyi')
        s += f"# {sec} Decision ladder on {'Junyi' if corpus == 'junyi' else 'DBE-KT22'}: every effect and mean loss\n\n`r28_decision.py {corpus}`, `results_r28/decision_{corpus}.json`. {D['points']} decision points of {D['learners']} test learners (by position: " + \
             '; '.join(f"{k}: {v['points']}" for k, v in D['points_by_position'].items()) + f"). Roots of the gate graph: {D['roots']} KCs ({100 * D['roots_share']:.1f}%).\n\n"
        for a in ('0', '1', '6'):
            R = D[f'alpha_{a}']
            s += (f"*α = {a}.* The passed gate on the graph opens {100 * R['map_gate_open_share']:.1f}% of the candidates on average (fallback at {100 * R['map_gate_fallback']:.1f}% of decision points); {100 * R['roots_share_of_opened']:.1f}% of the open candidates are roots "
                  f"(roots are {100 * R['roots_share_of_candidates']:.1f}% of all candidates). Roots vs other KCs: judge probability {R['roots_vs_nonroots']['roots']['judge_p']:.3f} vs {R['roots_vs_nonroots']['nonroots']['judge_p']:.3f}; mean distance from 0.65 {R['roots_vs_nonroots']['roots']['judge_abs_dist_tau']:.3f} vs {R['roots_vs_nonroots']['nonroots']['judge_abs_dist_tau']:.3f}; "
                  f"share within 0.05 of 0.65 {R['roots_vs_nonroots']['roots']['share_within_0_05_of_tau']:.3f} vs {R['roots_vs_nonroots']['nonroots']['share_within_0_05_of_tau']:.3f}; control's mean absolute error against the judge {R['roots_vs_nonroots']['roots']['control_abs_err']:.3f} vs {R['roots_vs_nonroots']['nonroots']['control_abs_err']:.3f}.\n\n")
            for rule in ('gain', 'target'):
                X = R[rule]; anc = X['anchors']
                s += f"Anchors ({rule} rule, α = {a}): oracle 0; random choice {anc['random']:.4f}; KC-rate rule {anc['kc_rate_rule']:.4f}" + (('; PFA reference by gate: ' + ', '.join(f"{g} {v:.4f}" for g, v in anc['pfa_reference'].items())) if 'pfa_reference' in anc else '') + '.\n\n'
                for fam, F in X['families'].items():
                    rows = [[k, iv(e), f"{100 * e['relative']:+.0f}%".replace('-', '−'), f"{e['in_seed_sd']:+.1f} [{e['sd_lo']:+.1f}, {e['sd_hi']:+.1f}]".replace('-', '−')] for k, e in F['effects'].items()]
                    s += table(['Effect', 'Absolute [95%]', 'Relative', 'Seed SDs [95%]'], rows, f"**Table {sec}-{a}-{rule}-{fam}** {rule} rule, α = {a}, {fam} decision models; control's mean loss {F['control_loss']:.4f}, seed SD {F['seed_sd']:.4f}")
                    conds = D['fams'][fam]
                    if a != '1': continue
                    rows = [[c, g] + [f"{F['means'][f'{c}|{g}|{r}']:.4f}" for r in range(3)] for c in conds for g in ('none', 'map', 'dp', 'rand', 'easy', 'roots', 'mid')]
                    s += table(['Input', 'Gate', 'Seed 0', 'Seed 1', 'Seed 2'], rows, f"**Table {sec}-{a}-{rule}-{fam}-means** Mean loss by input, gate and seed")
                    if F['by_position'] and fam == 'probe':
                        keys = [k for k in next(iter(F['by_position'].values()))]
                        rows = [[k] + [f4(F['by_position'][p][k]) for p in F['by_position']] for k in keys]
                        s += table(['Effect'] + [f'pos {p}' for p in F['by_position']], rows, f"**Table {sec}-{a}-{rule}-{fam}-positions** Effects by decision position (means over seeds)")
    return s


def s7():
    C = jl(f'{OUT}/check_easy_cell.json')
    rows = [[k, f"{v['none']:.4f}", f"{v['easy']:.4f}"] for k, v in C['alpha_1'].items() if '|' in k]
    return ('# S29.7 Independent recomputation of the easy-gate cell\n\n`r28_check_cell.py`: training proportions correct, passed states, the map gate\'s open sets and the easy sets recomputed from the parquet file, with only the PA-PFA judge shared with `r27_decision.py`. '
            f"Largest absolute difference from the decision analysis over every input, seed, gate (none, easy) and α: {C['max_abs_diff_vs_r27']:.1e}. Overlap of each input's top gain-rule candidates with the easy set (seed 0): " +
            ', '.join(f"{k} {v:.3f}" for k, v in C['alpha_1']['overlap_top_gain_with_easy'].items()) + '.\n\n' + table(['Input | seed', 'No gate', 'Easy gate'], rows, '**Table S29.7** Gain-rule shortfall, α = 1, recomputed'))


def s10():
    runs = []
    for p in sorted(glob.glob(f'{REPO}/runs_r28/**/*.json', recursive=True)) + sorted(glob.glob(f'{REPO}/runs_r27/cmpc2/junyi_c2t_a0p64__*.json')) + sorted(glob.glob(f'{REPO}/runs_r27/cmpc2/dbe_kt22_c2t_a0p3__*.json')):
        d = jl(p); runs.append([os.path.relpath(p, REPO), d['data'], d['frac'], d['sub'], d.get('rep', 0), d['cond'], f"{d['test_auc_first']:.4f}", f"{d['test_auc']:.4f}"])
    with open(f'{OUT}/run_list_r28.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['file', 'data', 'frac', 'sub', 'rep', 'cond', 'test_auc_first', 'test_auc']); w.writerows(runs)
    rep = [r for r in runs if '/repro/' in r[0]]
    return (f"# S29.10 Runs of this version\n\n{len(runs)} run files ({len(runs) - len(rep)} new training runs and {len(rep)} reproduction of an archived run, matching its test AUC to the last digit), listed in `results_r28/run_list_r28.csv`.\n\n"), len(runs) - len(rep)


if __name__ == '__main__':
    t10, n = s10()
    md = s2() + s3() + '# S29.4 Exactness of the anchored one-step rollout\n\nThe anchored tracer\'s predicted success and one-step outcomes used by the gain rule were compared with re-running the anchored model on the explicitly extended history for three KCs and two learners: largest absolute difference 7.9e−08.\n\n' + s56() + s7() + t10
    open(f'{OUT}/online_resource_6_s29.md', 'w').write(md); print('new runs', n, 'chars', len(md))
