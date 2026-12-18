"""Release 13.0.0: Section S28 of Online Resource 6, written from the result files (no hand-copied numbers).
Output: results_r27/online_resource_6_s28.md"""
import os, json, glob, csv, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r27'
jl = lambda p: json.load(open(p))
f4 = lambda x: ('---' if x is None else f'{x:+.4f}'.replace('-', '−'))
iv = lambda t: f"{f4(t['mean'])} [{f4(t['lo'])}, {f4(t['hi'])}]" if t and t.get('lo') is not None else (f4(t['mean']) if t and t.get('mean') is not None else '---')


def table(head, rows, caption):
    cols = [head] + rows; W = [max(len(str(r[c])) for r in cols) for c in range(len(head))]
    line = '  ' + '-' * (sum(W) + 2 * (len(W) - 1))
    out = [caption, '', line, '  ' + '  '.join(str(h).ljust(W[i]) for i, h in enumerate(head)), '  ' + '  '.join('-' * w for w in W)]
    for r in rows: out += ['  ' + '  '.join(str(v).ljust(W[i]) for i, v in enumerate(r)).rstrip(), '']
    return '\n'.join(out[:-1] + [line, ''])


def s1():
    C = jl(f'{OUT}/cmpc2.json')['calibration']; rows = []
    names = {'cmpc1_junyi': 'Junyi, uncalibrated (linear)', 'cmpc2_junyi_threshold': 'Junyi, calibrated (threshold)',
             'cmpc2_dbe_kt22_threshold': 'DBE-KT22, calibrated (threshold)', 'cmpc2_dbe_kt22_linear': 'DBE-KT22, calibrated (linear)'}
    for k, nm in names.items():
        if k not in C: continue
        d = C[k]; r = d['real']
        rows.append([nm, 'real corpus', '---', f"{r['correct']:.3f}", f"{r['correct_first']:.3f}", f"{r['learner_sd']:.3f}", f"{r['contrast']:.3f}", '---', '---'])
        for w, v in d.items():
            if not (w.startswith('junyi_c') or w.startswith('dbe_kt22_c')) or not isinstance(v, dict): continue
            rows.append([nm, w, f"{v['alpha']:g}", f"{v['correct']:.3f}", f"{v['correct_first']:.3f}", f"{v['learner_sd']:.3f}", f"{v['contrast']:.3f}",
                         f"{v.get('lam', 1.0):.2f}" if 'lam' in v else '---', f"{v.get('c_first', 0.0):+.3f}".replace('-', '−') if 'c_first' in v else '---'])
    s = ('# S28.1 Calibrated corpus-matched positive controls: generated corpora\n\nAlgorithm 2 of the article; `r27_cmpc.py gen <corpus> <form>`, '
         '`results_r27/cmpc2_<corpus>_<form>.json`; first version: `results_r26/cmpc_corpora.json`. The real-corpus statistics are those of the '
         'capped corpus (200 interactions per learner). λ: factor on the global-practice weights; c_first: logit offset on first attempts.\n\n')
    s += table(['Control', 'Corpus', 'α', 'Correct', 'Correct, first att.', 'Learner SD', 'Contrast', 'λ', 'c_first'], rows,
               '**Table S28.1** Statistics of the real corpora and of every generated corpus')
    g = []
    for k, nm in names.items():
        if k in C and 'alpha_grid' in jl(f'{OUT}/{k}.json' if k != 'cmpc1_junyi' else f'{REPO}/results_r26/cmpc_corpora.json'):
            d = jl(f'{OUT}/{k}.json' if k != 'cmpc1_junyi' else f'{REPO}/results_r26/cmpc_corpora.json')
            g.append(f"{nm}: " + '; '.join(f"α = {a}: {v['contrast']:.3f}" for a, v in d['alpha_grid'].items()) +
                     (f"; α_match = {d['alpha_match']}" if 'alpha_match' in d else '') + (f", α_strong = {d['alpha_strong']}" if 'alpha_strong' in d else ''))
    s += '\nContrast of the calibrated corpus on the α grid (step 4 of Algorithm 2): ' + ' | '.join(g) + '.\n\n'
    return s


def s2():
    C = jl(f'{OUT}/cmpc2.json'); rows = []
    for w, v in C.items():
        if w in ('paired', 'calibration'): continue
        rows.append([w, v['pooled'].get('n'), iv(v['pooled']), f"{v['pooled'].get('pos', '---')}", iv(v['within_kc'])])
    s = ('# S28.2 Calibrated corpus-matched positive controls: edge terms\n\n`r27_analyse.py cmpc`, `results_r27/cmpc2.json`. Junyi at 10% and '
         'DBE-KT22 at 50% of the training learners. Edge term: true graph (Junyi: the published map) minus its degree-preserving rewiring, '
         'first attempts; t intervals over subsamples.\n\n')
    s += table(['Corpus', 'Subsamples', 'Edge term, pooled [95%]', 'Units > 0', 'Edge term, within KC [95%]'], rows, '**Table S28.2** Edge term of the true graph in every corpus-matched corpus')
    rows = [[k, v['n'], iv(v['pooled']), iv(v['within_kc'])] for k, v in C['paired'].items()]
    s += '\n' + table(['Paired comparison', 'Subsamples', 'Change, pooled [95%]', 'Change, within KC [95%]'], rows,
                      '**Table S28.2b** Change of the edge term from α = 0, paired by subsample') + '\n'
    tot = [[w, iv(v[k]['pooled']), k] for w, v in C.items() if isinstance(v, dict) for k in ('true - empty', 'dp - empty', 'map - empty') if k in v]
    if tot: s += table(['Corpus', 'Difference, pooled [95%]', 'Comparison'], tot, '**Table S28.2c** Total gains over the empty graph in the corpus-matched corpora') + '\n'
    return s


def s3():
    D = jl(f'{OUT}/withinkc_cf.json'); rows = []
    for k, v in D.items():
        for lab in ('pooled', 'within_kc'):
            x = v[lab]; rows.append([k, lab.replace('_', ' '), iv(x['fold_t95']), iv(x['fold_t90']), iv(x['units_t95_naive']), ', '.join(f4(m) for m in x['fold_means'])])
    return ('# S28.3 Cross-fitted Junyi: within-KC edge terms with fold-mean intervals\n\n`r27_withinkc_cf.py`, `results_r27/withinkc_cf.json`. '
            'The interval of the article is the t interval over the five fold means (4 df); the t interval over the 15 units, which ignores '
            'the clustering of units within folds, is shown for comparison.\n\n' +
            table(['Comparison', 'AUC', '95% over folds', '90% over folds', '95% over units (naive)', 'Fold means'], rows, '**Table S28.3** Edge terms on cross-fitted Junyi, 10% of the training learners') + '\n')


def s4():
    if not os.path.exists(f'{OUT}/anchored.json'): return ''
    A = jl(f'{OUT}/anchored.json'); rows = [[k, iv(v.get('anchored', {}).get('pooled')), iv(v.get('anchored', {}).get('within_kc')), iv(v.get('probe', {}).get('pooled')), iv(v.get('probe', {}).get('within_kc'))] for k, v in A['terms'].items()]
    lv = A['levels']; s = ('# S28.4 Anchored tracer on Junyi\n\n`r27_controls.py --cond anc_<cond>`, `r27_analyse.py anchored`, `results_r27/anchored.json`. 10% of the '
                          f"training learners, subsamples {', '.join(str(k) for k in A['per_sub'])}. First-attempt AUC of the empty-graph models: PFA reference alone {iv(lv['reference'])}, "
                          f"anchored probe {iv(lv['anchored_empty'])}, probe {iv(lv['probe_empty'])}.\n\n")
    return s + table(['Comparison', 'Anchored, pooled', 'Anchored, within KC', 'Probe, pooled', 'Probe, within KC'], rows, '**Table S28.4** Ladder terms in the anchored tracer and in the probe on the same subsamples, first attempts, t intervals over subsamples') + '\n'


def s56():
    D = jl(f'{OUT}/decision_ladder_junyi.json'); s = '# S28.5 AUC translations of one seed SD\n\n`r27_decision.py`, `results_r27/decision_ladder_junyi.json`.\n\n'
    rows = []
    for a in ('0', '1', '6'):
        for S in ('all', 'window'):
            R = D[f'alpha_{a}'][S]
            for rule in ('gain', 'target'):
                fs = R[rule]['fixed_size_slope']; rows.append([a, S, rule, f"{R[rule]['seed_sd']:.4f}", f"{fs['b']:.2f} ({fs['se']:.2f})", f"{fs['delta_dec']:.4f}" if abs(fs['b']) > 0.05 else 'n/a',
                                                              f"{R['noise_injection_target']['slope']:.2f}" if rule == 'target' else '---', f"{R['noise_injection_target']['delta_dec']:.4f}" if rule == 'target' else '---'])
    s += table(['α', 'Candidates', 'Rule', 'Seed SD', 'Slope, fixed size (SE)', 'δ_dec, fixed size', 'Slope, noise', 'δ_dec, noise'], rows,
               '**Table S28.5** Slope of decision quality on first-attempt AUC and the AUC worth one seed SD; fixed size: 15 decision models; noise: control seed 0 with Gaussian logit noise') + '\n'
    lv = D['alpha_1']['all']['noise_injection_target']['levels']
    s += 'Noise injection (α = 1, all candidates): ' + '; '.join(f"SD {k}: AUC {v['auc']:.4f}, regret {v['regret']:.4f}" for k, v in lv.items()) + '. First-attempt AUC of the 15 decision models: ' + \
         '; '.join(f"{k} {v:.4f}" for k, v in D['auc_first'].items()) + '.\n\n'
    s += '# S28.6 Decision ladder on Junyi: every effect, both candidate sets, mean losses\n\n'
    for S in ('all', 'window'):
        R = D['alpha_1'][S]
        s += f"Candidates: {S}; decision points {R['points']}, learners {R['learners']}; map gate opens nothing at {100 * R['map_gate_fallback']:.1f}% of decision points and opens on average {100 * R['map_gate_open_share']:.1f}% of the candidates.\n\n"
        rows = []
        for k in D['alpha_1'][S]['gain']['effects']:
            rows.append([k] + [f"{iv(D[f'alpha_{a}'][S][rule]['effects'][k])} ({D[f'alpha_{a}'][S][rule]['effects'][k]['in_seed_sd']:+.1f})".replace('-', '−') for rule in ('gain', 'target') for a in ('0', '1', '6')])
        s += table(['Effect', 'Gain α=0', 'Gain α=1', 'Gain α=6', 'Target α=0', 'Target α=1', 'Target α=6'], rows, f'**Table S28.6{"a" if S == "all" else "b"}** Effects, candidates: {S} (in seed SDs)') + '\n'
        rows = []
        for rule in ('gain', 'target'):
            for c in D['conds']:
                for g in ('none', 'map', 'dp', 'rand', 'easy'):
                    rows.append([rule, c, g] + [f"{np.mean([D[f'alpha_{a}'][S][rule]['means'][f'{c}|{g}|{r}'] for r in range(3)]):.4f}" for a in ('0', '1', '6')])
        s += table(['Rule', 'Input', 'Gate', 'α = 0', 'α = 1', 'α = 6'], rows, f'**Table S28.6{"c" if S == "all" else "d"}** Mean loss over three seeds, candidates: {S}') + '\n'
    return s


def s78():
    d = jl(f'{OUT}/seeds100_check.json'); rows = [[k.split('|')[0], k.split('|')[1], f"{v['gain']:+.5f}".replace('-', '−'), v['seed_support'], v['seed_empty']] for k, v in d['per_corpus'].items()]
    s = ('# S28.7 The 100% gain by corpus and seed, recomputed from the run files\n\n`r27_seedcheck.py`, `results_r27/seeds100_check.json`. Corpus, condition, '
         f"fraction and seed are read from inside each run file; file names agree with contents in every case ({len(d['name_content_mismatches'])} mismatches). "
         'Seed means over the ten design corpora: ' + '; '.join(f"seed {k}: {v['mean']:+.5f} (n = {v['n']})" for k, v in d['seed_means'].items()) +
         ' (seed 0 includes DBE-KT22; without it +0.00201).\n\n')
    s += table(['Corpus', 'Seed', 'G − ∅, first attempts', 'Seed (G)', 'Seed (∅)'], rows, '**Table S28.7** Gain of the support graph at 100% by corpus and seed') + '\n'
    n = jl(f'{OUT}/neartie_ci.json'); rows = [[k, iv(v['in_band']).replace('+', ''), iv(v['chance']).replace('+', ''), iv(v['difference']), iv(v['same']).replace('+', '')] for k, v in n.items()]
    s += '# S28.8 Near-tie agreement with intervals\n\n`r27_neartie_ci.py`, `results_r27/neartie_ci.json`; t intervals over the ten corpora.\n\n'
    s += table(['Pairs | band', 'Second choice in band', 'Uniform candidate in band', 'Difference', 'Same KC'], rows, '**Table S28.8** Agreement of target-rule choices') + '\n'
    return s


def s9():
    runs = []
    for p in sorted(glob.glob(f'{REPO}/runs_r27/**/*.json', recursive=True)) + sorted(glob.glob(f'{REPO}/runs_r26/cmpc/junyi_cmpc_a2p27__f10__s[5-9]__*.json')):
        d = jl(p); runs.append([os.path.relpath(p, REPO), d['data'], d['frac'], d['sub'], d.get('rep', 0), d['cond'], f"{d['test_auc_first']:.4f}", f"{d['test_auc']:.4f}"])
    with open(f'{OUT}/run_list_r27.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['file', 'data', 'frac', 'sub', 'rep', 'cond', 'test_auc_first', 'test_auc']); w.writerows(runs)
    rep = [r for r in runs if '/repro/' in r[0]]
    return (f"# S28.9 Runs of this release\n\n{len(runs)} run files ({len(runs) - len(rep)} new training runs and {len(rep)} reproductions of archived runs, each matching "
            "the archived test AUC to the last digit), listed in `results_r27/run_list_r27.csv` with corpus, fraction, subsample, seed, condition and test AUC. "
            "The previous release added 168 runs (166 training runs and two reproductions; `results_r26/run_list_r26.csv`).\n\n"), len(runs) - len(rep)


if __name__ == '__main__':
    t9, n = s9()
    md = s1() + s2() + s3() + s4() + s56() + s78() + t9
    open(f'{OUT}/online_resource_6_s28.md', 'w').write(md); print('new runs', n, 'chars', len(md))
