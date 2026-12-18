"""Release 19.0.0: Section S33 of Online Resource 6 (reviewer report on UMUAI 30.11 V8), data-driven parts S33.1 to S33.7 and
S33.12, from the result files of release 19. Sections S33.8 to S33.11 hold material moved from the article and are added by
the build of Online Resource 6. Output: results_r33/online_resource_6_s33.md"""
import os, json, glob
from r28_or6 import table, iv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r33'
jl = lambda p: json.load(open(p))
f4 = lambda x: '---' if x is None else f'{x:+.4f}'
SD = lambda e: f"{e['in_seed_sd']:+.1f} [{e['sd_lo']:+.1f}, {e['sd_hi']:+.1f}]"
JN = {'papfa_0': 'PA-PFA, α = 0', 'papfa_1': 'PA-PFA, α = 1', 'papfa_6': 'PA-PFA, α = 6', 'papfaout_0': 'PA-PFA refitted, α = 0',
      'papfaout_1': 'PA-PFA refitted, α = 1', 'papfaout_6': 'PA-PFA refitted, α = 6', 'nn_empty': 'Neural, ∅', 'nn_auth': 'Neural, authored graph',
      'nn_authdp': 'Neural, rewired graph', 'nn_sym': 'Neural, undirected relations'}


def s1():
    S = jl(f'{OUT}/sensitivity.json')
    s = ('# S33.1 Sensitivity of the crediting criterion of the decision ladder\n\n`r33_sensitivity.py`, `results_r33/sensitivity.json`. In each world and rule, every contrast '
         'of the positive control (nine per family of decision models: probe, anchored tracer, and in sim-PFA-mix GKT) in seed SDs under the truth (*z*~T~) and under each judge (*z*~J~). '
         'Calibration: *z*~J~ = *b*~0~ + *b*~1~ *z*~T~ by least squares, residual SD *s*. A judge resolves a true effect of *d* seed SDs in the right direction with probability '
         '1 − Φ((1.96 *se*~J~ − *b*~0~ − *b*~1~ *d*)/*s*), *se*~J~ the median standard error in seed SDs; the criterion multiplies the probabilities of a logistic and the neural judge. '
         '*d*~80~: smallest *d* in [0, 20] with probability ≥ 0.8. The truth resolves an effect above 1.96 *se*~T~.\n\n')
    rows = []
    for w, W in S.items():
        for rule, R in W.items():
            for j in ('papfa_0', 'papfa_1', 'neural'):
                x = R[j]; rows.append([w, rule, j, f"{x['b0']:+.2f}", f"{x['b1']:+.2f}", f"{x['resid_sd']:.2f}", f"{x['corr']:+.2f}", f"{x['se']:.2f}", '---' if x['d80'] is None else f"{x['d80']:.1f}"])
    s += table(['World', 'Rule', 'Judge', 'b0', 'b1', 'Residual SD', 'Correlation', 'se', 'd80'], rows, '**Table S33.1a** Calibration of each judge against the truth')
    rows = []
    for w, W in S.items():
        for rule, R in W.items():
            for k in ('both_papfa_0_neural', 'both_papfa_1_neural'):
                x = R[k]; rows.append([w, rule, k.replace('both_', '').replace('_neural', ' and neural'), f"{R['n_contrasts']}", f"{R['truth_d_resolved']:.2f}", '---' if x['d80'] is None else f"{x['d80']:.1f}",
                                       ', '.join(f"{d}: {v:.2f}" for d, v in x['p_at'].items())])
    s += table(['World', 'Rule', 'Criterion', 'Contrasts', 'Truth resolves above', 'd80', 'Probability at d = 1, 2, 3, 5'], rows, '**Table S33.1b** Probability that the criterion credits a true effect of *d* seed SDs')
    return s


def ladder_tables(D, title, sec):
    s = f"*{title}.* {D['points']} decision points of {D['learners']} test learners. PA-PFA prerequisite weights (pass, attempt): fitted on all training learners {D['eta_all'][0]:+.3f}, {D['eta_all'][1]:+.3f}; refitted outside the subsample {D['eta_out'][0]:+.3f}, {D['eta_out'][1]:+.3f}. Share of the judge's values explained by KC: " + ', '.join(f"{JN.get(k.split('|')[0], k)} {k.split('|')[1]} {v:.2f}" for k, v in D['kc_share'].items()) + '.\n\n'
    s += 'First-attempt AUC of the decision models: ' + ', '.join(f'{k} {v:.4f}' for k, v in D['auc_first'].items()) + '.\n\n'
    for rule in ('gain', 'target'):
        rows = [[JN.get(jn, jn)] + [f"{v:.3f}" for v in D['judges'][jn][rule]['anchors'].values()] for jn in D['judges']]
        s += table(['Judge'] + list(next(iter(D['judges'].values()))[rule]['anchors']), rows, f"**Table {sec}-{rule}-anchors** {title}, {rule} rule: mean loss of the anchors")
        for fam in next(iter(D['judges'].values()))[rule]['families']:
            rows = []
            for jn in D['judges']:
                F = D['judges'][jn][rule]['families'][fam]
                for k, e in F['effects'].items():
                    rows.append([JN.get(jn, jn), f"{F['control_loss']:.3f}", f"{F['seed_sd']:.4f} ({F['seed_df']} df)", k.replace(' (control)', ''), iv(e), f"{100 * e['relative']:+.0f}%", SD(e)])
            s += table(['Judge', 'Control', 'Seed SD', 'Comparison', 'Effect', 'Relative', 'Seed SDs'], rows, f"**Table {sec}-{rule}-{fam}** {title}, {rule} rule, {fam}")
    return s


def s2():
    s = ('# S33.2 Decision ladders with refitted and graph-fed judges, and second subsamples of Junyi and DBE-KT22\n\n`r33_ladder.py`, `results_r33/ladder_<corpus>_s<sub>.json`. Judges: PA-PFA fitted on all training learners and refitted on the '
         'learners outside the decision models\' subsample (`results_r33/papfa_out_*.npz`), at α = 0, 1 and 6; neural judges trained outside the subsample without a graph, with the authored graph, '
         'with its rewiring and (DBE-KT22) with the undirected relations (`r33_judge_train.py`, `runs_r33/judge`). Gates on each family\'s control: passed gate on the authored graph (auth), on its '
         'rewiring (dp), roots only, and random gates of the same size (five draws). Intervals: two-level bootstrap over learners and seeds, 2,000 draws, seed SD drawn from its χ² distribution.\n\n')
    for p, t, k in ((f'{OUT}/ladder_junyi_s0.json', 'Junyi, subsample 0', 'S33.2a'), (f'{OUT}/ladder_junyi_s1.json', 'Junyi, subsample 1', 'S33.2b'), (f'{OUT}/ladder_dbe_kt22_s0.json', 'DBE-KT22, subsample 0', 'S33.2c'), (f'{OUT}/ladder_dbe_kt22_s1.json', 'DBE-KT22, subsample 1', 'S33.2d')):
        if os.path.exists(p): s += f'## {title_of(t)}\n\n' + ladder_tables(jl(p), t, k)
    return s


def title_of(t): return t


def s3():
    s = ('# S33.3 A replay judge\n\n`r33_replay.py`, `results_r33/replay_<corpus>.json`. A policy\'s choice is scored only where it equals the KC the learner practised next, with the observed '
         'first-attempt correctness (target rule) or the observed change at the next attempt on the same KC (gain rule). Seeds pooled; random choice: expected value with weights 1/|candidates|.\n\n')
    for c in ('dbe_kt22', 'junyi'):
        p = f'{OUT}/replay_{c}.json'
        if not os.path.exists(p): continue
        D = jl(p); s += f"*{c}:* {D['points']} decision points; the next KC was unattempted at {100 * D['next_kc_is_new']:.1f}% of them.\n\n"
        rows = [[k, f"{v['matched']:.1f}", f"{100 * v['match_rate']:.2f}%", f"{v['estimate']:.3f}" if v['estimate'] == v['estimate'] else '---',
                 f"[{v['lo']:.3f}, {v['hi']:.3f}]" if v['lo'] == v['lo'] else '---'] for k, v in D['policies'].items()]
        s += table(['Rule and policy', 'Matched decisions', 'Match rate', 'Replay estimate', '95% interval'], rows, f'**Table S33.3-{c}** Replay matches and estimates')
    return s


def s4():
    C = jl(f'{OUT}/controls_r33.json'); L = jl(f'{OUT}/ladder_dbe_kt22_s0.json')
    s = ('# S33.4 DBE-KT22 with the instructor relations undirected\n\nDBE-KT22 lists 101 of 101 instructor relations in both directions; the published relation is undirected. `r33_controls.py` '
         'adds the relations as a symmetric adjacency (sym_emb) and its rewiring (symrw_emb: the first-encounter-oriented graph rewired with seed 1000 + sub and symmetrised).\n\n')
    rows = []
    for k in ('undirected', 'first_encounter', 'paired_undirected_minus_first'):
        t = C['bkc_sym'][k]; rows.append([k, iv(t['pooled']), iv(t['within_kc']), str(t['pooled'].get('n'))])
    for k in ('edge_rev', 'edge_rnd'):
        t = C['bkc_sym']['release16'][k]; rows.append([k + ' (release 16)', iv(t['pooled']), iv(t['within_kc']), str(t['pooled'].get('n'))])
    for k, t in C['bkc_sym']['release16']['paired'].items(): rows.append([k + ' (release 16)', iv(t['pooled']), iv(t['within_kc']), str(t['pooled'].get('n'))])
    s += table(['Edge term', 'Pooled', 'Within KC', 'Subsamples'], rows, '**Table S33.4a** Calibrated free-form learning-level control (no prerequisite role): edge term of the true graph by orientation, 50%')
    auc = L['auc_first']; rows = [[c, ', '.join(f"{auc[f'{c}|{r}']:.4f}" for r in range(3))] for c in ('empty', 'expert_emb', 'expert_dp_emb', 'sym_emb', 'symrw_emb', 'gkt_empty', 'gkt_auth', 'gkt_authdp')]
    s += table(['Decision model', 'First-attempt AUC, seeds 0, 1, 2'], rows, '**Table S33.4b** Real DBE-KT22, 50%, subsample 0: first-attempt AUC of the decision models')
    s += 'Decision ladders with the undirected relations (family sym): Table S33.2c.\n\n'
    return s


def s5():
    R = jl(f'{OUT}/reanalysis.json'); C = jl(f'{OUT}/controls_r33.json')
    s = '# S33.5 Corpus-matched controls: change against change, batches and detectable changes\n\n'
    sim = C['sim0']; rows = [[k, iv(sim[k]['pooled']), iv(sim[k]['within_kc'])] for k in ('edge_off', 'edge_on', 'total_off', 'total_on')]
    rows.append(['change, effect on − off (paired)', iv(sim['change_on_minus_off']['pooled']), iv(sim['change_on_minus_off']['within_kc'])])
    s += ('*Change against change.* `r33_sim0.py` generates sim_pfa_mix0, sim-PFA-mix with RHO = 1: the learning increment no longer depends on the prerequisites\' state; graph, KC parameters, '
          'graph-consistent initial mastery, curriculum walk and random streams unchanged. Probe at 10%, five subsamples (`runs_r33/sim0`), paired with the archived sim-PFA-mix runs (`runs_r25_sim`).\n\n')
    s += table(['Term', 'Pooled', 'Within KC'], rows, '**Table S33.5a** Edge term and total gain of G* with (on) and without (off) the learning-level prerequisite effect')
    B = R['batch']; rows = []
    for lab, d in B['by_batch'].items():
        for w, t in d.items(): rows.append([lab, w, iv(t)])
    s += ('*Batches of the Junyi answer-level control.* Subsamples 0 to 3 (release 13.0.0, `runs_r27/cmpc2`) and 4 to 9 (release 17.0.0, `runs_r31/cmpc`) were run with the same scripts and commands, '
          'the same generated corpora and the same seeding rule (seed = subsample); they differ only in the training learners drawn (generator seed 12345 + subsample). Rerunning one archived run of each batch with the current code '
          f"reproduced it exactly (first-attempt AUC {', '.join(f'{v['rerun']:.6f}' for v in C['repro'].values())}).\n\n")
    s += table(['Batch', 'Edge term or change', 'Mean [95% t]'], rows, '**Table S33.5b** Junyi calibrated answer-level control by batch of subsamples')
    rows = [[w, f"{v['later_minus_first']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]", f"{v['df']:.1f}"] for w, v in B['interaction_change'].items()]
    s += table(['Strength', 'Later − first batch, change from α = 0', 'Welch df'], rows, '**Table S33.5c** Batch × strength interaction')
    rows = [[k, f4(v['mean']), f"[{v['lo']:+.4f}, {v['hi']:+.4f}]", str(v['n']), f"{v['mde']:.4f}"] for k, v in R['mde'].items()]
    s += table(['Paired change', 'Mean', '95% t', 'n', 'MDE (80%)'], rows, '**Table S33.5d** Smallest detectable paired change (80% power, two-sided 5%): MDE = half-width × (1 + t~0.80~ / t~0.975~)')
    H = R['hundred']; rows = [[c, f4(v['mean']), f"[{v['t_over_corpus_means']['lo']:+.4f}, {v['t_over_corpus_means']['hi']:+.4f}]", f"[{v['t_over_seed_means']['lo']:+.4f}, {v['t_over_seed_means']['hi']:+.4f}]",
                               f"[{v['crossed_bootstrap'][0]:+.4f}, {v['crossed_bootstrap'][1]:+.4f}]"] for c, v in H.items()]
    s += table(['Outcome', 'Mean', 't over corpus means', 't over seed means', 'Bootstrap, corpora × seeds'], rows, '**Table S33.5e** Gain of the support graph at 100% of the learners: intervals with and without seed variation (supersedes the interval of Table S27.5)')
    return s


def s6():
    R = jl(f'{OUT}/reanalysis.json')
    s = '# S33.6 Seed SDs and multiplicity of the decision analyses\n\n'
    rows = []
    for jn in ('papfa_0', 'papfa_1'):
        for k, v in R['seed_sd'][jn].items(): rows.append([jn, k, f"{v['sd']:.4f}", str(v['df']), f"[{v['chi2_ci'][0]:.4f}, {v['chi2_ci'][1]:.4f}]"])
    s += table(['Judge', 'Pooled inputs', 'Seed SD', 'df', '95% χ² interval'], rows, '**Table S33.6a** Seed SD of the anchored tracer\'s gain-rule shortfall on Junyi, by the inputs pooled')
    s += R['seed_sd']['note'] + '\n\n'
    rows = [[k, str(v['cells']), str(v['resolved']), f"{v['expected_by_chance']}", str(v['survive_bh'])] for k, v in R['multiplicity'].items()]
    s += table(['Analysis', 'Effects', 'Resolved (unadjusted)', 'Expected by chance', 'Surviving BH at 5%'], rows, '**Table S33.6b** Resolved cells and Benjamini--Hochberg adjustment within each decision analysis (normal-approximation p from each interval in seed SDs)')
    return s


def s7():
    ours = {c: [jl(p)['test_auc_first'] for p in sorted(glob.glob(f'{REPO}/runs_r32/gkt/dbe_kt22__f50__s0__{c}__steps.json') + glob.glob(f'{REPO}/runs_r32/gkt/dbe_kt22__f50__s0__{c}__rep*__steps.json'))] for c in ('gkt_empty', 'gkt_auth', 'gkt_authdp')}
    oursall = {c: [jl(p)['test_auc'] for p in sorted(glob.glob(f'{REPO}/runs_r32/gkt/dbe_kt22__f50__s0__{c}__steps.json') + glob.glob(f'{REPO}/runs_r32/gkt/dbe_kt22__f50__s0__{c}__rep*__steps.json'))] for c in ('gkt_empty', 'gkt_auth', 'gkt_authdp')}
    rows = []
    rng = lambda v: (f"{min(v):.4f} to {max(v):.4f} ({len(v)})" if len(v) > 1 else f"{v[0]:.4f} (1)") if v else '---'
    for c, pc in (('gkt_empty', 'pykt_empty'), ('gkt_auth', 'pykt_auth'), ('gkt_authdp', 'pykt_authdp')):
        P = [jl(p) for p in sorted(glob.glob(f'{REPO}/runs_r33/pykt/dbe_kt22__f50__s0__{pc}__steps.json') + glob.glob(f'{REPO}/runs_r33/pykt/dbe_kt22__f50__s0__{pc}__rep*__steps.json'))]
        rows.append([c.replace('gkt_', ''), rng(ours[c]), rng([q['test_auc_first'] for q in P]), rng(oursall[c]), rng([q['test_auc'] for q in P]),
                     ', '.join(f"{q['steps']} ({q['best_step']})" for q in P) or '---'])
    return ('# S33.7 GKT: re-implementation against the GKT of pyKT\n\nGKT here is a re-implementation (`models.GKT`, release 3; Section S32.1). `r33_pykt_gkt.py` trains the GKT of pyKT '
            '(pykt-toolkit 0.0.38, installed from PyPI; module `pykt/models/gkt.py` loaded on its own because the package initialiser needs a GUI toolkit; two-layer MLPs with batch norm, erase-add gate, '
            'GRU cell; hidden and embedding size 32, dropout 0.2) with the same data, subsample, batch size (64), learning rate, update budget, early stopping and evaluation as every tracer here, '
            'and the same three graphs (no edges, the oriented instructor relations, their rewiring with seed 1000), three seeds each. pyKT pads with −1 and predicts the KC at step *t* + 1 from the state after step *t*; '
            'the wrapper maps the padding and returns logits.\n\n'
            + table(['Graph', 'Ours, first attempts (seeds)', 'pyKT, first attempts (seeds)', 'Ours, all', 'pyKT, all', 'pyKT steps (best)'], rows,
                    '**Table S33.7** DBE-KT22, 50%, subsample 0: test AUC of the re-implemented GKT and of the GKT of pyKT')
            + 'The probe itself lost first-attempt AUC with the oriented relations (0.8134 to 0.8147 against 0.8163 to 0.8188 without a graph; undirected 0.8127 to 0.8173; Table S33.4b).\n\n')


def s12():
    n = {d: len(glob.glob(f'{REPO}/runs_r33/{d}/*__steps.json')) for d in ('judge', 'dec_dbe', 'dec_s1', 'bkc', 'sim0', 'repro', 'dbe_pred', 'pykt')}
    return ('# S33.12 Runs of releases 19.0.0 and 20.0.0\n\n' + ', '.join(f'{k}: {v}' for k, v in n.items() if v) + f' training runs in `runs_r33/` ({sum(n.values())} in all; `jobs_r33*.txt`).\n\n')


if __name__ == '__main__':
    open(f'{OUT}/online_resource_6_s33.md', 'w').write(s1() + s2() + s3() + s4() + s5() + s6() + s7() + s12()); print('ok')
