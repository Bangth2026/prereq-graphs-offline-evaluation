"""Release 18.0.0: Section S32 of Online Resource 6 (GKT as a decision model; a neural judge for DBE-KT22), from the
result files. Output: results_r32/online_resource_6_s32.md"""
import os, json, glob
from r28_or6 import table, iv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r32'
jl = lambda p: json.load(open(p))
SD = lambda e: f"{e['in_seed_sd']:+.1f} [{e['sd_lo']:+.1f}, {e['sd_hi']:+.1f}]"


def s1():
    D = jl(f'{OUT}/dbe_ladder.json'); rows = [[k.split('|')[0], k.split('|')[1], f'{v:.4f}'] for k, v in D['auc_first'].items()]
    runs = sorted(glob.glob(f'{REPO}/runs_r32/gkt/*__steps.json'))
    rows2 = []
    for p in runs:
        j = jl(p); rows2.append([os.path.basename(p).replace('__steps.json', ''), f"{j.get('test_auc', j.get('auc', float('nan'))):.4f}" if isinstance(j.get('test_auc', j.get('auc')), float) else '---',
                                 f"{j['test_auc_first']:.4f}" if isinstance(j.get('test_auc_first'), float) else '---'])
    s = ('# S32.1 GKT: implementation and prediction\n\n`r32_gkt.py`. GKT (Nakagawa et al. 2019) with a hidden state of 32 per KC, a self-message and a neighbour message '
         '(one linear layer with ReLU on the practised KC\'s state and answer embedding, concatenated with the neighbour\'s state plus its KC embedding; separate for out- and in-neighbours), '
         'a GRU cell for the update, dropout 0.2 and the success prediction σ(out(h_k + e_k)) for KC k (`models.GKT`, re-implemented in release 3). Without edges only the self-message updates a state; '
         'every parameter is kept (empty-graph control). The exact one-step own-KC gain replays the self-message update with outcome y = 0 and 1. Batch 64, Adam with learning rate 0.002, '
         'the step budget and early stopping of the other tracers, three seeds per input. '
         'Inputs: no edges, the authored relations (DBE-KT22: the oriented instructor relations; simulated worlds: the true graph G*), their degree-preserving rewiring (seed 1000).\n\n')
    s += table(['Model', 'Seed', 'First-attempt AUC'], rows, '**Table S32.1a** DBE-KT22, 50%, subsample 0: first-attempt AUC of the decision models')
    if rows2: s += table(['Run', 'Test AUC', 'First-attempt AUC'], rows2, '**Table S32.1b** Every GKT run of release 18.0.0')
    return s


def s2():
    D = jl(f'{OUT}/dbe_ladder.json')
    s = (f"# S32.2 DBE-KT22: decision ladder with GKT and the probe under four judges\n\n`r32_dbe.py`, `results_r32/dbe_ladder.json`. {D['points']} decision points of {D['learners']} test learners. "
         'Judges: PA-PFA with the oriented relations at α = 0, 1, 6; a neural judge, the empty-graph probe trained on the 50% of the training learners outside subsample 0 '
         '(`r32_judge_train.py --frac 0.51`; `runs_r32/judge`). The probe\'s decision models are those of release 15.0.0 (`results_r28/dec_scores`).\n\n')
    s += 'Share of the judge\'s value explained by KC: ' + ', '.join(f'{k} {v:.3f}' for k, v in D['kc_share'].items()) + '.\n\n'
    for jn, R in D['judges'].items():
        for rule in ('gain', 'target'):
            s += f"## {jn}, {rule} rule\n\nAnchors: " + ', '.join(f'{k} {v:.4f}' for k, v in R[rule]['anchors'].items()) + '.\n\n'
            for fam, F in R[rule]['families'].items():
                s += f"*{fam}:* control loss {F['control_loss']:.4f}; seed SD {F['seed_sd']:.4f}.\n\n"
                rows = [[k, iv(e), SD(e)] for k, e in F['effects'].items()]
                s += table(['Comparison', 'Effect', 'Seed SDs'], rows, f'**Table S32.2-{jn}-{rule}-{fam}**')
                if fam != 'gkt': continue
                rows = [[k, f'{v:.4f}'] for k, v in F['means'].items()]
                s += table(['Model | gate | seed', 'Mean loss'], rows, f'**Table S32.2-{jn}-{rule}-{fam}-all**')
    return s


def s3():
    E = jl(f'{OUT}/extra.json'); rows = [[k.split('|')[0], k.split('|')[1], f"{v['sd_over_kcs_first']:.3f}", f"{v['sd_over_learners_first']:.3f}", f"{v['kc_share_mean']:.3f}"] for k, v in E['summary'].items()]
    return ('# S32.3 What GKT\'s scores vary with\n\n`r32_extra.py`. D: own-KC one-step gain; P: success probability. SD over KCs of the mean over learners, and mean over KCs of the SD over learners, '
            'at the first decision position (step 10); share of variance explained by KC, mean over the decision positions; means over three seeds.\n\n'
            + table(['Model', 'Score', 'SD over KCs', 'SD over learners', 'Share explained by KC'], rows, '**Table S32.3** DBE-KT22'))


def s4():
    s = '# S32.4 GKT in the simulated worlds\n\n`r32_simworld.py` runs the positive control of the decision ladder (r30_simdec.py, r31_simdec.py) unchanged, with GKT as a third family of decision models (25%, subsample 0, three seeds per input).\n\n'
    for w in ('sim_pfa_mix', 'sim_dbe_mix'):
        p = f'{OUT}/simdec_gkt_{w}.json'
        if not os.path.exists(p): s += f'*{w}:* not run in this release.\n\n'; continue
        D = jl(p); s += f"## {w}\n\n{D['points']} decision points of {D['learners']} test learners; τ = {D.get('tau', 0.65):.4f}.\n\n"
        s += 'Rank agreement with the truth over every configuration: ' + ', '.join(f"{k} ρ = {v['spearman']:+.3f}" for k, v in D['rank_agreement_with_truth'].items()) + '.\n\n'
        for jn, R in D['judges'].items():
            for rule in ('gain', 'target'):
                F = R[rule]['families']['gkt']
                s += f"*{jn}, {rule}, GKT:* control loss {F['control_loss']:.4f}; seed SD {F['seed_sd']:.4f}. Anchors: " + ', '.join(f'{k} {v:.4f}' for k, v in R[rule]['anchors'].items()) + '.\n\n'
                rows = [[k, iv(e), f"{100 * e['relative']:+.0f}%", SD(e)] for k, e in F['effects'].items()]
                s += table(['Comparison', 'Effect', 'Relative', 'Seed SDs'], rows, f'**Table S32.4-{w}-{jn}-{rule}**')
    return s


def s5():
    n = len(glob.glob(f'{REPO}/runs_r32/*/*__steps.json'))
    return f"# S32.5 Runs of release 18.0.0\n\n{n} training runs in `runs_r32/` (`jobs_r32.txt`, `jobs_r32_gkt.txt`): the DBE-KT22 neural judge and GKT decision models (three inputs × three seeds per corpus or world).\n\n"


if __name__ == '__main__':
    open(f'{OUT}/online_resource_6_s32.md', 'w').write(s1() + s2() + s3() + s4() + s5()); print('ok')
