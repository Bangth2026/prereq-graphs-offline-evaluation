"""Release 10.0.0: analyses of the runs of the seventh UMUAI version (fourth revision).

1. positive_control_r24.json: the ladder of every simulated world (r23_analyse.positive_control) with subsamples 3 and 4
   of sim_dbe_mix for every rung (runs_r24_sim: uni_emb, er_emb, true_er_emb), so that all rungs of Table S17.2 rest on
   five subsamples per size; and the positive control in the worlds sim_dbe_mix_soft and sim_rnd_mix (r24_sim.py;
   empty, true_dp_emb, true_emb at 10%, five subsamples).
2. junyi_edges.json: the log-built support graph against its degree-preserving rewiring on Junyi, embedding entry
   point, five subsamples at 10% (dp_emb subsamples 2-4 in runs_r24; the rest archived), beside the published map.
3. es_first.json: the gain of the support graph (both entry points) over the empty graph at 10%, subsample 0 of the ten
   corpora, with early stopping and model selection on the validation AUC of first attempts (runs_r24, __esfirst),
   against the same comparison under the usual criterion (archived runs).
4. attention_bias.json: entry point (B) alone with beta_pre and beta_suc at ten times the learning rate (battn_lr10,
   runs_r24) against the empty graph, subsample 0 of the ten corpora; the change of beta_pre and beta_suc in training.
5. xes_rules.json: H1 (support - empty, both entry points) on XES3G5M under the first-KC rule of the replication
   (runs_r14) and with every answer to a multi-KC question dropped (xes3g5m1; runs_r19 subsamples 0-1, runs_r24 2-4).
"""
import os, sys, json, glob, numpy as np, pandas as pd
from scipy.stats import t as tdist, wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r21_analyse as A
import r14_common as C
from r23_analyse import tsumm, positive_control as pc23
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r24'; os.makedirs(OUT, exist_ok=True)
CORP = ['assist09', 'assist12', 'assist15', 'assist17', 'junyi', 'algebra05', 'eedi', 'ednet', 'bridge06', 'statics11']
DIRS = [f'{REPO}/runs_r20_sim', f'{REPO}/runs_r21_sim', f'{REPO}/runs_r22_sim', f'{REPO}/runs_r23_sim', f'{REPO}/runs_r24_sim']


def positive_control():
    import r23_analyse as P
    P.DIRS = DIRS; P.OUT = OUT; P.WORLDS = ('sim_dbe', 'sim_dbe_mix', 'sim_a09')
    out = P.positive_control()
    os.replace(f'{OUT}/positive_control.json', f'{OUT}/positive_control_r24.json')
    new = {}
    for w in ('sim_dbe_mix_soft', 'sim_rnd_mix'):
        R = A.runs([f'{REPO}/runs_r24_sim'], w); res = {}
        for a, b in (('true_emb', 'true_dp_emb'), ('true_emb', 'empty'), ('true_dp_emb', 'empty')):
            for col, sfx in (('test_auc_first', ''), ('test_auc', ':all')):
                v = [R[(10, s, a)][col] - R[(10, s, b)][col] for s in range(5) if (10, s, a) in R and (10, s, b) in R]
                if v: res[f'{a}-{b}{sfx}'] = tsumm(v)
        new[w] = res
        print(w, {k: (round(v['mean'], 4), v['n'], v['pos'], v['ci'] and [round(x, 4) for x in v['ci']]) for k, v in res.items()})
    out['new_worlds'] = new
    json.dump(out, open(f'{OUT}/positive_control_r24.json', 'w'), indent=1)
    return out


def load_all(pattern):
    R = {}
    for d in sorted(glob.glob(f'{REPO}/runs*')):
        if not os.path.isdir(d): continue
        for f in glob.glob(f'{d}/{pattern}'):
            j = json.load(open(f))
            if j.get('placeholder') or j.get('budget', 'steps') != 'steps' or int(j.get('rep', 0) or 0) != 0: continue
            if int(j.get('maxlen', 200) or 200) != 200 or round(float(j.get('lr', 0.002)), 4) != 0.002 or j.get('es_first'): continue
            R.setdefault((int(j['sub']), j['cond']), j)
    return R


def junyi_edges():
    R = load_all('junyi__f10__s*__steps.json'); out = {}
    for a, b in (('support_emb', 'dp_emb'), ('support_emb', 'empty'), ('dp_emb', 'empty'), ('map_emb', 'map_dp_emb')):
        for col in ('test_auc_first', 'test_auc'):
            v = [R[(s, a)][col] - R[(s, b)][col] for s in range(5) if (s, a) in R and (s, b) in R]
            if v: out[f'{a}-{b}|{col}'] = tsumm(v)
    json.dump(out, open(f'{OUT}/junyi_edges.json', 'w'), indent=1)
    print({k: (round(v['mean'], 4), v['n'], v['pos'], v['ci'] and [round(x, 4) for x in v['ci']], round(v.get('mde80', 0), 4)) for k, v in out.items()})
    return out


def corpus_summary(rows):
    df = pd.DataFrame(rows); cm = df.groupby('data').d.mean(); n = cm.size; se = cm.std(ddof=1) / np.sqrt(n); q = tdist.ppf(.975, n - 1)
    return dict(mean=float(cm.mean()), pos=int((cm > 0).sum()), n=int(n), ci=[float(cm.mean() - q * se), float(cm.mean() + q * se)],
                p_wilcoxon=float(wilcoxon(cm.values).pvalue), per_corpus=cm.to_dict())


def es_first():
    ARCH, N13, REF = C.reference_runs(); L = C.ladder_runs(); R = dict(REF); R.update({k: v for k, v in L.items() if k not in R})
    E = {}
    for f in glob.glob(f'{REPO}/runs_r24/*__f10__s0__*__steps__esfirst.json'):
        j = json.load(open(f)); E[(j['data'], j['cond'])] = j
    out = {}
    for col in ('test_auc_first', 'test_auc'):
        es = [dict(data=c, d=E[(c, 'support')][col] - E[(c, 'empty')][col]) for c in CORP if (c, 'support') in E and (c, 'empty') in E]
        base = [dict(data=c, d=R[(c, 0.1, 0, 'support', 0, 0.002)][0][col] - R[(c, 0.1, 0, 'empty', 0, 0.002)][0][col])
                for c in CORP if (c, 'support') in E and (c, 0.1, 0, 'support', 0, 0.002) in R and (c, 0.1, 0, 'empty', 0, 0.002) in R]
        if len(es) >= 4:
            out[f'es_first|{col}'] = corpus_summary(es); out[f'usual|{col}'] = corpus_summary(base)
            ctl = [dict(data=c, d=E[(c, 'empty')][col] - R[(c, 0.1, 0, 'empty', 0, 0.002)][0][col]) for c in CORP if (c, 'empty') in E and (c, 0.1, 0, 'empty', 0, 0.002) in R]
            out[f'control_es_minus_usual|{col}'] = corpus_summary(ctl)
    out['best_step'] = {f'{c}|{k}': E[(c, k)]['best_step'] for (c, k) in E}
    json.dump(out, open(f'{OUT}/es_first.json', 'w'), indent=1)
    for k, v in out.items():
        if k != 'best_step': print(k, round(v['mean'], 4), v['pos'], v['n'], [round(x, 4) for x in v['ci']], round(v['p_wilcoxon'], 3))
    return out


def attention_bias():
    ARCH, N13, REF = C.reference_runs(); R = REF; B = {}
    for f in glob.glob(f'{REPO}/runs_r24/*__f10__s0__battn_lr10__steps.json'):
        j = json.load(open(f)); B[j['data']] = j
    out = {}
    for col in ('test_auc_first', 'test_auc'):
        rows = [dict(data=c, d=B[c][col] - R[(c, 0.1, 0, 'empty', 0, 0.002)][0][col]) for c in CORP if c in B and (c, 0.1, 0, 'empty', 0, 0.002) in R]
        if len(rows) >= 4: out[f'battn_lr10-empty|{col}'] = corpus_summary(rows)
    ch = {c: {k: B[c]['beta_final'][k] - B[c]['beta_init'][k] for k in B[c]['beta_final']} for c in B}
    out['beta_change'] = ch
    out['beta_abs_change_median'] = float(np.median([abs(v) for d in ch.values() for v in d.values()])) if ch else None
    json.dump(out, open(f'{OUT}/attention_bias.json', 'w'), indent=1)
    for k, v in out.items():
        if isinstance(v, dict) and 'mean' in v: print(k, round(v['mean'], 4), v['pos'], v['n'], [round(x, 4) for x in v['ci']])
    print('median |beta change|', out['beta_abs_change_median'])
    return out


def xes_rules():
    out = {}
    for data in ('xes3g5m', 'xes3g5m1'):
        R = {}
        for d in (f'{REPO}/runs_r14', f'{REPO}/runs_r19', f'{REPO}/runs_r24'):
            for f in glob.glob(f'{d}/{data}__f10__s*__steps.json'):
                j = json.load(open(f))
                if j['data'] == data and int(j.get('rep', 0) or 0) == 0: R.setdefault((int(j['sub']), j['cond']), j)
        for col in ('test_auc_first', 'test_auc'):
            v = [R[(s, 'support')][col] - R[(s, 'empty')][col] for s in range(5) if (s, 'support') in R and (s, 'empty') in R]
            if v: out[f'{data}|{col}'] = tsumm(v)
    json.dump(out, open(f'{OUT}/xes_rules.json', 'w'), indent=1)
    print({k: (round(v['mean'], 4), v['n'], v['pos'], v['ci'] and [round(x, 4) for x in v['ci']]) for k, v in out.items()})
    return out


if __name__ == '__main__':
    what = sys.argv[1:] or ['positive_control', 'junyi_edges', 'es_first', 'attention_bias', 'xes_rules']
    for w in what: globals()[w]()
