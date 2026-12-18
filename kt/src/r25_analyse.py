"""Release 11.0.0: analyses of the runs of the eighth UMUAI version (reviewer reports on V7). No training.

1. positive_control_r25.json  the positive control in the two new worlds (sim_rndloc_mix, sim_pfa_mix; empty, true_dp_emb,
   true_emb at 10%, five subsamples), and a table of all seven worlds: share of first attempts made before a true
   prerequisite is mastered, correctness contrast (met - unmet), their product, and the edge term G* - DP(G*) at 10%,
   with Spearman correlations over the worlds (M1(b)).
2. junyi_map_r25.json  the published Junyi map against its degree-preserving rewiring at the embedding entry point over
   20 subsamples at 10% (0-4 archived, 5-19 in runs_r25), t interval, MDE, TOST at 0.002 and 0.003 (M4).
3. simplekt_r25.json  the core ladder inside simpleKT-E on the 32 units of the primary design: ER - empty,
   DP - ER, G - DP, G - empty; mixed-model, t and cluster-bootstrap intervals and TOST as r24_stats.py (M3).
4. split2_r25.json  a second learner split (r25_controls.py --split2) on subsample 0 of the ten corpora: the total
   G - empty and the edge term G - DP at (E) under split 2, beside the same units under the archived split (minor 5).
5. curve100_r25.json  the gain of the support graph at 100% (three seeds) with a t interval over corpus means of the
   seed-averaged differences (minor 15).
6. sesoi_r25.json  smallest effects of interest derived from decisions: the AUC change that moves the target rule's
   regret by one seed standard deviation at the Rasch slope and at the steepest slope in its 95% interval; the AUC change
   that moves closed-loop net mastery by 0.1 KC at the slope of net mastery on first-attempt AUC across the 24 tracers
   of each world (within training cells) (M2).
"""
import os, sys, json, glob, collections, numpy as np, pandas as pd
from scipy.stats import t as tdist, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r14_common as C
from r22_stats import U32, tmde
from r24_stats import intervals
from r23_analyse import tsumm
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r25'; os.makedirs(OUT, exist_ok=True)
CORP = ['assist09', 'assist12', 'assist15', 'assist17', 'junyi', 'algebra05', 'eedi', 'ednet', 'bridge06', 'statics11']


def jl(p): return json.load(open(p))


def runs(dirs, data=None):
    R = {}
    for d in dirs:
        for p in glob.glob(f'{d}/*.json'):
            j = jl(p)
            if 'tag' not in j or (data and j['data'] != data): continue
            R[(j['data'], int(round(j['frac'] * 100)), j['sub'], j['cond'], j.get('rep', 0))] = j
    return R


def tost(v, ds=(0.002, 0.003)):
    v = np.asarray(v); n = len(v); se = v.std(ddof=1) / np.sqrt(n); m = v.mean(); q = tdist.ppf(0.95, n - 1)
    return {f'{d:.3f}': bool(m - q * se > -d and m + q * se < d) for d in ds} | dict(ci90=[float(m - q * se), float(m + q * se)])


# ------------------------------------------------------------------------------------------------ 1. positive control
def positive_control():
    R = runs([f'{REPO}/runs_r25_sim']); new = {}
    for w in ('sim_rndloc_mix', 'sim_pfa_mix'):
        res = {}
        for a, b in (('true_emb', 'true_dp_emb'), ('true_emb', 'empty'), ('true_dp_emb', 'empty')):
            for col, sfx in (('test_auc_first', ''), ('test_auc', ':all')):
                v = [R[(w, 10, s, a, 0)][col] - R[(w, 10, s, b, 0)][col] for s in range(5) if (w, 10, s, a, 0) in R and (w, 10, s, b, 0) in R]
                if len(v) >= 2: res[f'{a}-{b}{sfx}'] = tsumm(v)
        new[w] = res
    P24 = jl(f'{REPO}/results_r24/positive_control_r24.json')
    sh = jl(f'{REPO}/results_r22/prereq_share.json') | jl(f'{REPO}/results_r24/prereq_share_r24.json') | jl(f'{REPO}/results_r25/prereq_share_r25.json')
    edge = {w: P24['by_world'][w]['10']['true_emb-true_dp_emb'] for w in ('sim_dbe', 'sim_dbe_mix', 'sim_a09')}
    edge.update({w: P24['new_worlds'][w]['true_emb-true_dp_emb'] for w in ('sim_dbe_mix_soft', 'sim_rnd_mix')})
    edge.update({w: new[w]['true_emb-true_dp_emb'] for w in new if 'true_emb-true_dp_emb' in new[w]})
    table = {}
    for w, e in edge.items():
        s = sh[w]; con = s['correct_if_met'] - s['correct_if_unmet']
        table[w] = dict(share=s['share_all'], contrast=con, product=s['share_all'] * con, edge=e['mean'], ci=e['ci'], pos=e['pos'], n=e['n'])
    ws = list(table); x = {k: [table[w][k] for w in ws] for k in ('share', 'contrast', 'product', 'edge')}
    cor = {k: dict(zip(('rho', 'p'), map(float, spearmanr(x[k], x['edge'])))) for k in ('share', 'contrast', 'product')}
    wo = [w for w in ws if w != 'sim_a09']; xo = {k: [table[w][k] for w in wo] for k in ('share', 'contrast', 'product', 'edge')}
    cor_wo = {k: dict(zip(('rho', 'p'), map(float, spearmanr(xo[k], xo['edge'])))) for k in ('share', 'contrast', 'product')}
    out = dict(new_worlds=new, worlds=table, spearman_all=cor, spearman_without_sim_a09=cor_wo)
    json.dump(out, open(f'{OUT}/positive_control_r25.json', 'w'), indent=1)
    for w, r in table.items():
        print(f"{w:18s} share {r['share']:.2f} contrast {r['contrast']:.2f} product {r['product']:.3f} edge {r['edge']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] {r['pos']}/{r['n']}")
    print('spearman', cor, 'without a09', cor_wo)
    return out


# ------------------------------------------------------------------------------------------------ 2. Junyi map
def junyi_map():
    R = runs([f'{REPO}/runs_r9', f'{REPO}/runs_r14', f'{REPO}/runs_r16', f'{REPO}/runs_r20', f'{REPO}/runs_r23', f'{REPO}/runs_r24', f'{REPO}/runs_r25'], 'junyi')
    out = {}
    for (ca, cb), col in [(p, c) for p in (('map_emb', 'map_dp_emb'), ('support_emb', 'dp_emb'), ('map_emb', 'support_emb')) for c in ('test_auc_first', 'test_auc')]:
        v = []; subs = []
        for s in range(20):
            a, b = R.get(('junyi', 10, s, ca, 0)), R.get(('junyi', 10, s, cb, 0))
            if a and b: v.append(a[col] - b[col]); subs.append(s)
        if len(v) < 2: continue
        t = tsumm(v); t.update(tost(v)); t['subsamples'] = subs
        t['first5'] = tsumm(v[:5]) if len(v) >= 5 else None; t['new15'] = tsumm(v[5:]) if len(v) > 6 else None
        if len(v) < 2: continue
        out[col if (ca, cb) == ('map_emb', 'map_dp_emb') else f'{ca}-{cb}|{col}'] = t
        print(f'junyi {ca} - {cb}', col, round(t['mean'], 4), t['n'], t['pos'], [round(x, 4) for x in t['ci']], 'MDE', round(t['mde80'], 4), 'TOST', {k: t[k] for k in ('0.002', '0.003')})
    json.dump(out, open(f'{OUT}/junyi_map_r25.json', 'w'), indent=1)
    return out


# ------------------------------------------------------------------------------------------------ 3. simpleKT-E
def simplekt():
    R = {}
    for k, v in runs([f'{REPO}/runs_r25/skt']).items():
        c, f, s, cond, rep = k; R[(c, 0.1, s, cond, rep, 0.002)] = (v,)
    out = {}
    for name, a, b in (('ER - empty', 'skt_er', 'skt_empty'), ('DP - ER', 'skt_dp', 'skt_er'), ('G - DP (edges)', 'skt_support', 'skt_dp'),
                       ('G - empty (total)', 'skt_support', 'skt_empty')):
        for col in ('test_auc_first', 'test_auc'):
            rows = C.pairs(R, U32, a, b, col=col)
            if len(rows) >= 10: out[f'{name} | {col}'] = intervals(rows)
    for k, v in out.items():
        I = v['intervals']
        print(f"simpleKT {k:38s} n={v['units']} mean={v['mean']:+.4f} pos={v['pos']} mixed=[{I['mixed']['ci95'][0]:+.4f},{I['mixed']['ci95'][1]:+.4f}] t=[{I['t']['ci95'][0]:+.4f},{I['t']['ci95'][1]:+.4f}] boot=[{I['boot']['ci95'][0]:+.4f},{I['boot']['ci95'][1]:+.4f}] maxU95={v['max_upper95']:+.4f} TOST3={v['tost']['0.003']['all']} TOST2={v['tost']['0.002']['all']} MDE={v['mde_t']:.4f}")
    json.dump(out, open(f'{OUT}/simplekt_r25.json', 'w'), indent=1)
    return out


# ------------------------------------------------------------------------------------------------ 4. second split
def split2():
    S2 = runs([f'{REPO}/runs_r25/split2']); ARCH, N13, REF = C.reference_runs(); L = C.ladder_runs(); R = dict(REF); R.update({k: v for k, v in L.items() if k not in R})
    out = {}
    for name, a, b in (('total (E): support_emb - empty', 'support_emb', 'empty'), ('edges (E): support_emb - dp_emb', 'support_emb', 'dp_emb')):
        for col in ('test_auc_first', 'test_auc'):
            d2, d1 = [], []
            for c in CORP:
                x, y = S2.get((c, 10, 0, a, 0)), S2.get((c, 10, 0, b, 0))
                u, w = R.get((c, 0.1, 0, a, 0, 0.002)), R.get((c, 0.1, 0, b, 0, 0.002))
                if x and y and u and w: d2.append(x[col] - y[col]); d1.append(u[0][col] - w[0][col])
            if len(d2) < 3: continue
            d2, d1 = np.array(d2), np.array(d1)
            out[f'{name} | {col}'] = dict(split2=tsumm(d2), split1=tsumm(d1), diff=tsumm(d2 - d1),
                                         sd_between_splits=float(np.sqrt(np.mean((d2 - d1) ** 2) / 2)), corr=float(np.corrcoef(d1, d2)[0, 1]))
            o = out[f'{name} | {col}']
            print(f"split2 {name:34s} {col:15s} split2 {o['split2']['mean']:+.4f} ({o['split2']['pos']}/{o['split2']['n']}) split1 {o['split1']['mean']:+.4f} diff {o['diff']['mean']:+.4f} [{o['diff']['ci'][0]:+.4f},{o['diff']['ci'][1]:+.4f}] sd_between {o['sd_between_splits']:.4f}")
    json.dump(out, open(f'{OUT}/split2_r25.json', 'w'), indent=1)
    return out


# ------------------------------------------------------------------------------------------------ 5. 100%
def curve100():
    R = {}
    for p in glob.glob(f'{REPO}/runs_r13/*__f100__*.json') + glob.glob(f'{REPO}/runs_r14/*__f100__*.json'):
        d = jl(p)
        if d.get('budget') == 'steps': R[(d['data'], d['cond'], d.get('rep', 0))] = d
    out = {}
    for col in ('test_auc_first', 'test_auc'):
        corp = collections.defaultdict(list); seeds = collections.defaultdict(list)
        for (c, cond, rep), v in R.items():
            if cond == 'support' and (c, 'empty', rep) in R:
                dd = v[col] - R[(c, 'empty', rep)][col]; corp[c].append(dd); seeds[rep].append(dd)
        cm = np.array([np.mean(v) for v in corp.values()]); t = tsumm(cm)
        t['seed_means'] = {int(k): float(np.mean(v)) for k, v in seeds.items()}; out[col] = t
        print('100%', col, round(t['mean'], 4), t['pos'], [round(x, 4) for x in t['ci']], t['seed_means'])
    json.dump(out, open(f'{OUT}/curve100_r25.json', 'w'), indent=1)


# ------------------------------------------------------------------------------------------------ 6. SESOI
def sesoi():
    D = jl(f'{REPO}/results_r19/decisions.json') if os.path.exists(f'{REPO}/results_r19/decisions.json') else None
    S21 = jl(f'{REPO}/results_r21/stats_more.json')['regret_25']
    out = {}
    if D:
        for sim in ('rasch', 'pfa'):
            r = D['regret_vs_auc'][f'{sim}|target']; sd = S21[sim]['seed_sd']
            slope = abs(r['slope']); hi = max(abs(r['lo']), abs(r['hi']))
            out[sim] = dict(slope=r['slope'], ci=[r['lo'], r['hi']], seed_sd=sd, auc_for_one_sd=sd / slope, auc_for_one_sd_at_steepest=(sd / hi) if hi else None,
                            auc_for_half_sd_at_steepest=(0.5 * sd / hi) if hi else None)
    loop = {}
    for w in ('sim_dbe', 'sim_dbe_mix', 'sim_a09'):
        d = jl(f'{REPO}/results_r23/decisions_sim_{w}.json'); rec = {}
        for pol in ('target|none', 'gain|none'):
            cells = collections.defaultdict(list)
            for r in d['models'].values():
                if pol in r: cells[(r['frac'], r['sub'])].append((r['test_auc_first'], r[pol]['gain']))
            X, Y = [], []
            for v in cells.values():
                a = np.array(v); X += list(a[:, 0] - a[:, 0].mean()); Y += list(a[:, 1] - a[:, 1].mean())
            X, Y = np.array(X), np.array(Y); b = float((X * Y).sum() / (X * X).sum()); res = Y - b * X
            se = float(np.sqrt((res ** 2).sum() / (len(X) - 1 - len(cells)) / (X * X).sum()))
            rec[pol] = dict(slope_per_auc=b, se=se, ci=[b - 1.96 * se, b + 1.96 * se], net_kc_per_0003=0.003 * b,
                            auc_for_01kc=(0.1 / b) if b > 0 else None, auc_for_01kc_at_upper=(0.1 / (b + 1.96 * se)) if b + 1.96 * se > 0 else None)
        loop[w] = rec
    out['closed_loop'] = loop
    json.dump(out, open(f'{OUT}/sesoi_r25.json', 'w'), indent=1); print(json.dumps(out, indent=1)[:3000])


def repro():
    """Reruns of archived conditions (runs_r25/repro) against the archived run files with the same tag."""
    out = {}
    for p in sorted(glob.glob(f'{REPO}/runs_r25/repro/*.json')):
        j = jl(p); tag = os.path.basename(p)
        arch = [q for q in glob.glob(f'{REPO}/runs_r*/{tag}') + glob.glob(f'{REPO}/runs_r*/*/{tag}') if '/runs_r25/' not in q]
        if not arch: out[tag] = None; continue
        a = jl(sorted(arch)[0])
        out[tag] = dict(archive=os.path.relpath(sorted(arch)[0], REPO), diff_auc=j['test_auc'] - a['test_auc'], diff_auc_first=j['test_auc_first'] - a['test_auc_first'])
        print(tag, out[tag])
    json.dump(out, open(f'{OUT}/repro_r25.json', 'w'), indent=1)


if __name__ == '__main__':
    what = sys.argv[1:] or ['pc', 'junyi', 'skt', 'split2', 'c100', 'sesoi', 'repro']
    for w in what:
        {'pc': positive_control, 'junyi': junyi_map, 'skt': simplekt, 'split2': split2, 'c100': curve100, 'sesoi': sesoi, 'repro': repro}[w]()
