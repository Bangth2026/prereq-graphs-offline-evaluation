"""Release 12.0.0: analyses of the new runs (reviewer report on V8).

1. crossfit.json (M2)  Junyi cross-fitted over five folds (r26_controls.py): per fold and subsample the edge terms
   map - DP(map), G - DP(G), map - G and the totals G - empty, map - empty, first attempts and all predictions;
   the mean, a t interval over the five fold means (4 df), the between-fold and within-fold variance components
   (random-intercept model by REML, statsmodels), and the archived single-split values over 20 subsamples beside them.
2. cmpc.json (M1(a))  the corpus-matched positive control: for each strength alpha, the totals map - empty and
   DP(map) - empty and the edge term map - DP(map), t over the five subsamples; in the strongest world also the
   transition-built graph G - DP(G); with the contrasts of results_r26/cmpc_corpora.json.
3. Figures: fig3_sensitivity.png (edge term against out-of-order contrast in the seven simulated and three
   corpus-matched worlds, with the real Junyi edge terms), fig4_decision.png (every graph effect against the decision
   SESOI).
Output: results_r26/<name>.json, results_r26/<fig>.png
"""
import os, sys, json, glob, numpy as np, pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r26'; os.makedirs(OUT, exist_ok=True)
jl = lambda p: json.load(open(p))


def tint(v, level=0.95):
    v = np.asarray(v, float); n = len(v); se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.5 + level / 2, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), pos=int((v > 0).sum()), n=n, se=float(se))


def crossfit():
    R = {}
    for p in glob.glob(f'{REPO}/runs_r26/cf/cf*/*.json'):
        d = jl(p); f = int(p.split('/cf')[-1].split('/')[0]); R[(f, d['sub'], d['cond'])] = d
    terms = {'map - DP(map)': ('map_emb', 'map_dp_emb'), 'G - DP(G)': ('support_emb', 'dp_emb'), 'map - G': ('map_emb', 'support_emb'),
             'G - empty': ('support_emb', 'empty'), 'map - empty': ('map_emb', 'empty'), 'DP(map) - empty': ('map_dp_emb', 'empty'),
             'DP(G) - empty': ('dp_emb', 'empty')}
    out = {'runs': len(R)}
    import statsmodels.formula.api as smf
    for col in ('test_auc_first', 'test_auc'):
        for name, (a, b) in terms.items():
            rows = [dict(fold=f, sub=s, d=R[(f, s, a)][col] - R[(f, s, b)][col]) for (f, s, c) in R if c == a and (f, s, b) in R]
            if len(rows) < 4: continue
            df = pd.DataFrame(rows); fm = df.groupby('fold').d.mean()
            r = dict(units=len(df), folds=int(fm.size), unit_mean=float(df.d.mean()), units_pos=int((df.d > 0).sum()),
                     fold_means=fm.round(5).to_dict(), fold_t=tint(fm.values) if fm.size > 1 else None,
                     fold_t90=tint(fm.values, 0.90) if fm.size > 1 else None)
            try:
                m = smf.mixedlm('d ~ 1', df, groups=df['fold']).fit(reml=True)
                r['var_between_folds'] = float(m.cov_re.iloc[0, 0]); r['var_within'] = float(m.scale)
                r['sd_between_folds'] = float(np.sqrt(max(m.cov_re.iloc[0, 0], 0))); r['sd_within'] = float(np.sqrt(m.scale))
            except Exception as e:
                r['mixed_error'] = str(e)
            out[f'{name} | {col}'] = r
            print(col, name, round(r['unit_mean'], 4), r['units_pos'], '/', r['units'], r['fold_t'] and [round(r['fold_t']['lo'], 4), round(r['fold_t']['hi'], 4)],
                  'sd_between', round(r.get('sd_between_folds', np.nan), 4), 'sd_within', round(r.get('sd_within', np.nan), 4))
    jm = jl(f'{REPO}/results_r25/junyi_map_r25.json') if os.path.exists(f'{REPO}/results_r25/junyi_map_r25.json') else None
    out['single_split_20'] = jm
    json.dump(out, open(f'{OUT}/crossfit.json', 'w'), indent=1)
    return out


def cmpc():
    C = jl(f'{OUT}/cmpc_corpora.json'); R = {}
    for p in glob.glob(f'{REPO}/runs_r26/cmpc/*.json'):
        d = jl(p); R[(d['data'], d['sub'], d['cond'])] = d
    out = {'real': C['real'], 'alpha_match': C['alpha_match'], 'sd_theta': C['sd_theta'], 'worlds': {}}
    for w in sorted({k[0] for k in R}):
        v = dict(C.get(w, {}))
        for col, sfx in (('test_auc_first', ''), ('test_auc', ':all')):
            for name, (a, b) in {'edge': ('map_emb', 'map_dp_emb'), 'total': ('map_emb', 'empty'), 'dp_total': ('map_dp_emb', 'empty'),
                                 'G_edge': ('support_emb', 'dp_emb'), 'G_total': ('support_emb', 'empty')}.items():
                d = [R[(w, s, a)][col] - R[(w, s, b)][col] for s in range(10) if (w, s, a) in R and (w, s, b) in R]
                if len(d) >= 2: v[name + sfx] = tint(d)
        ctrl = [R[(w, s, 'empty')]['test_auc_first'] for s in range(10) if (w, s, "empty") in R]
        if ctrl: v['control_auc_first'] = float(np.mean(ctrl))
        out['worlds'][w] = v
        print(w, {k: (round(x['mean'], 4), round(x['lo'], 4), round(x['hi'], 4), x['pos'], x['n']) for k, x in v.items() if isinstance(x, dict) and 'mean' in x})
    json.dump(out, open(f'{OUT}/cmpc.json', 'w'), indent=1)
    return out


def figs():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
    G = jl(f'{OUT}/graphdiag.json')['worlds']; cm = jl(f'{OUT}/cmpc.json'); cf = jl(f'{OUT}/crossfit.json')
    # ---- Fig. 3: sensitivity
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    lab = {'sim_dbe': 'sim-DBE', 'sim_dbe_mix': 'sim-DBE-mix', 'sim_dbe_mix_soft': 'sim-DBE-mix-soft', 'sim_pfa_mix': 'sim-PFA-mix',
           'sim_rnd_mix': 'sim-RND-mix', 'sim_rndloc_mix': 'sim-RNDloc-mix', 'sim_a09': 'sim-A09'}
    off = {'sim_dbe': (-38, 8), 'sim_dbe_mix': (-58, -12), 'sim_dbe_mix_soft': (-80, 4), 'sim_pfa_mix': (5, 3), 'sim_rnd_mix': (5, -2),
           'sim_rndloc_mix': (5, -10), 'sim_a09': (5, 3), 'junyi_cmpc_a0': (5, 3), 'junyi_cmpc_a2p27': (6, -12), 'junyi_cmpc_a6': (6, -12)}
    for w, r in G.items():
        if r.get('edge') is None: continue
        cmpcw = w.startswith('junyi_cmpc'); x = r['contrast']; y = r['edge']; lo, hi = r['ci']
        mk = 's' if cmpcw else 'o'
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=mk, ms=6, color='black', mfc='black' if lo > 0 else 'white', capsize=2, lw=0.8)
        name = lab.get(w, 'CMPC α = ' + w.split('_a')[-1].replace('p', '.'))
        ax.annotate(name, (x, y), xytext=off.get(w, (4, 3)), textcoords='offset points', fontsize=6.5)
    rj = cm['real']['contrast']
    for key, nm, dx, oy in (('map - DP(map) | test_auc_first', 'Junyi map', -0.003, 6), ('G - DP(G) | test_auc_first', 'Junyi G', 0.003, -12)):
        r = cf.get(key)
        if r and r.get('fold_t'):
            t = r['fold_t']; ax.errorbar(rj + dx, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt='D', ms=5, color='0.45',
                                          mfc='0.45' if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
            ax.annotate(nm, (rj + dx, t['mean']), xytext=(-40 if dx < 0 else 5, oy), textcoords='offset points', fontsize=6.5, color='0.35')
    ax.axhline(0, color='0.6', lw=0.6); ax.axvline(rj, color='0.6', lw=0.6, ls=':')
    ax.text(rj + 0.002, 0.0108, 'real Junyi contrast', fontsize=6.5, color='0.4', va='top')
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], marker='o', ls='', color='black', mfc='white', label='simulated world (59 or 111 KCs)'),
          Line2D([], [], marker='s', ls='', color='black', mfc='white', label='corpus-matched Junyi (691 KCs)'),
          Line2D([], [], marker='D', ls='', color='0.45', label='real Junyi, cross-fitted'),
          Line2D([], [], marker='o', ls='', color='black', label='filled: interval excludes 0')]
    ax.legend(handles=hl, fontsize=6.3, frameon=False, loc='upper left')
    ax.set_xlabel('Out-of-order contrast (proportion correct, prerequisites passed − not passed)')
    ax.set_ylabel('Edge term, first-attempt AUC')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig3_sensitivity.png', dpi=300); plt.close(fig)
    # ---- Fig. 4: every graph effect against the decision SESOI
    rows = [('Probe, G − ∅, 10%, ten corpora', 0.0043, 0.0016, 0.0070),
            ('Probe, edges G − DP(G), ten corpora', 0.0006, -0.0015, 0.0030),
            ('simpleKT-E, G − ∅', 0.0020, -0.0010, 0.0042),
            ('simpleKT-E, edges', -0.0003, -0.0028, 0.0018),
            ('Probe, G − ∅, 100% (three seeds)', 0.0007, -0.0005, 0.0018),
            ('Held out, G − ∅ (90% interval)', 0.0025, 0.0018, 0.0030)]
    for key, nm in (('G - empty | test_auc_first', 'Junyi G − ∅, cross-fitted'), ('map - DP(map) | test_auc_first', 'Junyi map − DP(map), cross-fitted'), ('G - DP(G) | test_auc_first', 'Junyi G − DP(G), cross-fitted')):
        r = cf.get(key)
        if r and r.get('fold_t'): rows.append((nm, r['fold_t']['mean'], r['fold_t']['lo'], r['fold_t']['hi']))
    for w, nm in (('sim_dbe', 'True edges, sim-DBE'), ('sim_dbe_mix', 'True edges, sim-DBE-mix'), ('sim_pfa_mix', 'True edges, sim-PFA-mix')):
        r = G[w]; rows.append((nm, r['edge'], r['ci'][0], r['ci'][1]))
    for w, v in cm['worlds'].items():
        if 'edge' in v:
            nm = 'Map edges, CMPC Junyi α = 0 (no prerequisite effect)' if v.get('alpha', 0) == 0 else f"Map edges, CMPC Junyi α = {v['alpha']:g}"
            rows.append((nm, v['edge']['mean'], v['edge']['lo'], v['edge']['hi']))
    fig, ax = plt.subplots(figsize=(6.3, 0.26 * len(rows) + 0.9))
    for i, (nm, m, lo, hi) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color='black', lw=1); ax.plot(m, i, 'o', color='black', mfc='black' if lo > 0 else 'white', ms=4.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7)
    ax.axvspan(-0.003, 0.003, color='0.92', lw=0)
    ax.axvline(0, color='0.5', lw=0.6); ax.axvline(0.023, color='black', ls='--', lw=0.9); ax.axvline(0.014, color='black', ls=':', lw=0.9)
    ax.text(0.023, len(rows) - 0.4, ' δ_dec = 0.023', fontsize=7, va='bottom'); ax.text(0.014, len(rows) - 0.4, ' 0.014', fontsize=7, va='bottom', ha='left')
    ax.set_xlim(-0.006, 0.027); ax.set_ylim(-0.7, len(rows) + 0.3)
    ax.set_xlabel('Difference in first-attempt AUC (95% interval)')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig4_decision.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    for f in (sys.argv[1:] or ('crossfit', 'cmpc', 'figs')): globals()[f]()
