"""Release 13.0.0: Figs. 3, 4 and 5 of the revised manuscript.
Fig. 3  sensitivity: (a) edge term of the true graph against the out-of-order contrast for the simulated worlds and every
        corpus-matched control; (b) paired change of the edge term from alpha = 0, pooled and within KC.
Fig. 4  AUC effects against three AUC translations of one seed SD (across sizes, fixed size, noise injection).
Fig. 5  decisions on Junyi: (a) decision quality against first-attempt AUC for the 15 decision models and under noise
        injection; (b) the decision ladder in seed SDs.
Inputs: results_r26/*.json, results_r27/cmpc2.json, decision_ladder_junyi.json, withinkc_cf.json. Output: results_r27/fig*.png"""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O26 = f'{REPO}/results_r26'; OUT = f'{REPO}/results_r27'
jl = lambda p: json.load(open(p))
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})


def fig5():
    D = jl(f'{OUT}/decision_ladder_junyi.json'); A = D['auc_first']; R = D['alpha_1']['all']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.8), gridspec_kw={'width_ratios': [1, 1.35]})
    ax = axs[0]
    for rule, mk, col in (('gain', 'o', 'black'), ('target', 's', '0.55')):
        x = []; y = []
        for c in D['conds']:
            for r in range(3): x.append(A[f'{c}|{r}']); y.append(R[rule]['means'][f'{c}|none|{r}'])
        x = np.array(x); y = np.array(y); ax.plot(x, y, mk, color=col, mfc='white' if rule == 'target' else col, ms=4.5)
        b = R[rule]['fixed_size_slope']['b']; xx = np.linspace(x.min(), x.max(), 2); ax.plot(xx, y.mean() + b * (xx - x.mean()), color=col, lw=0.9)
        ax.annotate(f"{rule}: slope {b:.2f}", (xx[-1], y.mean() + b * (xx[-1] - x.mean())), xytext=(-95, 30) if rule == 'gain' else (-150, 2), textcoords='offset points', fontsize=6.5, color=col)
    N = R['noise_injection_target']['levels']; xs = [v['auc'] for v in N.values()]; ys = [v['regret'] for v in N.values()]
    ax.plot(xs, ys, 'x--', color='0.3', ms=4, lw=0.7); ax.annotate(f"target, noise: slope {R['noise_injection_target']['slope']:.2f}", (xs[-1], ys[-1]), xytext=(2, 8), textcoords='offset points', fontsize=6.5)
    ax.set_xlabel('First-attempt AUC'); ax.set_ylabel('Mean shortfall / regret (PA-PFA, α = 1)'); ax.set_title('(a) AUC and decision quality', fontsize=8, loc='left')
    ax = axs[1]
    items = [('Input map − ∅', 'input map_emb - empty'), ('Input edges map − DP(map)', 'edges map - DP(map)'), ('Input G − ∅', 'input support_emb - empty'),
             ('Input edges G − DP(G)', 'edges G - DP(G)'), ('Gate map − none', 'gate map - none (control)'), ('Gate map − DP(map)', 'gate map - dp (control)'),
             ('Gate map − random', 'gate map - rand (control)'), ('Gate map − easy', 'gate map - easy (control)')]
    cols = {('gain', '0'): ('black', 'o', -0.27), ('gain', '1'): ('black', 's', -0.18), ('gain', '6'): ('black', '^', -0.09),
            ('target', '0'): ('0.55', 'o', 0.09), ('target', '1'): ('0.55', 's', 0.18), ('target', '6'): ('0.55', '^', 0.27)}
    for i, (lab, k) in enumerate(items[::-1]):
        for (rule, a), (col, mk, dy) in cols.items():
            e = D[f'alpha_{a}']['all'][rule]['effects'][k]; sd = D[f'alpha_{a}']['all'][rule]['seed_sd']
            m, lo, hi = e['mean'] / sd, e['lo'] / sd, e['hi'] / sd
            ax.plot([lo, hi], [i + dy, i + dy], color=col, lw=0.8); ax.plot(m, i + dy, mk, color=col, ms=3.6, mfc=col if (lo > 0 or hi < 0) else 'white')
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items[::-1]], fontsize=6.8)
    ax.axvline(0, color='0.5', lw=0.6); ax.axvspan(-1, 1, color='0.94', lw=0)
    ax.set_xlabel('Effect in seed SDs (negative favors the first policy)'); ax.set_title('(b) Decision ladder', fontsize=8, loc='left')
    hl = [Line2D([], [], color='black', marker='o', ls='', label='gain rule'), Line2D([], [], color='0.55', marker='o', ls='', label='target rule'),
          Line2D([], [], color='k', marker='o', mfc='white', ls='', label='α = 0'), Line2D([], [], color='k', marker='s', mfc='white', ls='', label='α = 1'),
          Line2D([], [], color='k', marker='^', mfc='white', ls='', label='α = 6')]
    ax.legend(handles=hl, fontsize=6, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=5)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig5_decision_ladder.png', dpi=300); plt.close(fig)


def fig4():
    G = jl(f'{O26}/graphdiag.json')['worlds']; cf = jl(f'{O26}/crossfit.json'); D = jl(f'{OUT}/decision_ladder_junyi.json')
    rows = [('Probe, G − ∅, 10%, ten corpora', 0.0043, 0.0016, 0.0070), ('Probe, edges G − DP(G), ten corpora', 0.0006, -0.0015, 0.0030),
            ('simpleKT-E, G − ∅', 0.0020, -0.0010, 0.0042), ('simpleKT-E, edges', -0.0003, -0.0028, 0.0018),
            ('Probe, G − ∅, 100% (three seeds)', 0.0007, -0.0005, 0.0018), ('Held out, G − ∅ (90% interval)', 0.0025, 0.0018, 0.0030)]
    for key, nm in (('G - empty | test_auc_first', 'Junyi G − ∅, cross-fitted'), ('map - DP(map) | test_auc_first', 'Junyi map − DP(map), cross-fitted'), ('G - DP(G) | test_auc_first', 'Junyi G − DP(G), cross-fitted')):
        r = cf.get(key)
        if r and r.get('fold_t'): rows.append((nm, r['fold_t']['mean'], r['fold_t']['lo'], r['fold_t']['hi']))
    for w, nm in (('sim_dbe', 'True edges, sim-DBE'), ('sim_dbe_mix', 'True edges, sim-DBE-mix'), ('sim_dbe_mix_soft', 'True edges, sim-DBE-mix-soft'), ('sim_pfa_mix', 'True edges, sim-PFA-mix')):
        r = G[w]; rows.append((nm, r['edge'], r['ci'][0], r['ci'][1]))
    if os.path.exists(f'{OUT}/anchored.json'):
        T = jl(f'{OUT}/anchored.json')['terms']
        for k, nm in (('map - DP(map)', 'Anchored tracer, Junyi map − DP(map)'), ('G - DP(G)', 'Anchored tracer, Junyi G − DP(G)')):
            t = T[k]['anchored']['pooled']; rows.append((nm, t['mean'], t['lo'], t['hi']))
    tr = [('across sizes (Rasch, target)', 0.023, '--'), ('fixed size (PA-PFA, gain)', D['alpha_1']['all']['gain']['fixed_size_slope']['delta_dec'], '-'),
          ('fixed size (PA-PFA, target)', D['alpha_1']['all']['target']['fixed_size_slope']['delta_dec'], '-.'),
          ('noise (PA-PFA, target)', D['alpha_1']['all']['noise_injection_target']['delta_dec'], ':')]
    fig, ax = plt.subplots(figsize=(6.6, 0.26 * len(rows) + 1.2))
    for i, (nm, m, lo, hi) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color='black', lw=1); ax.plot(m, i, 'o', color='black', mfc='black' if lo > 0 else 'white', ms=4.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7)
    for j, (nm, v, ls) in enumerate(tr):
        ax.axvline(v, color='black', ls=ls, lw=0.9, label=f'{v:.4f}: {nm}')
    ax.axvline(0, color='0.5', lw=0.6)
    ax.set_xlim(-0.006, 0.038); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.legend(fontsize=6.3, frameon=True, facecolor='white', edgecolor='none', framealpha=1, loc='lower right', title='AUC worth one seed SD', title_fontsize=6.5)
    ax.set_xlabel('Difference in first-attempt AUC (95% interval)')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig4_auc_translation.png', dpi=300); plt.close(fig)


def fig3():
    G = jl(f'{O26}/graphdiag.json')['worlds']; C = jl(f'{OUT}/cmpc2.json'); cf = jl(f'{OUT}/withinkc_cf.json')
    cal = C['calibration']
    def contrast(w):
        for k, v in cal.items():
            if w in v: return v[w]['contrast']
        return None
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axs[0]
    lab = {'sim_dbe': 'sim-DBE', 'sim_dbe_mix': 'sim-DBE-mix', 'sim_dbe_mix_soft': 'mix-soft', 'sim_pfa_mix': 'sim-PFA-mix', 'sim_rnd_mix': 'RND', 'sim_rndloc_mix': 'RNDloc', 'sim_a09': 'sim-A09'}
    for w, r in G.items():
        if r.get('edge') is None or w.startswith('junyi'): continue
        x = r['contrast']; y = r['edge']; lo, hi = r['ci']
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt='o', ms=5, color='black', mfc='black' if lo > 0 else 'white', capsize=2, lw=0.8)
        ax.annotate(lab.get(w, w), (x, y), xytext=(4, 2), textcoords='offset points', fontsize=6)
    sty = {'junyi_cmpc': ('s', '0.35'), 'junyi_c2t': ('^', '0.35'), 'dbe_kt22_c2t': ('D', 'black'), 'dbe_kt22_c2l': ('v', 'black')}
    real = cal['cmpc1_junyi']['real']['contrast']
    for w, v in C.items():
        if w in ('paired', 'calibration') or 'pooled' not in v or v['pooled'].get('lo') is None: continue
        pre = [k for k in sty if w.startswith(k)][0]; mk, col = sty[pre]; x = contrast(w)
        if x is None: continue
        t = v['pooled']; ax.errorbar(x, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt=mk, ms=5, color=col, mfc=col if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
    ax.axhline(0, color='0.6', lw=0.6)
    hl = [Line2D([], [], marker='o', ls='', color='black', mfc='white', label='simulated world'),
          Line2D([], [], marker='s', ls='', color='0.35', mfc='white', label='Junyi CMPC, uncalibrated (linear)'),
          Line2D([], [], marker='^', ls='', color='0.35', mfc='white', label='Junyi CMPC, calibrated (threshold)'),
          Line2D([], [], marker='D', ls='', color='black', mfc='white', label='DBE-KT22 CMPC, calibrated (threshold)')]
    ax.legend(handles=hl, fontsize=5.8, frameon=False, loc='lower right')
    ax.set_xlabel('Out-of-order contrast'); ax.set_ylabel('Edge term, pooled first-attempt AUC'); ax.set_title('(a) Level of the edge term', fontsize=8, loc='left')
    ax = axs[1]; P = C['paired']; items = list(P.items())
    for i, (k, v) in enumerate(items[::-1]):
        for dy, key, col in ((0.12, 'pooled', 'black'), (-0.12, 'within_kc', '0.55')):
            t = v[key]
            if t.get('lo') is None: continue
            ax.plot([t['lo'], t['hi']], [i + dy, i + dy], color=col, lw=0.9); ax.plot(t['mean'], i + dy, 'o', color=col, ms=4, mfc=col if t['lo'] > 0 or t['hi'] < 0 else 'white')
    nm = {'junyi CMPC-1 a6 - a0': 'Junyi, uncalibrated, α 6 − 0', 'junyi CMPC-1 a2.27 - a0': 'Junyi, uncalibrated, α 2.27 − 0', 'junyi CMPC-2 strong - a0': 'Junyi, calibrated, strong − 0', 'DBE CMPC-2 strong - a0': 'DBE-KT22, calibrated, strong − 0'}
    ax.set_yticks(range(len(items))); ax.set_yticklabels([nm.get(k, k) for k, _ in items[::-1]], fontsize=6.3); ax.axvline(0, color='0.5', lw=0.6)
    ax.legend(handles=[Line2D([], [], color='black', marker='o', label='pooled'), Line2D([], [], color='0.55', marker='o', label='within KC')], fontsize=6, frameon=False, loc='upper right')
    ax.set_xlabel('Paired change of the edge term'); ax.set_title('(b) Response to planted effects', fontsize=8, loc='left')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig3_sensitivity.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    for f in (sys.argv[1:] or ('fig3', 'fig4', 'fig5')): globals()[f]()
