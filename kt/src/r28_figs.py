"""Release 14.0.0: Figs. 3 and 5 of the revised manuscript (adds the learning-mediated control, alpha_match, the anchored
decision models and the roots gate). Output: results_r28/fig3_sensitivity.png, fig5_decision_ladder.png"""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r28'
jl = lambda p: json.load(open(p))
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})


def fig5():
    D = jl(f'{OUT}/decision_junyi.json'); R = D['alpha_1']['gain']['families']['probe']; A = D['auc_first']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={'width_ratios': [1, 1.45]})
    ax = axs[0]
    for fam, mk, col in (('probe', 'o', 'black'), ('anchored', 's', '0.55')):
        F = D['alpha_1']['gain']['families'][fam]; conds = D['fams'][fam]
        x = np.array([A[f'{c}|{r}'] for c in conds for r in range(3)]); y = np.array([F['means'][f'{c}|none|{r}'] for c in conds for r in range(3)])
        ax.plot(x, y, mk, color=col, ms=4.5, mfc=col if fam == 'probe' else 'white', label=f"{fam}: slope {F['translation']['slope_15']:+.1f}")
    ax.set_xlabel('First-attempt AUC'); ax.set_ylabel('Gain-rule shortfall (PA-PFA, α = 1)'); ax.legend(fontsize=6.5, frameon=False, loc='lower left')
    ax.set_title('(a) AUC and decision quality', fontsize=8, loc='left')
    ax = axs[1]
    items = [('probe', 'Probe: input map − ∅', 'input map_emb - empty'), ('probe', 'Probe: edges map − DP(map)', 'edges map_emb - map_dp_emb'),
             ('anchored', 'Anchored: input map − ∅', 'input anc_map_emb - anc_empty'), ('anchored', 'Anchored: edges map − DP(map)', 'edges anc_map_emb - anc_map_dp_emb'),
             ('probe', 'Gate on map − none', 'gate map - none (control)'), ('probe', 'Roots gate − none', 'gate roots - none (control)'),
             ('probe', 'Gate on map − roots gate', 'gate map - roots (control)'), ('probe', 'Random gate − none', 'gate rand - none (control)'),
             ('probe', 'Difficulty-matched gate − none', 'gate mid - none (control)')]
    cols = {('gain', '0'): ('black', 'o', -0.27), ('gain', '1'): ('black', 's', -0.18), ('gain', '6'): ('black', '^', -0.09),
            ('target', '0'): ('0.55', 'o', 0.09), ('target', '1'): ('0.55', 's', 0.18), ('target', '6'): ('0.55', '^', 0.27)}
    for i, (fam, lab, k) in enumerate(items[::-1]):
        for (rule, a), (col, mk, dy) in cols.items():
            e = D[f'alpha_{a}'][rule]['families'][fam]['effects'][k]
            ax.plot([e['sd_lo'], e['sd_hi']], [i + dy, i + dy], color=col, lw=0.8)
            ax.plot(e['in_seed_sd'], i + dy, mk, color=col, ms=3.6, mfc=col if (e['lo'] > 0 or e['hi'] < 0) else 'white')
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[1] for x in items[::-1]], fontsize=6.6)
    ax.axvline(0, color='0.5', lw=0.6); ax.axvspan(-1, 1, color='0.94', lw=0); ax.set_xlim(-8, 7)
    ax.set_xlabel('Effect in seed SDs (negative favors the first policy)'); ax.set_title('(b) Decision ladder on Junyi', fontsize=8, loc='left')
    hl = [Line2D([], [], color='black', marker='o', ls='', label='gain rule'), Line2D([], [], color='0.55', marker='o', ls='', label='target rule'),
          Line2D([], [], color='k', marker='o', mfc='white', ls='', label='α = 0'), Line2D([], [], color='k', marker='s', mfc='white', ls='', label='α = 1'),
          Line2D([], [], color='k', marker='^', mfc='white', ls='', label='α = 6')]
    ax.legend(handles=hl, fontsize=6, frameon=False, loc='upper center', bbox_to_anchor=(0.35, -0.14), ncol=5)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig5_decision_ladder.png', dpi=300); plt.close(fig)


def fig3():
    G = jl(f'{REPO}/results_r26/graphdiag.json')['worlds']; C = jl(f'{REPO}/results_r27/cmpc2.json'); C8 = jl(f'{OUT}/controls_r28.json')
    cal = C['calibration']; bk = C8['bktgen']
    def contrast(w):
        if w in bk: return bk[w]['contrast']
        for v in cal.values():
            if w in v: return v[w]['contrast']
        for k in ('cmpc2_junyi_threshold', 'cmpc2_dbe_kt22_threshold'):
            j = jl(f'{REPO}/results_r27/{k}.json')
            if w in j: return j[w]['contrast']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axs[0]
    lab = {'sim_dbe': 'sim-DBE', 'sim_dbe_mix': 'sim-DBE-mix', 'sim_dbe_mix_soft': 'mix-soft', 'sim_pfa_mix': 'sim-PFA-mix', 'sim_rnd_mix': 'RND', 'sim_rndloc_mix': 'RNDloc', 'sim_a09': 'sim-A09'}
    for w, r in G.items():
        if r.get('edge') is None or w.startswith('junyi'): continue
        x = r['contrast']; y = r['edge']; lo, hi = r['ci']
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt='o', ms=5, color='black', mfc='black' if lo > 0 else 'white', capsize=2, lw=0.8)
        ax.annotate(lab.get(w, w), (x, y), xytext=(4, 2), textcoords='offset points', fontsize=6)
    sty = {'junyi_cmpc': ('s', '0.35'), 'junyi_c2t': ('^', '0.35'), 'dbe_kt22_c2t': ('D', 'black'), 'dbe_kt22_bkt': ('P', 'black')}
    allw = {**{w: v for w, v in C.items() if w not in ('paired', 'calibration')}, **{w: v for w, v in C8.items() if w not in ('paired', 'bktgen')}}
    for w, v in allw.items():
        pre = [k for k in sty if w.startswith(k)]
        if not pre or v['pooled'].get('lo') is None: continue
        mk, col = sty[pre[0]]; x = contrast(w)
        if x is None: continue
        t = v['pooled']; ax.errorbar(x, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt=mk, ms=5, color=col, mfc=col if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
    ax.axhline(0, color='0.6', lw=0.6)
    hl = [Line2D([], [], marker='o', ls='', color='black', mfc='white', label='simulated world'),
          Line2D([], [], marker='s', ls='', color='0.35', mfc='white', label='Junyi CMPC, uncalibrated (linear)'),
          Line2D([], [], marker='^', ls='', color='0.35', mfc='white', label='Junyi CMPC, calibrated (threshold)'),
          Line2D([], [], marker='D', ls='', color='black', mfc='white', label='DBE-KT22 CMPC, calibrated (threshold)'),
          Line2D([], [], marker='P', ls='', color='black', mfc='white', label='DBE-KT22, learning-mediated')]
    ax.legend(handles=hl, fontsize=5.6, frameon=False, loc='lower right')
    ax.set_xlabel('Out-of-order contrast'); ax.set_ylabel('Edge term, pooled first-attempt AUC'); ax.set_title('(a) Level of the edge term', fontsize=8, loc='left')
    ax = axs[1]; P = {**{k: v for k, v in C['paired'].items() if 'CMPC-1' in k}, **C8['paired']}; items = list(P.items())
    nm = {'junyi CMPC-1 a6 - a0': 'Junyi, uncalibrated, α 6 − 0', 'junyi CMPC-1 a2.27 - a0': 'Junyi, uncalibrated, α 2.27 − 0'}
    for i, (k, v) in enumerate(items[::-1]):
        for dy, key, col in ((0.12, 'pooled', 'black'), (-0.12, 'within_kc', '0.55')):
            t = v[key]
            if t.get('lo') is None: continue
            ax.plot([max(t['lo'], -0.02), min(t['hi'], 0.02)], [i + dy, i + dy], color=col, lw=0.9); ax.plot(t['mean'], i + dy, 'o', color=col, ms=4, mfc=col if t['lo'] > 0 or t['hi'] < 0 else 'white')
    ax.set_yticks(range(len(items))); ax.set_yticklabels([nm.get(k, k) for k, _ in items[::-1]], fontsize=6.0); ax.axvline(0, color='0.5', lw=0.6); ax.set_xlim(-0.02, 0.02)
    ax.legend(handles=[Line2D([], [], color='black', marker='o', label='pooled'), Line2D([], [], color='0.55', marker='o', label='within KC')], fontsize=6, frameon=False, loc='upper right')
    ax.set_xlabel('Paired change of the edge term (clipped at ±0.02)'); ax.set_title('(b) Response to planted effects', fontsize=8, loc='left')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig3_sensitivity.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    for f in (sys.argv[1:] or ('fig3', 'fig5')): globals()[f]()
