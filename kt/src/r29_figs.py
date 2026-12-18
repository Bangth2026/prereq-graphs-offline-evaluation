"""Release 15.0.0: Figs. 3 and 5 of the revised manuscript (calibrated learning-level control; decision ladder under four judges,
anchored tracer with ten seeds and its regimes, learner-independent policies). Output: results_r29/fig3_sensitivity.png,
fig5_decision_ladder.png"""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r29'
jl = lambda p: json.load(open(p))
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
JUDGES = (('papfa_0', 'PA-PFA α = 0', 'o'), ('papfa_1', 'PA-PFA α = 1', 's'), ('papfa_6', 'PA-PFA α = 6', '^'), ('neural', 'neural judge', 'D'))


def fig5():
    D = jl(f'{OUT}/decision_junyi_r29.json'); A = D['auc_first']; R = D['papfa_1']['gain']; dg = D['anchored_diagnostics']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 4.2), gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axs[0]; F = R['families']['probe']
    ks = [k for k in F['means'] if k.split('|')[1] == 'none']
    x = np.array([A[f"{k.split('|')[0]}|{k.split('|')[2]}"] for k in ks]); y = np.array([F['means'][k] for k in ks])
    ax.plot(x, y, 'o', color='black', ms=4.5, label='probe (15 models)'); b = np.polyfit(x, y, 1); xx = np.linspace(x.min(), x.max(), 10); ax.plot(xx, np.polyval(b, xx), color='black', lw=0.7)
    F = R['families']['anchored']; ks = [k for k in F['means'] if k.split('|')[1] == 'none']
    xa = np.array([A[f"{k.split('|')[0]}|{k.split('|')[2]}"] for k in ks]); ya = np.array([F['means'][k] for k in ks])
    ag = np.array([dg[f"{k.split('|')[0]}|{k.split('|')[2]}"]['agree_with_reference'] for k in ks])
    sc = ax.scatter(xa, ya, c=ag, cmap='Greys', vmin=0, vmax=0.8, marker='s', s=18, edgecolors='black', linewidths=0.5, label='anchored (36 models)')
    for key, lab, ls in (('random', 'random', '-'), ('easiest', 'easiest KC', '--'), ('largest_gamma', 'largest γ', ':'), ('ref', 'PFA reference', '-.')):
        v_ = R['anchors']['reference']['none'] if key == 'ref' else R['anchors'][key]; ax.axhline(v_, color='0.5', lw=0.7, ls=ls); ax.text(0.02, v_ + 0.0015, lab, fontsize=6, color='0.35', transform=ax.get_yaxis_transform())
    cax = ax.inset_axes([0.62, 0.62, 0.04, 0.3]); cb = fig.colorbar(sc, cax=cax); cb.set_label('agreement with\nreference', fontsize=5.5); cb.ax.tick_params(labelsize=6)
    ax.set_xlabel('First-attempt AUC'); ax.set_ylabel('Gain-rule shortfall (PA-PFA, α = 1)'); ax.legend(fontsize=6, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.0))
    ax.set_title('(a) AUC and decision quality', fontsize=8, loc='left')
    ax = axs[1]
    items = [('gain', 'probe', 'Gain, probe: input map − ∅', 'input map_emb - empty'), ('gain', 'anchored', 'Gain, anchored: input map − ∅', 'input anc_map_emb - anc_empty'),
             ('gain', 'probe', 'Gain, probe: gate on map − none', 'gate map - none (control)'), ('gain', 'anchored', 'Gain, anchored: gate on map − none', 'gate map - none (control)'),
             ('target', 'probe', 'Target, probe: input map − ∅', 'input map_emb - empty'), ('target', 'anchored', 'Target, anchored: input map − ∅', 'input anc_map_emb - anc_empty'),
             ('target', 'probe', 'Target, probe: gate on map − none', 'gate map - none (control)'), ('target', 'anchored', 'Target, anchored: gate on map − none', 'gate map - none (control)'),
             ('target', 'probe', 'Target, probe: gate on map − roots', 'gate map - roots (control)'), ('target', 'anchored', 'Target, anchored: gate on map − roots', 'gate map - roots (control)')]
    for i, (rule, fam, lab, k) in enumerate(items[::-1]):
        for j, (jn, jl_, mk) in enumerate(JUDGES):
            dy = -0.27 + 0.18 * j; e = D[jn][rule]['families'][fam]['effects'][k]
            ax.plot([max(e['sd_lo'], -12), min(e['sd_hi'], 12)], [i + dy, i + dy], color='black' if jn != 'neural' else '0.5', lw=0.8)
            ax.plot(e['in_seed_sd'], i + dy, mk, color='black' if jn != 'neural' else '0.5', ms=3.4, mfc=('black' if jn != 'neural' else '0.5') if (e['sd_lo'] > 0 or e['sd_hi'] < 0) else 'white')
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[2] for x in items[::-1]], fontsize=6.3)
    ax.axvline(0, color='0.5', lw=0.6); ax.axvspan(-1, 1, color='0.94', lw=0); ax.set_xlim(-12, 12)
    ax.set_xlabel('Effect in seed SDs (negative favors the map)'); ax.set_title('(b) The map on Junyi under four judges', fontsize=8, loc='left')
    hl = [Line2D([], [], color='black' if jn != 'neural' else '0.5', marker=mk, mfc='white', ls='', label=l) for jn, l, mk in JUDGES]
    ax.legend(handles=hl, fontsize=6, frameon=False, loc='upper center', bbox_to_anchor=(0.3, -0.13), ncol=4)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig5_decision_ladder.png', dpi=300); plt.close(fig)


def fig3():
    G = jl(f'{REPO}/results_r26/graphdiag.json')['worlds']; C = jl(f'{REPO}/results_r27/cmpc2.json'); C8 = jl(f'{REPO}/results_r28/controls_r28.json'); C9 = jl(f'{OUT}/controls_r29.json')
    def contrast(w):
        for v in C['calibration'].values():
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
    pts = [(w, v, '^', '0.35') for w, v in {**C, **C8}.items() if w.startswith('junyi_c2t') and isinstance(v, dict) and 'pooled' in v]
    pts += [(w, v, 'D', 'black') for w, v in {**C, **C8}.items() if w.startswith('dbe_kt22_c2t') and isinstance(v, dict) and 'pooled' in v]
    for w, v, mk, col in pts:
        x = contrast(w); t = v['pooled']
        if x is None or t.get('lo') is None: continue
        ax.errorbar(x, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt=mk, ms=5, color=col, mfc=col if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
    for form in ('free', 'learnonly', 'gated'):
        t = C9[form]['pooled']; x = C9['bktcal'][f'dbe_kt22_bkc_{form}']['contrast']
        ax.errorbar(x, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt='*', ms=7, color='black', mfc='black' if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
        ax.annotate({'free': 'free', 'learnonly': 'learning-only', 'gated': 'gated'}[form], (x, t['mean']), xytext={'free': (-14, 9), 'learnonly': (6, -10), 'gated': (6, -9)}[form], textcoords='offset points', fontsize=6)
    ax.axhline(0, color='0.6', lw=0.6)
    hl = [Line2D([], [], marker='o', ls='', color='black', mfc='white', label='simulated world'),
          Line2D([], [], marker='^', ls='', color='0.35', mfc='white', label='Junyi, answer-level (calibrated)'),
          Line2D([], [], marker='D', ls='', color='black', mfc='white', label='DBE-KT22, answer-level (calibrated)'),
          Line2D([], [], marker='*', ls='', color='black', mfc='white', ms=7, label='DBE-KT22, learning-level (calibrated)')]
    ax.legend(handles=hl, fontsize=5.6, frameon=False, loc='lower right')
    ax.set_xlabel('Out-of-order contrast'); ax.set_ylabel('Edge term, pooled first-attempt AUC'); ax.set_title('(a) Level of the edge term', fontsize=8, loc='left')
    ax = axs[1]
    P = {'Junyi, answer, matched − 0': C8['paired']['Junyi calibrated, match - 0'], 'Junyi, answer, strong − 0': C8['paired']['Junyi calibrated, strong - 0'],
         'DBE, answer, matched − 0': C8['paired']['DBE calibrated, match - 0'], 'DBE, answer, strong − 0': C8['paired']['DBE calibrated, strong - 0'],
         'DBE, learning-only − free': C9['paired']['learnonly - free'], 'DBE, gated − free': C9['paired']['gated - free']}
    items = list(P.items())
    for i, (k, v) in enumerate(items[::-1]):
        for dy, key, col in ((0.12, 'pooled', 'black'), (-0.12, 'within_kc', '0.55')):
            t = v[key]
            if t.get('lo') is None: continue
            ax.plot([max(t['lo'], -0.02), min(t['hi'], 0.02)], [i + dy, i + dy], color=col, lw=0.9); ax.plot(t['mean'], i + dy, 'o', color=col, ms=4, mfc=col if t['lo'] > 0 or t['hi'] < 0 else 'white')
    ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items[::-1]], fontsize=6.2); ax.axvline(0, color='0.5', lw=0.6); ax.set_xlim(-0.02, 0.02)
    ax.legend(handles=[Line2D([], [], color='black', marker='o', label='pooled'), Line2D([], [], color='0.55', marker='o', label='within KC')], fontsize=6, frameon=False, loc='lower right')
    ax.set_xlabel('Paired change of the edge term'); ax.set_title('(b) Response to planted effects', fontsize=8, loc='left')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig3_sensitivity.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    for f in (sys.argv[1:] or ('fig3', 'fig5')): globals()[f]()
