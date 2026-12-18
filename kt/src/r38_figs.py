"""Release 38.0.0 (C&E R1): Figs. 2 to 4 of the article redrawn from archived outputs, no new analysis.
Fig. 2: points of panel (a) numbered, key and legend placed outside the data region (minor comment on overlap).
Figs. 3 and 4: Okabe-Ito colours with distinct marker shapes (colour-blind safe); filled = unadjusted 95% interval excludes
zero; a black ring marks cells that survive Benjamini-Hochberg at 5% within the analysis (results_r38/cells.csv).
Output: results_r38/fig2_sensitivity.png, fig3_junyi.png, fig4_dbe.png"""
import os, sys, json, csv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r38'; os.makedirs(OUT, exist_ok=True)
jl = lambda p: json.load(open(p))
OI = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#000000']; MK = ['o', 's', 'D', '^', 'v']
plt.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans'})
BH = {(r['analysis'], r['judge'], r['rule'], r['family'], r['contrast']): r['bh'] == 'True' for r in csv.DictReader(open(f'{OUT}/cells.csv'))}


def fig2():
    import r29_figs as F
    R31 = jl(f'{REPO}/results_r31/controls_r31.json')
    G = jl(f'{REPO}/results_r26/graphdiag.json')['worlds']; C = jl(f'{REPO}/results_r27/cmpc2.json'); C8 = jl(f'{REPO}/results_r28/controls_r28.json')
    C9 = jl(f'{REPO}/results_r29/controls_r29.json')
    for w in ('junyi_c2t_a0', 'junyi_c2t_a0p64', 'junyi_c2t_a2p13'): C8[w]['pooled'] = R31[w]['edge']['pooled']
    C8['paired']['Junyi calibrated, match - 0'] = R31['junyi_paired']['junyi_c2t_a0p64 - a0']; C8['paired']['Junyi calibrated, strong - 0'] = R31['junyi_paired']['junyi_c2t_a2p13 - a0']

    def contrast(w):
        for v in C['calibration'].values():
            if w in v: return v[w]['contrast']
        for k in ('cmpc2_junyi_threshold', 'cmpc2_dbe_kt22_threshold'):
            j = jl(f'{REPO}/results_r27/{k}.json')
            if w in j: return j[w]['contrast']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.9), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axs[0]; lab = {'sim_dbe': 'sim-DBE', 'sim_dbe_mix': 'sim-DBE-mix', 'sim_dbe_mix_soft': 'sim-DBE-mix, softer gate', 'sim_pfa_mix': 'sim-PFA-mix',
                        'sim_rnd_mix': 'random graph', 'sim_rndloc_mix': 'random graph, curriculum distances', 'sim_a09': 'sim-A09'}
    key = []; n = 0
    for w, r in G.items():
        if r.get('edge') is None or w.startswith('junyi'): continue
        n += 1; x = r['contrast']; y = r['edge']; lo, hi = r['ci']
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt='o', ms=5, color='black', mfc='black' if lo > 0 else 'white', capsize=2, lw=0.8, zorder=3)
        ax.text(x + (0.007 if n % 2 else -0.007), y, str(n), ha='center', va='center', fontsize=6, color='0.25'); key.append(f'{n} {lab.get(w, w)}')
    for w, v, mk, col in [(w, v, '^', '#0072B2') for w, v in {**C, **C8}.items() if w.startswith('junyi_c2t') and isinstance(v, dict) and 'pooled' in v] + \
                         [(w, v, 'D', '#D55E00') for w, v in {**C, **C8}.items() if w.startswith('dbe_kt22_c2t') and isinstance(v, dict) and 'pooled' in v]:
        x = contrast(w); t = v['pooled']
        if x is None or t.get('lo') is None: continue
        ax.errorbar(x, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt=mk, ms=5, color=col, mfc=col if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
    for form, lt in (('free', 'a'), ('learnonly', 'b'), ('gated', 'c')):
        t = C9[form]['pooled']; x = C9['bktcal'][f'dbe_kt22_bkc_{form}']['contrast']
        ax.errorbar(x, t['mean'], yerr=[[t['mean'] - t['lo']], [t['hi'] - t['mean']]], fmt='*', ms=7, color='#009E73', mfc='#009E73' if t['lo'] > 0 else 'white', capsize=2, lw=0.8)
        ax.text(x + {'a': -0.010, 'b': 0.006, 'c': 0.006}[lt], t['mean'] + {'a': 0.0, 'b': -0.0006, 'c': 0.0}[lt], lt, fontsize=6, color='#009E73', va='center')
    ax.axhline(0, color='0.6', lw=0.6); ax.set_xlabel('Out-of-order contrast'); ax.set_ylabel('Edge term, first-attempt AUC')
    ax.set_title('(a) Level of the edge term', fontsize=8, loc='left')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    hl = [Line2D([], [], marker='o', ls='', color='black', mfc='white', label='simulated world (numbered)'),
          Line2D([], [], marker='^', ls='', color='#0072B2', mfc='white', label='Junyi, answer-level control'),
          Line2D([], [], marker='D', ls='', color='#D55E00', mfc='white', label='DBE-KT22, answer-level control'),
          Line2D([], [], marker='*', ls='', color='#009E73', mfc='white', ms=7, label='DBE-KT22, learning-level control')]
    fig.legend(handles=hl, fontsize=6, frameon=False, loc='lower left', ncol=2, bbox_to_anchor=(0.02, 0.0))
    fig.text(0.02, 0.085, 'Worlds: ' + '; '.join(key) + '.   Learning-level forms: a free, b slowed learning only, c slowed learning and graph-consistent initial mastery.',
             fontsize=5.6, wrap=True)
    ax = axs[1]
    P = {'Junyi, answer, matched − 0': C8['paired']['Junyi calibrated, match - 0'], 'Junyi, answer, strong − 0': C8['paired']['Junyi calibrated, strong - 0'],
         'DBE, answer, matched − 0': C8['paired']['DBE calibrated, match - 0'], 'DBE, answer, strong − 0': C8['paired']['DBE calibrated, strong - 0'],
         'DBE, learning-only − free': C9['paired']['learnonly - free'], 'DBE, gated − free': C9['paired']['gated - free']}
    items = list(P.items())
    for i, (k, v) in enumerate(items[::-1]):
        for dy, kk, col in ((0.12, 'pooled', 'black'), (-0.12, 'within_kc', '0.55')):
            t = v[kk]
            if t.get('lo') is None: continue
            ax.plot([max(t['lo'], -0.02), min(t['hi'], 0.02)], [i + dy, i + dy], color=col, lw=0.9)
            ax.plot(t['mean'], i + dy, 'o', color=col, ms=4, mfc=col if t['lo'] > 0 or t['hi'] < 0 else 'white')
    ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items[::-1]], fontsize=6.2); ax.axvline(0, color='0.5', lw=0.6); ax.set_xlim(-0.02, 0.02)
    ax.legend(handles=[Line2D([], [], color='black', marker='o', label='pooled'), Line2D([], [], color='0.55', marker='o', label='within KC')], fontsize=6, frameon=False,
              loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_xlabel('Paired change of the edge term'); ax.set_title('(b) Response to planted effects', fontsize=8, loc='left')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(f'{OUT}/fig2_sensitivity.png', dpi=300); plt.close(fig); print('fig2')


def forest(an, D, rows, judges, fname):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.34 * len(rows) + 1.8), sharey=True)
    for ax, rule, lab in zip(axs, ('gain', 'target'), ('(a) Gain rule: shortfall', '(b) Target rule: regret')):
        for yi, (fam, k, rlab) in enumerate(rows):
            for ji, (jn, jlab) in enumerate(judges):
                if jn not in D['judges'] or fam not in D['judges'][jn][rule]['families']: continue
                e = D['judges'][jn][rule]['families'][fam]['effects'][k]; y = len(rows) - 1 - yi + (ji - (len(judges) - 1) / 2) * 0.15
                res = e['sd_lo'] > 0 or e['sd_hi'] < 0; bh = BH.get((an, jn, rule, fam, k), False)
                ax.plot([e['sd_lo'], e['sd_hi']], [y, y], color=OI[ji], lw=1.2)
                ax.plot(e['in_seed_sd'], y, MK[ji], ms=4.5, mfc=OI[ji] if res else 'white', mec=OI[ji], mew=1.0, zorder=3)
                if bh: ax.plot(e['in_seed_sd'], y, 'o', ms=8, mfc='none', mec='black', mew=0.8, zorder=4)
        ax.axvline(0, color='#999999', lw=0.8); ax.set_title(lab, loc='left', fontsize=8); ax.set_xlabel('Effect in training-seed SDs')
        ax.grid(axis='x', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for yi in range(1, len(rows)):
            if rows[yi][0] != rows[yi - 1][0]: ax.axhline(len(rows) - yi - 0.5, color='#cccccc', lw=0.6)
    axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([r[2] for r in rows][::-1])
    h = [Line2D([], [], color=OI[i], marker=MK[i], lw=1.2, ms=4.5, label=jlab) for i, (_, jlab) in enumerate(judges)]
    h += [Line2D([], [], color='black', marker='o', ls='', ms=8, mfc='none', label='survives BH adjustment')]
    fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(fname, dpi=300); plt.close(fig); print(fname)


if __name__ == '__main__':
    fig2()
    J = [('papfa_0', 'Logistic judge, α = 0'), ('papfa_1', 'Logistic judge, α = 1'), ('papfaout_1', 'Logistic judge refitted, α = 1'),
         ('nn_empty', 'Neural judge, no graph'), ('nn_auth', 'Neural judge, map')]
    rows = [('probe', 'input auth - empty', 'Probe: map − ∅'), ('probe', 'input auth - rewired', 'Probe: map − DP(map)'),
            ('probe', 'gate auth - none (control)', 'Probe: gate on map − no gate'), ('probe', 'gate auth - roots (control)', 'Probe: gate on map − roots gate'),
            ('anchored', 'input auth - empty', 'Anchored: map − ∅'), ('anchored', 'input auth - rewired', 'Anchored: map − DP(map)'),
            ('anchored', 'gate auth - none (control)', 'Anchored: gate on map − no gate'), ('anchored', 'gate auth - roots (control)', 'Anchored: gate on map − roots gate')]
    forest('junyi_s0', jl(f'{REPO}/results_r33/ladder_junyi_s0.json'), rows, J, f'{OUT}/fig3_junyi.png')
    JD = [('papfa_0', 'Logistic judge, α = 0'), ('papfa_1', 'Logistic judge, α = 1'), ('papfaout_1', 'Logistic judge refitted, α = 1'),
          ('nn_empty', 'Neural judge, no graph'), ('nn_auth', 'Neural judge, relations')]
    rows = [('sym', 'input auth - empty', 'Probe: undirected − ∅'), ('sym', 'input auth - rewired', 'Probe: undirected − DP'),
            ('probe', 'input auth - empty', 'Probe: oriented − ∅'), ('probe', 'input auth - rewired', 'Probe: oriented − DP'),
            ('probe', 'gate auth - none (control)', 'Probe: gate − no gate'), ('probe', 'gate auth - roots (control)', 'Probe: gate − roots gate'),
            ('gkt', 'input auth - empty', 'GKT: relations − no edges'), ('gkt', 'input auth - rewired', 'GKT: relations − DP'),
            ('gkt', 'gate auth - none (control)', 'GKT: gate − no gate'), ('gkt', 'gate auth - roots (control)', 'GKT: gate − roots gate')]
    forest('dbe_kt22_s0', jl(f'{REPO}/results_r33/ladder_dbe_kt22_s0.json'), rows, JD, f'{OUT}/fig4_dbe.png')
