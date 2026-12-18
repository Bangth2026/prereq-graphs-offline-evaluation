"""Release 19.0.0 (reviewer report on V8, M9): the decision ladders of Junyi and DBE-KT22 as figures (replacing Tables 6 and 8
of V8, which move to Online Resource 6). Effects in seed SDs with 95% intervals (learners and seeds resampled, seed SD drawn
from its chi-square distribution); filled where the interval excludes zero; negative values favour the first policy.
Usage: python r33_figs.py      Output: results_r33/fig_ladder_junyi.png, results_r33/fig_ladder_dbe.png"""
import json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r33'
COL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']; MK = ['o', 's', 'D', '^', 'v']
plt.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#191919'})


def forest(D, rows, judges, fname, title):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.34 * len(rows) + 1.6), sharey=True)
    for ax, rule, lab in zip(axs, ('gain', 'target'), ('(a) Gain rule: shortfall', '(b) Target rule: regret')):
        for yi, (fam, key, rlab) in enumerate(rows):
            for ji, (jn, jlab) in enumerate(judges):
                if jn not in D['judges'] or fam not in D['judges'][jn][rule]['families']: continue
                e = D['judges'][jn][rule]['families'][fam]['effects'][key]; y = len(rows) - 1 - yi + (ji - (len(judges) - 1) / 2) * 0.15
                res = e['sd_lo'] > 0 or e['sd_hi'] < 0
                ax.plot([e['sd_lo'], e['sd_hi']], [y, y], color=COL[ji], lw=1.2, solid_capstyle='round')
                ax.plot(e['in_seed_sd'], y, MK[ji], ms=4.5, mfc=COL[ji] if res else 'white', mec=COL[ji], mew=1.0)
        ax.axvline(0, color='#999999', lw=0.8); ax.set_title(lab, loc='left', fontsize=8)
        ax.set_xlabel('Effect in seed SDs')
        ax.grid(axis='x', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for yi in range(1, len(rows)):
            if rows[yi][0] != rows[yi - 1][0]: ax.axhline(len(rows) - yi - 0.5, color='#cccccc', lw=0.6)
    axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([r[2] for r in rows][::-1])
    h = [Line2D([], [], color=COL[i], marker=MK[i], lw=1.2, ms=4.5, label=jl) for i, (_, jl) in enumerate(judges)]
    fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.90)); fig.savefig(fname, dpi=300); plt.close(fig); print('wrote', fname)


if __name__ == '__main__':
    J = [('papfa_0', 'PA-PFA, α = 0'), ('papfa_1', 'PA-PFA, α = 1'), ('papfaout_1', 'PA-PFA refitted, α = 1'),
         ('nn_empty', 'Neural judge, ∅'), ('nn_auth', 'Neural judge, map')]
    p = f'{OUT}/ladder_junyi_s0.json'
    if os.path.exists(p):
        rows = [('probe', 'input auth - empty', 'Probe: map − ∅'), ('probe', 'input auth - rewired', 'Probe: map − DP(map)'),
                ('probe', 'gate auth - none (control)', 'Probe: gate on map − no gate'), ('probe', 'gate auth - roots (control)', 'Probe: gate on map − roots gate'),
                ('anchored', 'input auth - empty', 'Anchored: map − ∅'), ('anchored', 'input auth - rewired', 'Anchored: map − DP(map)'),
                ('anchored', 'gate auth - none (control)', 'Anchored: gate on map − no gate'), ('anchored', 'gate auth - roots (control)', 'Anchored: gate on map − roots gate')]
        forest(json.load(open(p)), rows, J, f'{OUT}/fig_ladder_junyi.png', 'Junyi')
    p = f'{OUT}/ladder_dbe_kt22_s0.json'
    if os.path.exists(p):
        JD = [('papfa_0', 'PA-PFA, α = 0'), ('papfa_1', 'PA-PFA, α = 1'), ('papfaout_1', 'PA-PFA refitted, α = 1'),
              ('nn_empty', 'Neural judge, ∅'), ('nn_auth', 'Neural judge, relations')]
        rows = [('probe', 'input auth - empty', 'Probe: relations − ∅'), ('probe', 'input auth - rewired', 'Probe: relations − DP'),
                ('sym', 'input auth - empty', 'Probe: undirected − ∅'), ('sym', 'input auth - rewired', 'Probe: undirected − DP'),
                ('probe', 'gate auth - none (control)', 'Probe: gate − no gate'), ('probe', 'gate auth - roots (control)', 'Probe: gate − roots gate'),
                ('gkt', 'input auth - empty', 'GKT: relations − no edges'), ('gkt', 'input auth - rewired', 'GKT: relations − DP'),
                ('gkt', 'gate auth - none (control)', 'GKT: gate − no gate'), ('gkt', 'gate auth - roots (control)', 'GKT: gate − roots gate')]
        forest(json.load(open(p)), rows, JD, f'{OUT}/fig_ladder_dbe.png', 'DBE-KT22')
