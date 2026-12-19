"""Release 39.0.4 (labels revised in 39.0.6): Fig. 5 of the manuscript, from results_r39/prereq_respect_<corpus>_s<sub>.json (r39_prereq_respect.py).
Share of no-gate offers that run ahead of the authored map's prerequisites, by decision model and input (empty graph,
map, rewired map), gain rule (top) and target rule (bottom); one marker per training seed, a bar for the seed mean, both
training subsamples; dashed line: a random choice among the unattempted KCs. Output: results_r39/fig_prereq.png"""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r39'
COL = {'empty': '#257de0', 'map': '#f47230', 'rewired': '#00b894'}
NAMES = {'empty': 'empty', 'map_emb': 'map', 'map_dp_emb': 'rewired', 'anc_empty': 'empty', 'anc_map_emb': 'map', 'anc_map_dp_emb': 'rewired',
         'expert_emb': 'map', 'expert_dp_emb': 'rewired', 'sym_emb': 'map', 'symrw_emb': 'rewired', 'gkt_empty': 'empty', 'gkt_auth': 'map', 'gkt_authdp': 'rewired'}
FAM = {'probe': 'probe', 'anchored': 'anchored', 'sym': 'probe,\nundirected', 'gkt': 'GKT,\noriented'}
FAM_DBE = {'probe': 'probe,\noriented'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharey=True)
for ax, rule in zip(axes, ('gain', 'target')):
    x0 = 0; ticks, labels, rand, grp = [], [], {}, []
    for corpus, cname in (('junyi', 'Junyi'), ('dbe_kt22', 'DBE-KT22')):
        for sub in (0, 1):
            J = json.load(open(f'{OUT}/prereq_respect_{corpus}_s{sub}.json')); rand[cname] = J['random_share']
            for fam, F in J['rules'][rule]['families'].items():
                for j, (c, v) in enumerate(F['shares'].items()):
                    nm = NAMES[c]; xx = x0 + (j - 1) * 0.26
                    ax.bar(xx, np.mean(v) * 100, 0.24, color=COL[nm], alpha=0.35, linewidth=0)
                    ax.scatter([xx] * len(v), np.array(v) * 100, s=9, color=COL[nm], zorder=3, edgecolor='white', linewidth=0.4)
                ticks.append(x0); labels.append((FAM_DBE if corpus == 'dbe_kt22' else {}).get(fam, FAM[fam])); grp.append((x0, cname, sub)); x0 += 1
            x0 += 0.25
        x0 += 0.35
    for cname, r in rand.items():
        xs = [g[0] for g in grp if g[1] == cname]
        ax.hlines(r * 100, min(xs) - 0.45, max(xs) + 0.45, colors='#555555', linestyles='--', linewidth=1)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=7); ax.set_ylim(0, 102)
    for (cname, sub) in sorted({(g[1], g[2]) for g in grp}, key=lambda z: [g[0] for g in grp if (g[1], g[2]) == z][0]):
        xs = [g[0] for g in grp if (g[1], g[2]) == (cname, sub)]
        ax.text(np.mean(xs), -27, f'{cname}, subsample {sub}', ha='center', va='top', fontsize=7.5, color='#333333')
    ax.set_title('Gain rule' if rule == 'gain' else 'Target rule (τ = 0.65)', fontsize=9); ax.grid(axis='y', color='#e5e5e5', linewidth=0.6); ax.set_axisbelow(True)
for a in axes: a.set_ylabel('Offers ahead of\nprerequisites (%)')
h = [plt.Rectangle((0, 0), 1, 1, color=COL[k], alpha=0.6) for k in COL] + [plt.Line2D([], [], color='#555555', ls='--')]
fig.legend(h, ['graph input: empty', 'map', 'rewired map', 'random choice'], loc='lower center', ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=3.2); fig.savefig(f'{OUT}/fig_prereq.png', dpi=300); print('saved')
