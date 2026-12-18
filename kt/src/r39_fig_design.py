"""Figure: minimum detectable effect against seeds per arm (r39_design.py output)."""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.environ.get('KT_ROOT', '.') + '/results_r39'
D = json.load(open(f'{R}/design.json'))
S = [3, 10, 30, 100]; C = {400: '#257de0', 6400: '#f47230'}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, dpi=300)
for ax, kind, ttl in zip(axs, ('input', 'gate'), ('(a) Graph as model input:\ntwo separately trained models', '(b) Graph as gate:\ntwo choice rules on the same models')):
    V = [v for k, v in D.items() if f'|{kind} ' in k and 'random' not in k]
    eff = np.median([abs(v['in_seed_sd']) for v in V])
    for N, col in C.items():
        M = np.array([[v['mde'][f'{N}|{s}'] / v['sd_unit'] for s in S] for v in V])
        med, lo, hi = np.median(M, 0), np.percentile(M, 25, 0), np.percentile(M, 75, 0)
        ax.fill_between(S, lo, hi, color=col, alpha=.15, lw=0)
        ax.plot(S, med, color=col, lw=2, marker='o', ms=4, label=f'{N:,} test students')
    ax.axhline(eff, color='#666666', lw=1, ls='--')
    ax.text(100, eff * 1.08, f'median true effect {eff:.2f}', ha='right', va='bottom', fontsize=7, color='#191919')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks(S); ax.set_xticklabels(S)
    ax.set_xlabel('Training seeds per model', fontsize=8); ax.set_title(ttl, fontsize=8, loc='left')
    ax.tick_params(labelsize=7); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
    ax.grid(axis='y', color='#e5e5e5', lw=.5); ax.text(0.02, 0.02, f'{len(V)} contrasts, 3 simulated worlds', transform=ax.transAxes, fontsize=6.5, color='#666666')
axs[0].set_ylabel('Minimum detectable effect\n(seed SDs, perfect judge)', fontsize=8)
axs[0].legend(fontsize=7, frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig(f'{R}/fig_design.png'); print('saved')
