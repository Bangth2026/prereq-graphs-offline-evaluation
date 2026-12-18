"""Release 11.0.0: Fig. 7 of the manuscript, a summary of the three main results (reviewer 1, minor comment 3).
(a) prediction: the total gain G - empty and the edge term G - DP at the embedding entry point, 10%, in the probe and in
    simpleKT-E (widest 95% interval of the three methods), and the Junyi map against its rewiring over 20 subsamples;
(b) positive control: the edge term of the true graph at 10% in the seven simulated worlds (t interval over subsamples),
    with the largest 95% upper bound of the real-data edge term;
(c) decisions: the graph's effect on the quality of next-KC choices on the real corpora, in units of one seed standard
    deviation of that quality (positive = better with the graph).
Output: results_r25/fig7_summary.png
"""
import os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = f'{ROOT}/results_r25'
INK, MUTED, BLUE, ORANGE = '#191919', '#666666', '#257de0', '#f47230'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})


def widest(v):
    I = v['intervals']; return min(I[m]['ci95'][0] for m in I), max(I[m]['ci95'][1] for m in I)


S24 = json.load(open(f'{ROOT}/results_r24/stats_r24.json'))
SK = json.load(open(f'{R}/simplekt_r25.json')); JM = json.load(open(f'{R}/junyi_map_r25.json'))
PC = json.load(open(f'{R}/positive_control_r25.json'))['worlds']; PF = json.load(open(f'{R}/pfa_sim.json'))['_summary']
fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0))

# (a)
items = [('Probe, total', S24['E total: support_emb - empty | test_auc_first'], BLUE, 'o'),
         ('Probe, edges', S24['E edges: support_emb - dp_emb | test_auc_first'], BLUE, 's'),
         ('simpleKT-E, total', SK['G - empty (total) | test_auc_first'], ORANGE, 'o'),
         ('simpleKT-E, edges', SK['G - DP (edges) | test_auc_first'], ORANGE, 's')]
a = ax[0]; a.axvspan(-0.003, 0.003, color='#e8e8e8', zorder=0); a.axvline(0, color=MUTED, lw=0.8)
for i, (lab, v, c, mk) in enumerate(items):
    lo, hi = widest(v); a.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='round'); a.plot(v['mean'], i, mk, color=c, ms=6, mec='white', mew=1)
for i, (j, mk) in enumerate(((JM['support_emb-dp_emb|test_auc_first'], 'D'), (JM['test_auc_first'], 'D')), start=len(items)):
    a.plot(j['ci'], [i, i], color=MUTED, lw=2); a.plot(j['mean'], i, mk, color=MUTED, ms=5.5, mec=MUTED, mew=1.2, mfc=MUTED if i == len(items) else 'white')
a.set_yticks(range(len(items) + 2)); a.set_yticklabels([x[0] for x in items] + ['Junyi log-built, edges', 'Junyi map, edges']); a.invert_yaxis()
a.set_xlabel('AUC difference,\nfirst attempts'); a.set_title('(a) Prediction, 10%', loc='left', fontsize=8.5, color=INK)
a.text(0.0, -0.75, 'band: ±0.003', fontsize=6.5, color=MUTED, ha='center', va='bottom')

# (b)
order = ['sim_dbe_mix_soft', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_dbe', 'sim_a09', 'sim_rnd_mix', 'sim_rndloc_mix']
nm = {'sim_dbe': 'sim-DBE', 'sim_dbe_mix': 'sim-DBE-mix', 'sim_a09': 'sim-A09', 'sim_dbe_mix_soft': 'sim-DBE-mix-soft',
      'sim_rnd_mix': 'sim-RND-mix', 'sim_rndloc_mix': 'sim-RNDloc-mix', 'sim_pfa_mix': 'sim-PFA-mix'}
a = ax[1]; a.axvline(0, color=MUTED, lw=0.8)
ub = S24['E edges: support_emb - dp_emb | test_auc_first']['max_upper95']
a.axvline(ub, color=BLUE, lw=1, ls=(0, (3, 2)))
for i, w in enumerate(order):
    r = PC[w]; res = r['ci'][0] > 0; c = INK if res else MUTED
    a.plot(r['ci'], [i, i], color=c, lw=2); a.plot(r['edge'], i, 'o' if res else 'o', color=c, mfc=c if res else 'white', ms=6, mew=1.2)
a.set_yticks(range(len(order))); a.set_yticklabels([nm[w] for w in order]); a.invert_yaxis()
a.set_xlabel('Edge term of the true graph,\nfirst attempts'); a.set_title('(b) Positive control, 10%', loc='left', fontsize=8.5, color=INK)
a.text(ub, -0.75, ' real-data upper bound', fontsize=6.5, color=BLUE, va='bottom')

# (c)
vals = [('Rasch, target', 0.0026 / 0.0071, None), ('Global pract., target', 0.0019 / 0.0081, None), ('MIRT, target', 0.0023 / 0.0058, None)]
for rule in ('target', 'gain'):
    g = PF[f'all|{rule}|graph_minus_ctrl']; sd = PF[f'all|{rule}|seed_sd_rms']
    vals.append((f'Causal PFA, {rule}', -g['mean'] / sd, (-g['hi'] / sd, -g['lo'] / sd)))
a = ax[2]; a.axvline(0, color=MUTED, lw=0.8); a.axvline(1, color=MUTED, lw=0.8, ls=(0, (3, 2)))
for i, (lab, m, ci) in enumerate(vals):
    if ci: a.plot(ci, [i, i], color=BLUE, lw=2)
    a.plot(m, i, 'o', color=BLUE, ms=6, mec='white', mew=1)
a.set_yticks(range(len(vals))); a.set_yticklabels([v[0] for v in vals]); a.invert_yaxis()
a.set_xlabel('Graph effect on quality\n(seed SDs)'); a.set_title('(c) Decisions, 25%', loc='left', fontsize=8.5, color=INK)
a.text(1, -0.75, 'one seed SD', fontsize=6.5, color=MUTED, ha='center', va='bottom')
fig.tight_layout(w_pad=0.8)
for a_ in ax: a_.set_ylim(a_.get_ylim()[0], -1.0)
fig.savefig(f'{R}/fig7_summary.png', dpi=300, bbox_inches='tight'); print('saved')
