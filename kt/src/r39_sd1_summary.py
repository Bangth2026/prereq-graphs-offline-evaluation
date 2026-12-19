"""Release 39.0.3: summary table of Section SD.1 (decision ladders on Junyi and DBE-KT22, two subsamples each) for
Supplementary Material 1, from results_r38/cells.csv (no new runs). For the authored graph as input (against the empty
graph and against its rewiring) and as a passed gate (against no gate and against the roots-only gate), per corpus,
subsample, decision model and rule: number of offline judges, cells whose 95% interval excludes zero, cells surviving
the Benjamini-Hochberg adjustment (with signs; negative favours the graph), and whether the crediting rule credits it.
Output: results_r38/sd1_summary.csv."""
import os, pandas as pd
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt')
d = pd.read_csv(f'{ROOT}/results_r38/cells.csv')
d = d[d.analysis.isin(['junyi_s0', 'junyi_s1', 'dbe_kt22_s0', 'dbe_kt22_s1']) & (d.kind != 'truth')]
d = d[d.contrast.isin(['input auth - empty', 'input auth - rewired', 'gate auth - none (control)', 'gate auth - roots (control)'])]
sg = lambda x: f"{(x.seed_sd < 0).sum()}−/{(x.seed_sd > 0).sum()}+"
def summ(g):
    r, b = g[g.resolved], g[g.bh]
    return pd.Series({'judges': len(g), 'resolved': f"{len(r)} ({sg(r)})", 'bh': f"{len(b)} ({sg(b)})",
                      'credited': 'yes' if g.credited.any() else 'no'})
T = d.groupby(['analysis', 'family', 'rule', 'contrast'], sort=False).apply(summ).reset_index()
T.to_csv(f'{ROOT}/results_r38/sd1_summary.csv', index=False); print(T.to_string())
