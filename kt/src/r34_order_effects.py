"""Release 20: causal effect of practising KC A before KC B on the first attempt at B, from ASSISTments problem sets
whose problems are presented in a random order to each student (RandomIterateSection, RandomChildOrderSection).

For each random-order problem set, each student and each skill, the first original problem of that skill is located.
For an ordered skill pair (A, B) the effect is the difference in first-attempt correctness on B between students who
met A before B and those who met A after B, *within strata of B's position* (meeting A first also pushes B later, so a
raw difference would mix the order effect with a position effect). Strata are combined with inverse-variance weights.

Usage: python r34_order_effects.py a09 <csv> ; python r34_order_effects.py a12 <slim parquet>
Writes results_r34/order_pairs_<tag>.parquet (one row per set and ordered pair) and order_firsts_<tag>.parquet
(one row per set, student and skill: position and correctness of the first problem of that skill)."""
import sys, os, itertools, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r34'; os.makedirs(OUT, exist_ok=True)
tag, path = sys.argv[1], sys.argv[2]
if tag == 'a09':
    d = pd.read_csv(path, low_memory=False, encoding='latin-1'); d['t'] = d['order_id']
else:
    d = pd.read_parquet(path); d['t'] = pd.to_datetime(d['start_time'], errors='coerce')
d = d[d['type'].astype(str).str.startswith('Random') & (d['original'] == 1) & d['skill_id'].notna()].copy()
d['skill_id'] = d['skill_id'].astype(str).str.split('_').str[0]  # multi-skill codes: first listed skill
d = d.sort_values(['sequence_id', 'user_id', 't']).drop_duplicates(['user_id', 'sequence_id', 'problem_id'])
d['pos'] = d.groupby(['sequence_id', 'user_id']).cumcount()
# keep complete-ish attempts: students who saw at least two skills of the set
F = d.groupby(['sequence_id', 'user_id', 'skill_id'], as_index=False).agg(pos=('pos', 'min'))
F = F.merge(d[['sequence_id', 'user_id', 'skill_id', 'pos', 'correct']], on=['sequence_id', 'user_id', 'skill_id', 'pos'])
F['correct'] = (F['correct'] >= 1).astype(float)
F.to_parquet(f'{OUT}/order_firsts_{tag}.parquet')
rows = []
for sid, g in F.groupby('sequence_id'):
    if g.user_id.nunique() < 60 or g.skill_id.nunique() < 2: continue
    P = g.pivot_table(index='user_id', columns='skill_id', values='pos'); C = g.pivot_table(index='user_id', columns='skill_id', values='correct')
    for a, b in itertools.permutations(P.columns, 2):
        m = P[a].notna() & P[b].notna()
        if m.sum() < 40: continue
        before = (P.loc[m, a] < P.loc[m, b]).values; y = C.loc[m, b].values; pb = P.loc[m, b].values
        num = wsum = var = 0.0; n_used = 0
        for k in np.unique(pb):
            s = pb == k; y1, y0 = y[s & before], y[s & ~before]
            if len(y1) < 2 or len(y0) < 2: continue
            wk = len(y1) * len(y0) / (len(y1) + len(y0))            # weights from counts only (no estimated variances)
            pk = (y[s].sum() + 1) / (s.sum() + 2); vk = pk * (1 - pk) * (1 / len(y1) + 1 / len(y0))
            num += wk * (y1.mean() - y0.mean()); wsum += wk; var += wk ** 2 * vk; n_used += len(y1) + len(y0)
        if wsum == 0 or n_used < 40: continue
        den = wsum ** 2 / max(var, 1e-12); num = num / wsum * den  # so that num/den is the weighted mean and den**-0.5 its SE
        raw = y[before].mean() - y[~before].mean() if before.any() and (~before).any() else np.nan
        rows.append((sid, a, b, int(m.sum()), n_used, num / den, den ** -0.5, raw, float(y.mean())))
R = pd.DataFrame(rows, columns=['set', 'a', 'b', 'n', 'n_used', 'eff', 'se', 'raw', 'p_b'])
R.to_parquet(f'{OUT}/order_pairs_{tag}.parquet')
w = 1 / R.se ** 2
print(tag, 'sets', R.set.nunique(), 'pairs', len(R), 'students', F.user_id.nunique(), 'median n', R.n.median())
print('pooled stratified effect %.4f +- %.4f ; raw %.4f ; share |z|>1.96 %.3f' % ((w * R.eff).sum() / w.sum(), 1.96 / np.sqrt(w.sum()), R.raw.mean(), (abs(R.eff / R.se) > 1.96).mean()))
