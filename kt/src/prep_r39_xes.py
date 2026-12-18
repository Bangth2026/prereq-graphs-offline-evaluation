"""Release 39.0.0 (pre-submission review, minor point on multi-KC questions): XES3G5M with every answer to a multi-KC
question duplicated once for each of its KCs, against the first-KC rule of the replication (prep_r14.xes3g5m).
Reads the pyKT CSV release of XES3G5M (kc_level/train_valid_sequences.csv and test.csv; the same sequences as the
Hugging Face copy read by prep_r14.py). 'first' rebuilds data/xes3g5m.parquet with the rules of prep_r14.py (check: Table 1,
1,160,983 interactions after the 200-interaction cap, 775 KCs); 'dup' keeps every KC row of an answered question (is_repeat 0
and 1), for the same learners, and writes data/xes3g5md.parquet. Usage: python prep_r39_xes.py first ; python prep_r39_xes.py dup"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import prep
X = f'{prep.R}/xes3g5m/XES3G5M/kc_level'
arr = lambda s: np.array([int(v) for v in str(s).split(',')])


def rows(dup):
    d = pd.concat([pd.read_csv(f'{X}/train_valid_sequences.csv'), pd.read_csv(f'{X}/test.csv')]); out = []
    for uid, cs, rs, ts, sm, rp in zip(d.uid, d.concepts, d.responses, d.timestamps, d.selectmasks, d.is_repeat):
        cs, rs, ts, rp = map(arr, (cs, rs, ts, rp)); sm = np.ones(len(cs), int) if pd.isna(sm) else arr(sm)   # test.csv: full sequences, no mask
        k = (sm == 1) & (cs >= 0) & (rs >= 0) & ((rp == 0) | dup)
        out.append(pd.DataFrame({'user': uid, 'kc': cs[k], 'correct': rs[k], 't': ts[k], 'i': np.arange(len(cs))[k]}))
    d = pd.concat(out).drop_duplicates(['user', 't', 'kc', 'correct'])
    return d.sort_values(['user', 't', 'i'], kind='stable').assign(order=lambda x: np.arange(len(x)))


if sys.argv[1] == 'first':
    m = prep.finish(rows(False)[['user', 'kc', 'correct', 'order']], 'xes3g5m')
    c = pd.read_parquet(f'{prep.O}/xes3g5m.parquet').sort_values(['user', 'order'], kind='stable').groupby('user').head(200)
    print('after cap', len(c), c.kc.nunique())
else:
    keep = set(pd.read_parquet(f'{prep.O}/xes3g5m.parquet').user.astype(str).unique())
    d = rows(True); d = d[d.user.astype(str).isin(keep)]
    m = prep.finish(d[['user', 'kc', 'correct', 'order']], 'xes3g5md')
    c = pd.read_parquet(f'{prep.O}/xes3g5md.parquet').sort_values(['user', 'order'], kind='stable').groupby('user').head(200)
    print('after cap', len(c), c.kc.nunique())
