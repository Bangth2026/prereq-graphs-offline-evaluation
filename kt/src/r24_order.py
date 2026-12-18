"""Release 10.0.0: left censoring of the Junyi out-of-order share (reviewer comment M2c).

The share of first attempts made before a prerequisite of the published map was attempted (r23_order.py) is measured in
the released log. A learner may have practised a prerequisite on the platform before the log begins, which would make
an in-order first attempt look out of order. Two subsets of learners whose logged history is more likely to be complete:
  late      learners whose first logged answer comes at least 180 days after the earliest answer in the log
            (they joined after the log began, so their earlier practice should be in it)
  root      learners whose first logged KC has no prerequisite in the map (they start at the start of the map)
The shares and proportions correct of r23_order.order_stats are reported for all learners and for each subset.
Output: results_r24/prereq_order_junyi.json
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load
import r14_controls as R14
from r23_order import order_stats
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r24'; os.makedirs(OUT, exist_ok=True)


def main():
    df = load('junyi', 1.0, 0); K = int(df.kc.max()) + 1; A = R14.junyi_map(R14.kc_names(df, K))
    first = df.sort_values(['user', 'order']).groupby('user', sort=False).head(1).set_index('user')
    t = pd.to_datetime(first.order.astype('int64'), unit='us', errors='coerce')
    if t.isna().all() or t.min().year < 2000: t = pd.to_datetime(first.order.astype('int64'), unit='ms', errors='coerce')
    t0 = t.min(); late = set(t[t >= t0 + pd.Timedelta(days=180)].index)
    root = set(first.index[(A[:, first.kc.values].sum(0) == 0)])
    out = {'log_start': str(t0), 'log_first_answer_max': str(t.max())}
    for name, keep in (('all', None), ('late', late), ('root', root)):
        d = df if keep is None else df[df.user.isin(keep)]
        out[name] = dict(learners=int(d.user.nunique()), **order_stats(d, A))
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items()}, flush=True)
    json.dump(out, open(f'{OUT}/prereq_order_junyi.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
