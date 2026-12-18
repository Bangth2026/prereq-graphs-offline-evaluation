"""Release 15.0.0 (reviewer report on V3, N3.3): a NEURAL judge for the Junyi decision ladder, trained on learners disjoint
from every decision model. The decision models use subsample 0 of 25% of the training learners; the judge is the
empty-graph probe trained on the OTHER 75% of the training learners (same validation and test learners), with --save.
Called as r24_controls.py with --frac 0.75 meaning "the complement of subsample 0 at 25%".
Usage: python r29_judge_train.py --data junyi --frac 0.75 --sub 0 --cond empty --save --out runs_r29/judge"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_controls
_load = r5_controls.load


def load(name, frac, sub):
    if abs(frac - 0.75) > 1e-9: return _load(name, frac, sub)
    full = _load(name, 1.0, 0); s25 = _load(name, 0.25, sub)
    keep = set(s25.loc[s25.split == 'train', 'user'])
    return full[(full.split != 'train') | ~full.user.isin(keep)].reset_index(drop=True)


r5_controls.load = load
import r24_controls as R24
R24.load = load
if __name__ == '__main__':
    R24.main()
