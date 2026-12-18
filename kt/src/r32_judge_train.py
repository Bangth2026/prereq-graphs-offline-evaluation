"""Release 18.0.0: neural judge for a decision design at fraction F, trained on the training learners outside subsample 0
of that fraction. --frac 0.51 means: the complement of subsample 0 at 50% (DBE-KT22); --frac 0.75 as r29_judge_train.py.
Usage: python r32_judge_train.py --data dbe_kt22 --frac 0.51 --sub 0 --cond empty --save --out runs_r32/judge"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_controls
_load = r5_controls.load


def load(name, frac, sub):
    if abs(frac - 0.51) > 1e-9: return _load(name, frac, sub)
    full = _load(name, 1.0, 0); s = _load(name, 0.5, sub)
    keep = set(s.loc[s.split == 'train', 'user'])
    return full[(full.split != 'train') | ~full.user.isin(keep)].reset_index(drop=True)


r5_controls.load = load
import r24_controls as R24
R24.load = load
if __name__ == '__main__':
    R24.main()
