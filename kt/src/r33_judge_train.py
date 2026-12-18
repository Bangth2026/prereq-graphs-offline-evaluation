"""Release 19.0.0 (reviewer report on V8, M2, M6.4): neural judges trained on the training learners OUTSIDE the decision
models' subsample, now also WITH a graph and for a second Junyi subsample.
--frac 0.75: the complement of subsample --sub at 25% (Junyi); --frac 0.51: the complement of subsample --sub at 50% (DBE-KT22).
Conditions: those of r33_controls.py (hence r27, r24): empty, map_emb, map_dp_emb (Junyi); empty, expert_emb, expert_dp_emb,
sym_emb (DBE-KT22).
Usage: python r33_judge_train.py --data junyi --frac 0.75 --sub 0 --cond map_emb --save --out runs_r33/judge"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_controls
_load = r5_controls.load


def load(name, frac, sub):
    for f, base in ((0.75, 0.25), (0.51, 0.5)):
        if abs(frac - f) < 1e-9:
            full = _load(name, 1.0, 0); s = _load(name, base, sub); keep = set(s.loc[s.split == 'train', 'user'])
            return full[(full.split != 'train') | ~full.user.isin(keep)].reset_index(drop=True)
    return _load(name, frac, sub)


r5_controls.load = load
import r24_controls as R24
R24.load = load
import r33_controls  # noqa: F401  (installs the build hooks of r27 and r33)
if __name__ == '__main__':
    R24.main()
