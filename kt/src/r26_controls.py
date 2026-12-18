"""Release 12.0.0: cross-fitted learner splits for Junyi (reviewer report on V8, M2).

All Junyi runs of releases 9.0.0 to 11.0.0 share one hash split of learners into training, validation and test
learners. Here the learners are cross-fitted: with h = md5('cf' + learner id) mod 100 and band b = h // 20, fold f
(0..4) takes band f as test learners (20%), the first half of band (f + 1) mod 5 as validation learners (10%), and the
rest as training learners (70%), the proportions of Section 5.1. Every learner is a test learner in exactly one fold.
Within a fold, subsamples of 10% of the training learners are drawn as in r5_controls.load (seed 12345 + sub).
Graphs are rebuilt from each subsample and cached in graphs_r26_cf<f>.

Everything else (probe, entry point (E), update budget, evaluation) is r24_controls.py (conditions empty, support_emb,
dp_emb, map_emb) or r20_controls.py (map_dp_emb), unchanged.
Usage: python r26_controls.py --fold F --data junyi --frac 0.1 --sub S --cond C --out runs_r26/cf
Output: <out>/<tag>__cf<F>.json (tag of the wrapped script with the fold appended), <...>_pred.npz
"""
import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_controls

FOLD = None
if '--fold' in sys.argv:
    i = sys.argv.index('--fold'); FOLD = int(sys.argv[i + 1]); del sys.argv[i:i + 2]


def split_cf(u, f=None):
    f = FOLD if f is None else f
    h = int(hashlib.md5(('cf' + str(u)).encode()).hexdigest(), 16) % 100; b = h // 20
    if b == f: return 'test'
    if b == (f + 1) % 5 and h % 20 < 10: return 'valid'
    return 'train'


if FOLD is not None:
    r5_controls.split_of = lambda u: split_cf(u)
import r24_controls as R24
import r20_controls as R20
if FOLD is not None:
    R24.GR = f'{R24.ROOT}/graphs_r26_cf{FOLD}'; os.makedirs(R24.GR, exist_ok=True)


def _patch_dump(mod):
    _dump = mod.json.dump

    def dump(obj, f, *x, **y):
        if isinstance(obj, dict) and 'tag' in obj:
            obj['fold'] = FOLD; obj['split'] = 'crossfit'
        return _dump(obj, f, *x, **y)
    mod.json.dump = dump


if __name__ == '__main__':
    assert FOLD is not None, '--fold is required'
    cond = sys.argv[sys.argv.index('--cond') + 1]
    oi = sys.argv.index('--out'); sys.argv[oi + 1] = f'{sys.argv[oi + 1]}/cf{FOLD}'
    _patch_dump(R24)
    if cond == 'map_dp_emb': R20.main()
    else: R24.main()
