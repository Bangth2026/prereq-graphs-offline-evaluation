"""Release 16.0.0: the neural judge of the sim_dbe_mix positive control (as r29_judge_train.py: the empty-graph probe
trained on the training learners outside subsample 0 of the 25% design).
Usage: python r30_judge_train.py --data sim_dbe_mix --frac 0.75 --sub 0 --cond empty --save --out runs_r30/judge"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r29_judge_train  # noqa: F401  (patches load for frac 0.75)
import r24_controls as R24
if __name__ == '__main__':
    R24.main()
