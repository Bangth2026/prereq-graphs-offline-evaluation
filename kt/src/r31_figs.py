"""Release 17.0.0: Fig. 3 with the Junyi calibrated control at ten subsamples per strength (results_r31/controls_r31.json)
in place of four. Output: results_r31/fig3_sensitivity.png"""
import os, json
import r29_figs as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_jl = F.jl


def jl(p):
    p = p.replace('results_r31/controls_r29.json', 'results_r29/controls_r29.json'); d = _jl(p)
    if p.endswith('results_r28/controls_r28.json'):
        R = _jl(f'{REPO}/results_r31/controls_r31.json')
        for w in ('junyi_c2t_a0', 'junyi_c2t_a0p64', 'junyi_c2t_a2p13'): d[w]['pooled'] = R[w]['edge']['pooled']
        d['paired']['Junyi calibrated, match - 0'] = R['junyi_paired']['junyi_c2t_a0p64 - a0']
        d['paired']['Junyi calibrated, strong - 0'] = R['junyi_paired']['junyi_c2t_a2p13 - a0']
    return d


F.jl = jl; F.OUT = f'{REPO}/results_r31'
if __name__ == '__main__':
    F.fig3()
