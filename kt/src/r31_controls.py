"""Release 17.0.0 (reviewer report on V6). Wrapper over r30_controls.py (true_emb / true_dp_emb and their anchored
versions) that adds a regularised anchored residual (M6): conditions 'ancreg_<cond>' train the anchored tracer of
'anc_<cond>' with the loss  BCE + LAMBDA * mean(residual logit ** 2)  over real positions, LAMBDA = 0.1, where the
residual is the probe's logit added to the fixed reference (Eq. 5). The trained weights have the layout of 'anc_<cond>'.
Usage: python r31_controls.py --data junyi --frac 0.25 --sub 0 --cond ancreg_empty --rep R --save --out runs_r31/ancreg"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch.nn.functional as TF
import r30_controls  # noqa: F401  (patches build for true_emb / true_dp_emb)
import r27_controls as R27
import r24_controls as R24
LAMBDA = 0.1; _STATE = {}
_fwd = R27.Anchored.forward


def forward(s, a, b, c):
    res = s.base(a, b, c); _STATE['res'] = res; _STATE['valid'] = c < s.K
    return res + s.offset(a, b, c)


class _F:
    def __getattr__(s, k): return getattr(TF, k)

    @staticmethod
    def binary_cross_entropy_with_logits(lo, y, *aa, **kw):
        l = TF.binary_cross_entropy_with_logits(lo, y, *aa, **kw)
        if _STATE.get('on') and 'res' in _STATE and torch.is_grad_enabled():
            r = _STATE['res'][_STATE['valid']]; l = l + LAMBDA * (r ** 2).mean()
        return l


_b = R24.build


def build(a, K, graph, sup, er):
    if a.cond.startswith('ancreg_'):
        a.cond = 'anc_' + a.cond[len('ancreg_'):]; out = _b(a, K, graph, sup, er); a.cond = 'ancreg_' + a.cond[len('anc_'):]
        R27.Anchored.forward = forward; _STATE['on'] = True; return out
    return _b(a, K, graph, sup, er)


R24.build = build; R27.build = build; R24.F = _F()
if __name__ == '__main__':
    R24.main()
