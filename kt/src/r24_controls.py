"""Release 10.0.0: runs of the seventh UMUAI version (fourth revision).

Same data pipeline, subsamples, graphs, update budget (at most 2,000 updates, validation every 25, patience 8), training
loop and evaluation as r14_controls.py (CPU, one thread, NT=1); every condition of r13/r14_controls.py is available and
reproduces its archived run. Added:

  --es_first        early stopping and model selection on the validation AUC of first attempts at a KC instead of the
                    validation AUC of all predictions (reviewer minor comment 2); tag suffix __esfirst
  --save            also writes the selected weights (<tag>.pt), for the gain rule on the real corpora (r24_gain_real.py)
  cond battn        entry point (B) alone: the support graph in the attention bias of Eq. (4), the empty graph in the
                    embedding refinement; beta_pre and beta_suc trained at the common learning rate (0.002)
  cond battn_lr10   as battn, with beta_pre and beta_suc in their own parameter group at ten times the learning rate (0.02)
                    (reviewer minor comment 4)
The json records the initial and final beta_pre and beta_suc for the probe conditions.
Output: <out>/<tag>.json, <tag>_pred.npz (and <tag>.pt with --save)
"""
import sys, os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_controls
from r5_controls import FKGKT3, load, transition_support, rewire, ece
from r6_controls import erdos_renyi
from r9_controls import neighbour_sets
import r13_controls as R13
import r14_controls as R14
from train import seqs, batches
torch.set_num_threads(int(os.environ.get('NT', '1')))
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); GR = f'{ROOT}/graphs_r5'; os.makedirs(GR, exist_ok=True)


def build(a, K, graph, sup, er):
    if a.cond in ('battn', 'battn_lr10'):
        m = FKGKT3(K, graph['empty'], recency=False)
        S = torch.zeros_like(m.S); S[:K, :K] = torch.tensor(sup)
        with torch.no_grad(): m.S.copy_(S)
        return m, sup, 'probe_B'
    if a.cond in ('map_emb',):
        A = R14.junyi_map(R14.kc_names(a._df, K)); m = FKGKT3(K, A, recency=False)
        with torch.no_grad(): m.S.zero_()
        return m, A, 'probe'
    return R13.build(a, K, graph, sup, er)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data'); ap.add_argument('--frac', type=float, default=0.1); ap.add_argument('--sub', type=int, default=0)
    ap.add_argument('--cond'); ap.add_argument('--rep', type=int, default=0); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--max_steps', type=int, default=2000); ap.add_argument('--eval_every', type=int, default=25); ap.add_argument('--patience_evals', type=int, default=8)
    ap.add_argument('--bs', type=int, default=128); ap.add_argument('--out', default=f'{ROOT}/runs_r24')
    ap.add_argument('--es_first', action='store_true'); ap.add_argument('--save', action='store_true')
    a = ap.parse_args(argv); seed = a.sub + 100 * a.rep; os.makedirs(a.out, exist_ok=True)
    tag = (f"{a.data}__f{int(round(a.frac*100))}__s{a.sub}__{a.cond}" + (f"__rep{a.rep}" if a.rep else '')
           + ('' if abs(a.lr - 2e-3) < 1e-12 else f"__lr{a.lr:g}") + "__steps" + ('__esfirst' if a.es_first else ''))
    if os.path.exists(f'{a.out}/{tag}.json'): print('skip', tag); return
    df = load(a.data, a.frac, a.sub); a._df = df; K = int(df.kc.max()) + 1; tr = df[df.split == 'train']
    gpath = f'{GR}/{a.data}__f{int(round(a.frac*100))}__s{a.sub}.npz'
    if os.path.exists(gpath):
        g = np.load(gpath); sup = g['support']; rw = g['rewired']
    else:
        mu = transition_support(tr, K); sup = (mu > 0).astype(np.float32)
        rw, _ = rewire(sup, seed=1000 + a.sub); rw = rw.astype(np.float32)
        np.savez_compressed(gpath, support=sup, rewired=rw)
    er = erdos_renyi(K, int(sup.sum()), seed=2000 + a.sub)
    Z0 = np.zeros((K, K), np.float32); U = np.ones((K, K), np.float32); np.fill_diagonal(U, 0)
    graph = {'empty': Z0, 'uniform': U, 'er': er, 'support': sup, 'rewired': rw, 'dp': rw}
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m, A, family = build(a, K, graph, sup, er)
    bs = a.bs
    tq, trr, _ = seqs(df, K, 'train'); vq, vr, _ = seqs(df, K, 'valid'); sq, sr, _ = seqs(df, K, 'test')
    beta = [n for n, p in m.named_parameters() if n in ('bpre', 'bsuc')]
    if a.cond == 'battn_lr10':
        g1 = [p for n, p in m.named_parameters() if p.requires_grad and n not in beta]
        g2 = [p for n, p in m.named_parameters() if p.requires_grad and n in beta]
        opt = torch.optim.Adam([{'params': g1, 'lr': a.lr}, {'params': g2, 'lr': 10 * a.lr}])
    else:
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=a.lr)
    beta0 = {n: float(getattr(m, n).detach()) for n in beta}
    best = -1; bad = 0; t0 = time.time(); hist = []; hist_first = []; state = None; best_at = 0; steps = 0; stop = False
    ebs = max(bs, 32)
    def step(qa, ra, qn, y):
        m.train(); lo = m(qa, ra, qn); mk = qn < K
        loss = F.binary_cross_entropy_with_logits(lo[mk], y[mk].float())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    def check():
        nonlocal best, bad, state, best_at
        o = R13.evaluate(m, vq, vr, K, ebs, {}); va_all = roc_auc_score(o['y'], o['p'])
        nw = o['new']; va_first = roc_auc_score(o['y'][nw], o['p'][nw]); hist.append(va_all); hist_first.append(va_first)
        va = va_first if a.es_first else va_all
        if va > best + 1e-5: best = va; bad = 0; state = {k: v.detach().clone() for k, v in m.state_dict().items()}; best_at = steps
        else: bad += 1
        return bad >= a.patience_evals
    while not stop:
        for j, qa, ra, qn, y in batches(tq, trr, bs, True, rng):
            step(qa, ra, qn, y); steps += 1
            if steps % a.eval_every == 0 and check(): stop = True; break
            if steps >= a.max_steps: stop = True; break
    if state is None: check()
    hit = steps >= a.max_steps and bad < a.patience_evals
    m.load_state_dict(state)
    o = R13.evaluate(m, sq, sr, K, ebs, {'sup': neighbour_sets(sup), 'er': neighbour_sets(er)})
    P, Y, NEW = o['p'], o['y'], o['new']
    def auc(mk): return float(roc_auc_score(Y[mk], P[mk])) if len(set(Y[mk])) > 1 else None
    res = dict(tag=tag, data=a.data, frac=a.frac, sub=a.sub, rep=a.rep, seed=seed, cond=a.cond, family=family, budget='steps',
               es_first=a.es_first, K=K, device='cpu', torch=torch.__version__, batch_size=bs, lr=a.lr, maxlen=200,
               n_params=int(sum(p.numel() for p in m.parameters())), n_train_learners=int(tr.user.nunique()),
               edges=int(sup.sum()), edges_cond=int(np.asarray(A).sum()),
               beta_init=beta0, beta_final={n: float(getattr(m, n).detach()) for n in beta},
               test_auc=float(roc_auc_score(Y, P)), test_auc_first=auc(NEW),
               test_acc=float(((P > 0.5) == Y).mean()), test_rmse=float(np.sqrt(((P - Y) ** 2).mean())), test_ece=ece(P, Y),
               n_pred=int(len(Y)), n_first=int(NEW.sum()), valid_auc=float(best), steps=steps, best_step=best_at,
               hit_max=bool(hit), n_evals=len(hist), valid_hist=hist, valid_hist_first=hist_first, max_steps=a.max_steps,
               eval_every=a.eval_every, patience_evals=a.patience_evals, secs=time.time() - t0)
    np.savez_compressed(f'{a.out}/{tag}_pred.npz', p=P.astype(np.float32), y=Y.astype(np.int8), new=NEW,
                        kc=o['kc'].astype(np.int32), pos=o['pos'].astype(np.int16), uid=o['uid'].astype(np.int32))
    if a.save: torch.save(m.state_dict(), f'{a.out}/{tag}.pt')
    json.dump(res, open(f'{a.out}/{tag}.json', 'w'))
    print(tag, 'auc', round(res['test_auc'], 4), 'first', round(res['test_auc_first'] or 0, 4), 'steps', steps, 'best', best_at,
          'beta', res['beta_final'], 's', round(res['secs']), flush=True)


if __name__ == '__main__': main()
