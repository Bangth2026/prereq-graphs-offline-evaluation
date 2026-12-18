import json, sys
D = json.load(open(sys.argv[1])); keys = sys.argv[2].split(',') if len(sys.argv) > 2 else None
print(D['points'], D['learners'], 'eta', [round(x, 3) for x in D['eta_all']], [round(x, 3) for x in D['eta_out']])
print({k: round(v, 3) for k, v in D['kc_share'].items()})
for jn, R in D['judges'].items():
    for rule in ('gain', 'target'):
        print(f'{jn:12s} {rule:6s}', {k: round(v, 3) for k, v in R[rule]['anchors'].items()})
        for fam, F in R[rule]['families'].items():
            e = F['effects']
            print(f'    {fam:8s} ctrl {F["control_loss"]:.3f} sd {F["seed_sd"]:.4f} | ' + '  '.join(f'{k.replace(" (control)","").replace("input ","in ").replace("gate auth - ","g-")}: {100*v["relative"]:+.0f}% {v["in_seed_sd"]:+.1f} [{v["sd_lo"]:+.1f},{v["sd_hi"]:+.1f}]' for k, v in e.items()))
