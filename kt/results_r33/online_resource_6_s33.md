# S33.1 Sensitivity of the crediting criterion of the decision ladder

`r33_sensitivity.py`, `results_r33/sensitivity.json`. In each world and rule, every contrast of the positive control (nine per family of decision models: probe, anchored tracer, and in sim-PFA-mix GKT) in seed SDs under the truth (*z*~T~) and under each judge (*z*~J~). Calibration: *z*~J~ = *b*~0~ + *b*~1~ *z*~T~ by least squares, residual SD *s*. A judge resolves a true effect of *d* seed SDs in the right direction with probability 1 − Φ((1.96 *se*~J~ − *b*~0~ − *b*~1~ *d*)/*s*), *se*~J~ the median standard error in seed SDs; the criterion multiplies the probabilities of a logistic and the neural judge. *d*~80~: smallest *d* in [0, 20] with probability ≥ 0.8. The truth resolves an effect above 1.96 *se*~T~.

**Table S33.1a** Calibration of each judge against the truth

  -------------------------------------------------------------------------------
  World        Rule    Judge    b0     b1     Residual SD  Correlation  se    d80
  -----------  ------  -------  -----  -----  -----------  -----------  ----  ---
  sim_pfa_mix  gain    papfa_0  +0.13  +0.70  0.74         +0.98        0.82  3.0

  sim_pfa_mix  gain    papfa_1  -0.01  +0.50  0.52         +0.98        0.77  3.9

  sim_pfa_mix  gain    neural   +0.05  +0.73  0.46         +0.99        0.83  2.7

  sim_pfa_mix  target  papfa_0  +1.78  +0.96  3.98         +0.28        0.79  3.2

  sim_pfa_mix  target  papfa_1  +0.35  +1.35  1.70         +0.69        0.81  2.0

  sim_pfa_mix  target  neural   -0.20  +0.50  0.57         +0.73        0.64  3.9

  sim_dbe_mix  gain    papfa_0  +0.04  +0.76  1.01         +0.97        0.63  2.7

  sim_dbe_mix  gain    papfa_1  +0.22  +0.20  0.63         +0.87        0.58  7.4

  sim_dbe_mix  gain    neural   +0.24  +1.17  0.33         +1.00        0.61  1.1

  sim_dbe_mix  target  papfa_0  +0.57  -0.21  1.34         -0.45        0.69  ---

  sim_dbe_mix  target  papfa_1  +1.04  -0.28  1.52         -0.51        0.83  ---

  sim_dbe_mix  target  neural   -0.25  +0.38  1.83         +0.55        0.87  9.3
  -------------------------------------------------------------------------------

**Table S33.1b** Probability that the criterion credits a true effect of *d* seed SDs

  -----------------------------------------------------------------------------------------------------------------
  World        Rule    Criterion           Contrasts  Truth resolves above  d80  Probability at d = 1, 2, 3, 5     
  -----------  ------  ------------------  ---------  --------------------  ---  ----------------------------------
  sim_pfa_mix  gain    papfa_0 and neural  27         1.68                  3.2  1: 0.00, 2: 0.18, 3: 0.73, 5: 1.00

  sim_pfa_mix  gain    papfa_1 and neural  27         1.68                  4.0  1: 0.00, 2: 0.06, 3: 0.44, 5: 0.97

  sim_pfa_mix  target  papfa_0 and neural  27         1.93                  4.5  1: 0.03, 2: 0.15, 3: 0.42, 5: 0.87

  sim_pfa_mix  target  papfa_1 and neural  27         1.93                  3.9  1: 0.02, 2: 0.17, 3: 0.50, 5: 0.97

  sim_dbe_mix  gain    papfa_0 and neural  18         1.18                  2.7  1: 0.26, 2: 0.63, 3: 0.86, 5: 1.00

  sim_dbe_mix  gain    papfa_1 and neural  18         1.18                  7.4  1: 0.10, 2: 0.20, 3: 0.30, 5: 0.54

  sim_dbe_mix  target  papfa_0 and neural  18         2.42                  ---  1: 0.04, 2: 0.05, 3: 0.05, 5: 0.04

  sim_dbe_mix  target  papfa_1 and neural  18         2.42                  ---  1: 0.06, 2: 0.06, 3: 0.06, 5: 0.05
  -----------------------------------------------------------------------------------------------------------------

# S33.2 Decision ladders with refitted and graph-fed judges, and second subsamples of Junyi and DBE-KT22

`r33_ladder.py`, `results_r33/ladder_<corpus>_s<sub>.json`. Judges: PA-PFA fitted on all training learners and refitted on the learners outside the decision models' subsample (`results_r33/papfa_out_*.npz`), at α = 0, 1 and 6; neural judges trained outside the subsample without a graph, with the authored graph, with its rewiring and (DBE-KT22) with the undirected relations (`r33_judge_train.py`, `runs_r33/judge`). Gates on each family's control: passed gate on the authored graph (auth), on its rewiring (dp), roots only, and random gates of the same size (five draws). Intervals: two-level bootstrap over learners and seeds, 2,000 draws, seed SD drawn from its χ² distribution.

## Junyi, subsample 0

*Junyi, subsample 0.* 1190 decision points of 400 test learners. PA-PFA prerequisite weights (pass, attempt): fitted on all training learners +0.282, -0.041; refitted outside the subsample +0.306, -0.060. Share of the judge's values explained by KC: PA-PFA, α = 0 V 0.96, PA-PFA, α = 0 P 0.84, PA-PFA, α = 1 V 0.96, PA-PFA, α = 1 P 0.84, PA-PFA, α = 6 V 0.98, PA-PFA, α = 6 P 0.83, PA-PFA refitted, α = 0 V 0.96, PA-PFA refitted, α = 0 P 0.83, PA-PFA refitted, α = 1 V 0.96, PA-PFA refitted, α = 1 P 0.83, PA-PFA refitted, α = 6 V 0.99, PA-PFA refitted, α = 6 P 0.82, Neural, ∅ V 0.59, Neural, ∅ P 0.59, Neural, authored graph V 0.59, Neural, authored graph P 0.60, Neural, rewired graph V 0.55, Neural, rewired graph P 0.57.

First-attempt AUC of the decision models: empty|0 0.7829, empty|1 0.7827, empty|2 0.7822, map_emb|0 0.7865, map_emb|1 0.7876, map_emb|2 0.7875, map_dp_emb|0 0.7828, map_dp_emb|1 0.7863, map_dp_emb|2 0.7878, anc_empty|0 0.8027, anc_empty|1 0.8025, anc_empty|2 0.8029, anc_empty|3 0.8030, anc_empty|4 0.8027, anc_empty|5 0.8040, anc_empty|6 0.8051, anc_empty|7 0.8024, anc_empty|8 0.8040, anc_empty|9 0.8031, anc_map_emb|0 0.8046, anc_map_emb|1 0.8035, anc_map_emb|2 0.8031, anc_map_emb|3 0.8038, anc_map_emb|4 0.8035, anc_map_emb|5 0.8030, anc_map_emb|6 0.8044, anc_map_emb|7 0.8035, anc_map_emb|8 0.8045, anc_map_emb|9 0.8036, anc_map_dp_emb|0 0.8030, anc_map_dp_emb|1 0.8034, anc_map_dp_emb|2 0.8028, anc_map_dp_emb|3 0.8022, anc_map_dp_emb|4 0.8026, anc_map_dp_emb|5 0.8036, anc_map_dp_emb|6 0.8045, anc_map_dp_emb|7 0.8021, anc_map_dp_emb|8 0.8039, anc_map_dp_emb|9 0.8036.

**Table S33.2a-gain-anchors** Junyi, subsample 0, gain rule: mean loss of the anchors

  ----------------------------------------------------------------------
  Judge                   random  kc_rate_rule  largest_gamma  reference
  ----------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0           0.161   0.197         0.143          0.079

  PA-PFA, α = 1           0.167   0.196         0.151          0.087

  PA-PFA, α = 6           0.203   0.193         0.194          0.128

  PA-PFA refitted, α = 0  0.163   0.178         0.149          0.104

  PA-PFA refitted, α = 1  0.173   0.177         0.161          0.116

  PA-PFA refitted, α = 6  0.228   0.174         0.226          0.178

  Neural, ∅               0.310   0.371         0.288          0.231

  Neural, authored graph  0.255   0.313         0.253          0.166

  Neural, rewired graph   0.234   0.260         0.235          0.222
  ----------------------------------------------------------------------

**Table S33.2a-gain-probe** Junyi, subsample 0, gain rule, probe

  ------------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD        Comparison            Effect                      Relative  Seed SDs          
  ----------------------  -------  -------------  --------------------  --------------------------  --------  ------------------
  PA-PFA, α = 0           0.140    0.0037 (6 df)  input auth - empty    −0.0096 [−0.0155, −0.0045]  -7%       -2.6 [-5.1, -0.9]

  PA-PFA, α = 0           0.140    0.0037 (6 df)  input auth - rewired  −0.0072 [−0.0108, −0.0035]  -5%       -2.0 [-3.6, -0.6]

  PA-PFA, α = 0           0.140    0.0037 (6 df)  gate auth - none      +0.0243 [+0.0160, +0.0317]  +17%      +6.6 [+2.7, +11.2]

  PA-PFA, α = 0           0.140    0.0037 (6 df)  gate auth - roots     −0.0014 [−0.0101, +0.0071]  -1%       -0.4 [-2.8, +2.0]

  PA-PFA, α = 0           0.140    0.0037 (6 df)  gate auth - dp        −0.0024 [−0.0128, +0.0082]  -2%       -0.7 [-3.7, +2.2]

  PA-PFA, α = 0           0.140    0.0037 (6 df)  gate auth - random    +0.0233 [+0.0156, +0.0301]  +17%      +6.3 [+2.6, +10.8]

  PA-PFA, α = 1           0.151    0.0035 (6 df)  input auth - empty    −0.0105 [−0.0157, −0.0056]  -7%       -3.0 [-5.6, -1.1]

  PA-PFA, α = 1           0.151    0.0035 (6 df)  input auth - rewired  −0.0093 [−0.0139, −0.0049]  -6%       -2.7 [-4.8, -0.9]

  PA-PFA, α = 1           0.151    0.0035 (6 df)  gate auth - none      +0.0150 [+0.0080, +0.0210]  +10%      +4.3 [+1.5, +7.7]

  PA-PFA, α = 1           0.151    0.0035 (6 df)  gate auth - roots     −0.0012 [−0.0087, +0.0064]  -1%       -0.4 [-2.6, +1.9]

  PA-PFA, α = 1           0.151    0.0035 (6 df)  gate auth - dp        −0.0029 [−0.0123, +0.0068]  -2%       -0.8 [-3.7, +2.0]

  PA-PFA, α = 1           0.151    0.0035 (6 df)  gate auth - random    +0.0160 [+0.0097, +0.0217]  +11%      +4.6 [+1.8, +8.0]

  PA-PFA, α = 6           0.209    0.0071 (6 df)  input auth - empty    −0.0157 [−0.0271, −0.0063]  -8%       -2.2 [-4.5, -0.6]

  PA-PFA, α = 6           0.209    0.0071 (6 df)  input auth - rewired  −0.0211 [−0.0332, −0.0104]  -10%      -3.0 [-5.6, -1.0]

  PA-PFA, α = 6           0.209    0.0071 (6 df)  gate auth - none      −0.0331 [−0.0377, −0.0280]  -16%      -4.6 [-7.3, -2.0]

  PA-PFA, α = 6           0.209    0.0071 (6 df)  gate auth - roots     +0.0006 [−0.0040, +0.0052]  +0%       +0.1 [-0.6, +0.8]

  PA-PFA, α = 6           0.209    0.0071 (6 df)  gate auth - dp        −0.0043 [−0.0100, +0.0017]  -2%       -0.6 [-1.6, +0.2]

  PA-PFA, α = 6           0.209    0.0071 (6 df)  gate auth - random    −0.0203 [−0.0254, −0.0151]  -10%      -2.8 [-4.6, -1.2]

  PA-PFA refitted, α = 0  0.144    0.0055 (6 df)  input auth - empty    −0.0142 [−0.0218, −0.0072]  -10%      -2.6 [-5.0, -0.9]

  PA-PFA refitted, α = 0  0.144    0.0055 (6 df)  input auth - rewired  −0.0096 [−0.0173, −0.0024]  -7%       -1.7 [-3.7, -0.3]

  PA-PFA refitted, α = 0  0.144    0.0055 (6 df)  gate auth - none      +0.0215 [+0.0135, +0.0291]  +15%      +3.9 [+1.5, +6.7]

  PA-PFA refitted, α = 0  0.144    0.0055 (6 df)  gate auth - roots     −0.0014 [−0.0099, +0.0070]  -1%       -0.3 [-1.9, +1.3]

  PA-PFA refitted, α = 0  0.144    0.0055 (6 df)  gate auth - dp        −0.0025 [−0.0125, +0.0077]  -2%       -0.5 [-2.4, +1.4]

  PA-PFA refitted, α = 0  0.144    0.0055 (6 df)  gate auth - random    +0.0195 [+0.0122, +0.0265]  +14%      +3.6 [+1.4, +6.2]

  PA-PFA refitted, α = 1  0.160    0.0064 (6 df)  input auth - empty    −0.0153 [−0.0245, −0.0076]  -10%      -2.4 [-4.8, -0.9]

  PA-PFA refitted, α = 1  0.160    0.0064 (6 df)  input auth - rewired  −0.0125 [−0.0224, −0.0035]  -8%       -2.0 [-4.1, -0.4]

  PA-PFA refitted, α = 1  0.160    0.0064 (6 df)  gate auth - none      +0.0077 [+0.0010, +0.0142]  +5%       +1.2 [+0.1, +2.6]

  PA-PFA refitted, α = 1  0.160    0.0064 (6 df)  gate auth - roots     −0.0011 [−0.0082, +0.0061]  -1%       -0.2 [-1.3, +1.0]

  PA-PFA refitted, α = 1  0.160    0.0064 (6 df)  gate auth - dp        −0.0031 [−0.0117, +0.0058]  -2%       -0.5 [-2.0, +0.9]

  PA-PFA refitted, α = 1  0.160    0.0064 (6 df)  gate auth - random    +0.0089 [+0.0028, +0.0148]  +6%       +1.4 [+0.3, +2.8]

  PA-PFA refitted, α = 6  0.248    0.0140 (6 df)  input auth - empty    −0.0222 [−0.0449, −0.0028]  -9%       -1.6 [-3.7, -0.2]

  PA-PFA refitted, α = 6  0.248    0.0140 (6 df)  input auth - rewired  −0.0297 [−0.0516, −0.0103]  -12%      -2.1 [-4.3, -0.6]

  PA-PFA refitted, α = 6  0.248    0.0140 (6 df)  gate auth - none      −0.0643 [−0.0746, −0.0530]  -26%      -4.6 [-7.3, -2.0]

  PA-PFA refitted, α = 6  0.248    0.0140 (6 df)  gate auth - roots     +0.0013 [−0.0048, +0.0072]  +1%       +0.1 [-0.3, +0.6]

  PA-PFA refitted, α = 6  0.248    0.0140 (6 df)  gate auth - dp        −0.0056 [−0.0109, −0.0004]  -2%       -0.4 [-0.9, -0.0]

  PA-PFA refitted, α = 6  0.248    0.0140 (6 df)  gate auth - random    −0.0453 [−0.0561, −0.0352]  -18%      -3.2 [-5.3, -1.4]

  Neural, ∅               0.187    0.0365 (6 df)  input auth - empty    −0.0161 [−0.0758, +0.0341]  -9%       -0.4 [-2.2, +1.0]

  Neural, ∅               0.187    0.0365 (6 df)  input auth - rewired  +0.0082 [−0.0538, +0.0495]  +4%       +0.2 [-1.3, +1.5]

  Neural, ∅               0.187    0.0365 (6 df)  gate auth - none      +0.1173 [+0.0897, +0.1449]  +63%      +3.2 [+1.3, +5.3]

  Neural, ∅               0.187    0.0365 (6 df)  gate auth - roots     −0.0027 [−0.0165, +0.0111]  -1%       -0.1 [-0.5, +0.3]

  Neural, ∅               0.187    0.0365 (6 df)  gate auth - dp        −0.0025 [−0.0194, +0.0144]  -1%       -0.1 [-0.5, +0.4]

  Neural, ∅               0.187    0.0365 (6 df)  gate auth - random    +0.0525 [+0.0390, +0.0648]  +28%      +1.4 [+0.6, +2.4]

  Neural, authored graph  0.159    0.0260 (6 df)  input auth - empty    −0.0217 [−0.0632, +0.0178]  -14%      -0.8 [-2.6, +0.7]

  Neural, authored graph  0.159    0.0260 (6 df)  input auth - rewired  −0.0024 [−0.0432, +0.0370]  -2%       -0.1 [-1.7, +1.4]

  Neural, authored graph  0.159    0.0260 (6 df)  gate auth - none      +0.0923 [+0.0719, +0.1113]  +58%      +3.5 [+1.5, +5.8]

  Neural, authored graph  0.159    0.0260 (6 df)  gate auth - roots     −0.0015 [−0.0168, +0.0135]  -1%       -0.1 [-0.7, +0.5]

  Neural, authored graph  0.159    0.0260 (6 df)  gate auth - dp        +0.0020 [−0.0129, +0.0172]  +1%       +0.1 [-0.5, +0.7]

  Neural, authored graph  0.159    0.0260 (6 df)  gate auth - random    +0.0423 [+0.0288, +0.0544]  +27%      +1.6 [+0.7, +2.7]

  Neural, rewired graph   0.147    0.0236 (6 df)  input auth - empty    −0.0098 [−0.0482, +0.0243]  -7%       -0.4 [-2.1, +1.1]

  Neural, rewired graph   0.147    0.0236 (6 df)  input auth - rewired  +0.0012 [−0.0365, +0.0312]  +1%       +0.1 [-1.5, +1.4]

  Neural, rewired graph   0.147    0.0236 (6 df)  gate auth - none      +0.0893 [+0.0680, +0.1119]  +61%      +3.8 [+1.6, +6.3]

  Neural, rewired graph   0.147    0.0236 (6 df)  gate auth - roots     −0.0015 [−0.0190, +0.0165]  -1%       -0.1 [-0.9, +0.7]

  Neural, rewired graph   0.147    0.0236 (6 df)  gate auth - dp        +0.0003 [−0.0189, +0.0195]  +0%       +0.0 [-0.9, +0.9]

  Neural, rewired graph   0.147    0.0236 (6 df)  gate auth - random    +0.0472 [+0.0339, +0.0625]  +32%      +2.0 [+0.8, +3.4]
  ------------------------------------------------------------------------------------------------------------------------------

**Table S33.2a-gain-anchored** Junyi, subsample 0, gain rule, anchored

  ------------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD         Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  --------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.093    0.0190 (27 df)  input auth - empty    +0.0070 [−0.0115, +0.0256]  +8%       +0.4 [-0.6, +1.4]

  PA-PFA, α = 0           0.093    0.0190 (27 df)  input auth - rewired  +0.0195 [+0.0042, +0.0345]  +21%      +1.0 [+0.2, +1.9]

  PA-PFA, α = 0           0.093    0.0190 (27 df)  gate auth - none      +0.0336 [+0.0208, +0.0460]  +36%      +1.8 [+1.0, +2.6]

  PA-PFA, α = 0           0.093    0.0190 (27 df)  gate auth - roots     −0.0047 [−0.0084, −0.0009]  -5%       -0.2 [-0.5, -0.0]

  PA-PFA, α = 0           0.093    0.0190 (27 df)  gate auth - dp        +0.0049 [+0.0008, +0.0085]  +5%       +0.3 [+0.0, +0.5]

  PA-PFA, α = 0           0.093    0.0190 (27 df)  gate auth - random    +0.0226 [+0.0189, +0.0262]  +24%      +1.2 [+0.8, +1.6]

  PA-PFA, α = 1           0.102    0.0209 (27 df)  input auth - empty    +0.0067 [−0.0135, +0.0275]  +7%       +0.3 [-0.6, +1.4]

  PA-PFA, α = 1           0.102    0.0209 (27 df)  input auth - rewired  +0.0205 [+0.0041, +0.0370]  +20%      +1.0 [+0.2, +1.8]

  PA-PFA, α = 1           0.102    0.0209 (27 df)  gate auth - none      +0.0261 [+0.0112, +0.0402]  +26%      +1.3 [+0.5, +2.0]

  PA-PFA, α = 1           0.102    0.0209 (27 df)  gate auth - roots     −0.0047 [−0.0078, −0.0013]  -5%       -0.2 [-0.4, -0.1]

  PA-PFA, α = 1           0.102    0.0209 (27 df)  gate auth - dp        +0.0050 [+0.0008, +0.0087]  +5%       +0.2 [+0.0, +0.4]

  PA-PFA, α = 1           0.102    0.0209 (27 df)  gate auth - random    +0.0133 [+0.0093, +0.0174]  +13%      +0.6 [+0.4, +0.9]

  PA-PFA, α = 6           0.149    0.0318 (27 df)  input auth - empty    +0.0054 [−0.0243, +0.0353]  +4%       +0.2 [-0.7, +1.1]

  PA-PFA, α = 6           0.149    0.0318 (27 df)  input auth - rewired  +0.0253 [+0.0020, +0.0479]  +17%      +0.8 [+0.1, +1.6]

  PA-PFA, α = 6           0.149    0.0318 (27 df)  gate auth - none      −0.0066 [−0.0321, +0.0160]  -4%       -0.2 [-1.0, +0.5]

  PA-PFA, α = 6           0.149    0.0318 (27 df)  gate auth - roots     +0.0008 [−0.0045, +0.0063]  +1%       +0.0 [-0.1, +0.2]

  PA-PFA, α = 6           0.149    0.0318 (27 df)  gate auth - dp        +0.0105 [+0.0038, +0.0166]  +7%       +0.3 [+0.1, +0.6]

  PA-PFA, α = 6           0.149    0.0318 (27 df)  gate auth - random    −0.0281 [−0.0359, −0.0196]  -19%      -0.9 [-1.2, -0.5]

  PA-PFA refitted, α = 0  0.113    0.0149 (27 df)  input auth - empty    +0.0042 [−0.0105, +0.0189]  +4%       +0.3 [-0.7, +1.3]

  PA-PFA refitted, α = 0  0.113    0.0149 (27 df)  input auth - rewired  +0.0148 [+0.0026, +0.0261]  +13%      +1.0 [+0.2, +1.8]

  PA-PFA refitted, α = 0  0.113    0.0149 (27 df)  gate auth - none      +0.0188 [+0.0086, +0.0291]  +17%      +1.3 [+0.5, +2.1]

  PA-PFA refitted, α = 0  0.113    0.0149 (27 df)  gate auth - roots     −0.0037 [−0.0074, +0.0001]  -3%       -0.3 [-0.5, +0.0]

  PA-PFA refitted, α = 0  0.113    0.0149 (27 df)  gate auth - dp        −0.0194 [−0.0248, −0.0138]  -17%      -1.3 [-1.9, -0.8]

  PA-PFA refitted, α = 0  0.113    0.0149 (27 df)  gate auth - random    +0.0086 [+0.0045, +0.0126]  +8%       +0.6 [+0.3, +0.9]

  PA-PFA refitted, α = 1  0.127    0.0178 (27 df)  input auth - empty    +0.0038 [−0.0136, +0.0217]  +3%       +0.2 [-0.7, +1.2]

  PA-PFA refitted, α = 1  0.127    0.0178 (27 df)  input auth - rewired  +0.0165 [+0.0028, +0.0296]  +13%      +0.9 [+0.1, +1.7]

  PA-PFA refitted, α = 1  0.127    0.0178 (27 df)  gate auth - none      +0.0078 [−0.0056, +0.0206]  +6%       +0.4 [-0.3, +1.2]

  PA-PFA refitted, α = 1  0.127    0.0178 (27 df)  gate auth - roots     −0.0035 [−0.0074, +0.0005]  -3%       -0.2 [-0.4, +0.0]

  PA-PFA refitted, α = 1  0.127    0.0178 (27 df)  gate auth - dp        −0.0191 [−0.0241, −0.0142]  -15%      -1.1 [-1.5, -0.7]

  PA-PFA refitted, α = 1  0.127    0.0178 (27 df)  gate auth - random    −0.0050 [−0.0099, −0.0001]  -4%       -0.3 [-0.6, -0.0]

  PA-PFA refitted, α = 6  0.199    0.0356 (27 df)  input auth - empty    +0.0024 [−0.0307, +0.0361]  +1%       +0.1 [-0.8, +1.0]

  PA-PFA refitted, α = 6  0.199    0.0356 (27 df)  input auth - rewired  +0.0244 [−0.0015, +0.0488]  +12%      +0.7 [-0.0, +1.4]

  PA-PFA refitted, α = 6  0.199    0.0356 (27 df)  gate auth - none      −0.0425 [−0.0724, −0.0157]  -21%      -1.2 [-2.1, -0.4]

  PA-PFA refitted, α = 6  0.199    0.0356 (27 df)  gate auth - roots     +0.0024 [−0.0078, +0.0126]  +1%       +0.1 [-0.2, +0.3]

  PA-PFA refitted, α = 6  0.199    0.0356 (27 df)  gate auth - dp        −0.0129 [−0.0198, −0.0062]  -7%       -0.4 [-0.6, -0.2]

  PA-PFA refitted, α = 6  0.199    0.0356 (27 df)  gate auth - random    −0.0680 [−0.0795, −0.0556]  -34%      -1.9 [-2.6, -1.3]

  Neural, ∅               0.233    0.0364 (27 df)  input auth - empty    −0.0104 [−0.0470, +0.0201]  -4%       -0.3 [-1.3, +0.6]

  Neural, ∅               0.233    0.0364 (27 df)  input auth - rewired  +0.0093 [−0.0224, +0.0379]  +4%       +0.3 [-0.6, +1.1]

  Neural, ∅               0.233    0.0364 (27 df)  gate auth - none      +0.0333 [+0.0085, +0.0598]  +14%      +0.9 [+0.2, +1.7]

  Neural, ∅               0.233    0.0364 (27 df)  gate auth - roots     +0.0013 [−0.0118, +0.0144]  +1%       +0.0 [-0.3, +0.4]

  Neural, ∅               0.233    0.0364 (27 df)  gate auth - dp        −0.0144 [−0.0263, −0.0017]  -6%       -0.4 [-0.8, -0.0]

  Neural, ∅               0.233    0.0364 (27 df)  gate auth - random    +0.0085 [−0.0021, +0.0196]  +4%       +0.2 [-0.1, +0.6]

  Neural, authored graph  0.174    0.0248 (27 df)  input auth - empty    −0.0048 [−0.0297, +0.0170]  -3%       -0.2 [-1.2, +0.7]

  Neural, authored graph  0.174    0.0248 (27 df)  input auth - rewired  +0.0131 [−0.0074, +0.0321]  +8%       +0.5 [-0.3, +1.3]

  Neural, authored graph  0.174    0.0248 (27 df)  gate auth - none      +0.0452 [+0.0282, +0.0637]  +26%      +1.8 [+1.0, +2.7]

  Neural, authored graph  0.174    0.0248 (27 df)  gate auth - roots     +0.0017 [−0.0030, +0.0061]  +1%       +0.1 [-0.1, +0.2]

  Neural, authored graph  0.174    0.0248 (27 df)  gate auth - dp        −0.0094 [−0.0140, −0.0048]  -5%       -0.4 [-0.6, -0.2]

  Neural, authored graph  0.174    0.0248 (27 df)  gate auth - random    +0.0194 [+0.0143, +0.0255]  +11%      +0.8 [+0.5, +1.1]

  Neural, rewired graph   0.192    0.0358 (27 df)  input auth - empty    −0.0145 [−0.0503, +0.0198]  -8%       -0.4 [-1.5, +0.5]

  Neural, rewired graph   0.192    0.0358 (27 df)  input auth - rewired  −0.0241 [−0.0571, +0.0050]  -13%      -0.7 [-1.6, +0.1]

  Neural, rewired graph   0.192    0.0358 (27 df)  gate auth - none      +0.0288 [+0.0094, +0.0516]  +15%      +0.8 [+0.3, +1.5]

  Neural, rewired graph   0.192    0.0358 (27 df)  gate auth - roots     −0.0044 [−0.0130, +0.0033]  -2%       -0.1 [-0.4, +0.1]

  Neural, rewired graph   0.192    0.0358 (27 df)  gate auth - dp        −0.0050 [−0.0107, +0.0010]  -3%       -0.1 [-0.3, +0.0]

  Neural, rewired graph   0.192    0.0358 (27 df)  gate auth - random    +0.0326 [+0.0262, +0.0397]  +17%      +0.9 [+0.6, +1.2]
  ------------------------------------------------------------------------------------------------------------------------------

**Table S33.2a-target-anchors** Junyi, subsample 0, target rule: mean loss of the anchors

  ----------------------------------------------------------------------
  Judge                   random  kc_rate_rule  largest_gamma  reference
  ----------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0           0.151   0.079         0.443          0.090

  PA-PFA, α = 1           0.151   0.079         0.443          0.090

  PA-PFA, α = 6           0.151   0.082         0.442          0.091

  PA-PFA refitted, α = 0  0.150   0.078         0.462          0.112

  PA-PFA refitted, α = 1  0.150   0.078         0.462          0.112

  PA-PFA refitted, α = 6  0.150   0.081         0.461          0.113

  Neural, ∅               0.219   0.107         0.471          0.186

  Neural, authored graph  0.231   0.124         0.479          0.197

  Neural, rewired graph   0.213   0.091         0.468          0.186
  ----------------------------------------------------------------------

**Table S33.2a-target-probe** Junyi, subsample 0, target rule, probe

  -----------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.129    0.0055 (6 df)  input auth - empty    −0.0016 [−0.0090, +0.0059]  -1%       -0.3 [-1.7, +1.0]

  PA-PFA, α = 0           0.129    0.0055 (6 df)  input auth - rewired  −0.0085 [−0.0183, +0.0003]  -7%       -1.5 [-3.8, +0.0]

  PA-PFA, α = 0           0.129    0.0055 (6 df)  gate auth - none      −0.0174 [−0.0283, −0.0068]  -13%      -3.2 [-6.1, -0.9]

  PA-PFA, α = 0           0.129    0.0055 (6 df)  gate auth - roots     −0.0004 [−0.0125, +0.0115]  -0%       -0.1 [-2.4, +2.1]

  PA-PFA, α = 0           0.129    0.0055 (6 df)  gate auth - dp        −0.0020 [−0.0148, +0.0115]  -2%       -0.4 [-2.9, +2.0]

  PA-PFA, α = 0           0.129    0.0055 (6 df)  gate auth - random    −0.0166 [−0.0271, −0.0062]  -13%      -3.0 [-5.9, -0.9]

  PA-PFA, α = 1           0.129    0.0054 (6 df)  input auth - empty    −0.0018 [−0.0091, +0.0056]  -1%       -0.3 [-1.8, +1.0]

  PA-PFA, α = 1           0.129    0.0054 (6 df)  input auth - rewired  −0.0087 [−0.0184, +0.0000]  -7%       -1.6 [-3.9, +0.0]

  PA-PFA, α = 1           0.129    0.0054 (6 df)  gate auth - none      −0.0172 [−0.0282, −0.0068]  -13%      -3.2 [-6.2, -0.9]

  PA-PFA, α = 1           0.129    0.0054 (6 df)  gate auth - roots     −0.0002 [−0.0123, +0.0116]  -0%       -0.0 [-2.4, +2.2]

  PA-PFA, α = 1           0.129    0.0054 (6 df)  gate auth - dp        −0.0018 [−0.0146, +0.0117]  -1%       -0.3 [-2.9, +2.0]

  PA-PFA, α = 1           0.129    0.0054 (6 df)  gate auth - random    −0.0165 [−0.0269, −0.0061]  -13%      -3.1 [-5.9, -0.9]

  PA-PFA, α = 6           0.130    0.0054 (6 df)  input auth - empty    −0.0024 [−0.0096, +0.0048]  -2%       -0.4 [-1.9, +0.9]

  PA-PFA, α = 6           0.130    0.0054 (6 df)  input auth - rewired  −0.0090 [−0.0187, −0.0001]  -7%       -1.7 [-4.1, -0.0]

  PA-PFA, α = 6           0.130    0.0054 (6 df)  gate auth - none      −0.0153 [−0.0257, −0.0053]  -12%      -2.9 [-5.7, -0.6]

  PA-PFA, α = 6           0.130    0.0054 (6 df)  gate auth - roots     +0.0027 [−0.0091, +0.0142]  +2%       +0.5 [-1.7, +2.8]

  PA-PFA, α = 6           0.130    0.0054 (6 df)  gate auth - dp        +0.0011 [−0.0112, +0.0141]  +1%       +0.2 [-2.2, +2.5]

  PA-PFA, α = 6           0.130    0.0054 (6 df)  gate auth - random    −0.0144 [−0.0243, −0.0046]  -11%      -2.7 [-5.3, -0.6]

  PA-PFA refitted, α = 0  0.131    0.0054 (6 df)  input auth - empty    −0.0024 [−0.0104, +0.0056]  -2%       -0.4 [-2.0, +1.0]

  PA-PFA refitted, α = 0  0.131    0.0054 (6 df)  input auth - rewired  −0.0089 [−0.0178, −0.0004]  -7%       -1.7 [-3.9, -0.1]

  PA-PFA refitted, α = 0  0.131    0.0054 (6 df)  gate auth - none      −0.0193 [−0.0301, −0.0081]  -15%      -3.6 [-6.8, -1.0]

  PA-PFA refitted, α = 0  0.131    0.0054 (6 df)  gate auth - roots     −0.0004 [−0.0122, +0.0112]  -0%       -0.1 [-2.4, +2.1]

  PA-PFA refitted, α = 0  0.131    0.0054 (6 df)  gate auth - dp        −0.0022 [−0.0149, +0.0113]  -2%       -0.4 [-2.9, +2.0]

  PA-PFA refitted, α = 0  0.131    0.0054 (6 df)  gate auth - random    −0.0190 [−0.0292, −0.0091]  -15%      -3.5 [-6.5, -1.2]

  PA-PFA refitted, α = 1  0.131    0.0053 (6 df)  input auth - empty    −0.0026 [−0.0106, +0.0053]  -2%       -0.5 [-2.1, +1.0]

  PA-PFA refitted, α = 1  0.131    0.0053 (6 df)  input auth - rewired  −0.0092 [−0.0180, −0.0006]  -7%       -1.7 [-4.1, -0.1]

  PA-PFA refitted, α = 1  0.131    0.0053 (6 df)  gate auth - none      −0.0192 [−0.0299, −0.0081]  -15%      -3.6 [-6.8, -1.1]

  PA-PFA refitted, α = 1  0.131    0.0053 (6 df)  gate auth - roots     −0.0002 [−0.0120, +0.0113]  -0%       -0.0 [-2.4, +2.2]

  PA-PFA refitted, α = 1  0.131    0.0053 (6 df)  gate auth - dp        −0.0020 [−0.0145, +0.0114]  -2%       -0.4 [-2.9, +2.1]

  PA-PFA refitted, α = 1  0.131    0.0053 (6 df)  gate auth - random    −0.0189 [−0.0290, −0.0090]  -14%      -3.6 [-6.6, -1.2]

  PA-PFA refitted, α = 6  0.132    0.0053 (6 df)  input auth - empty    −0.0033 [−0.0111, +0.0044]  -2%       -0.6 [-2.2, +0.8]

  PA-PFA refitted, α = 6  0.132    0.0053 (6 df)  input auth - rewired  −0.0095 [−0.0185, −0.0008]  -7%       -1.8 [-4.2, -0.1]

  PA-PFA refitted, α = 6  0.132    0.0053 (6 df)  gate auth - none      −0.0172 [−0.0274, −0.0068]  -13%      -3.3 [-6.3, -0.9]

  PA-PFA refitted, α = 6  0.132    0.0053 (6 df)  gate auth - roots     +0.0028 [−0.0088, +0.0141]  +2%       +0.5 [-1.7, +2.8]

  PA-PFA refitted, α = 6  0.132    0.0053 (6 df)  gate auth - dp        +0.0010 [−0.0112, +0.0140]  +1%       +0.2 [-2.2, +2.6]

  PA-PFA refitted, α = 6  0.132    0.0053 (6 df)  gate auth - random    −0.0167 [−0.0264, −0.0071]  -13%      -3.2 [-6.0, -1.0]

  Neural, ∅               0.188    0.0086 (6 df)  input auth - empty    −0.0006 [−0.0156, +0.0145]  -0%       -0.1 [-1.9, +1.7]

  Neural, ∅               0.188    0.0086 (6 df)  input auth - rewired  −0.0070 [−0.0175, +0.0038]  -4%       -0.8 [-2.3, +0.4]

  Neural, ∅               0.188    0.0086 (6 df)  gate auth - none      +0.0063 [−0.0211, +0.0322]  +3%       +0.7 [-2.5, +4.0]

  Neural, ∅               0.188    0.0086 (6 df)  gate auth - roots     −0.0023 [−0.0366, +0.0312]  -1%       -0.3 [-4.4, +3.6]

  Neural, ∅               0.188    0.0086 (6 df)  gate auth - dp        −0.0034 [−0.0396, +0.0311]  -2%       -0.4 [-4.6, +3.8]

  Neural, ∅               0.188    0.0086 (6 df)  gate auth - random    +0.0064 [−0.0222, +0.0340]  +3%       +0.8 [-2.6, +4.4]

  Neural, authored graph  0.203    0.0069 (6 df)  input auth - empty    −0.0061 [−0.0187, +0.0066]  -3%       -0.9 [-3.0, +1.0]

  Neural, authored graph  0.203    0.0069 (6 df)  input auth - rewired  −0.0064 [−0.0176, +0.0062]  -3%       -0.9 [-2.9, +0.9]

  Neural, authored graph  0.203    0.0069 (6 df)  gate auth - none      −0.0016 [−0.0171, +0.0143]  -1%       -0.2 [-2.7, +2.0]

  Neural, authored graph  0.203    0.0069 (6 df)  gate auth - roots     −0.0024 [−0.0198, +0.0147]  -1%       -0.3 [-3.0, +2.1]

  Neural, authored graph  0.203    0.0069 (6 df)  gate auth - dp        −0.0030 [−0.0207, +0.0148]  -1%       -0.4 [-3.0, +2.2]

  Neural, authored graph  0.203    0.0069 (6 df)  gate auth - random    −0.0037 [−0.0184, +0.0121]  -2%       -0.5 [-2.8, +1.9]

  Neural, rewired graph   0.185    0.0084 (6 df)  input auth - empty    −0.0032 [−0.0164, +0.0107]  -2%       -0.4 [-2.1, +1.3]

  Neural, rewired graph   0.185    0.0084 (6 df)  input auth - rewired  −0.0040 [−0.0163, +0.0093]  -2%       -0.5 [-2.1, +1.2]

  Neural, rewired graph   0.185    0.0084 (6 df)  gate auth - none      +0.0047 [−0.0146, +0.0243]  +3%       +0.6 [-1.7, +3.0]

  Neural, rewired graph   0.185    0.0084 (6 df)  gate auth - roots     −0.0016 [−0.0261, +0.0215]  -1%       -0.2 [-3.1, +2.7]

  Neural, rewired graph   0.185    0.0084 (6 df)  gate auth - dp        −0.0027 [−0.0270, +0.0195]  -1%       -0.3 [-3.2, +2.5]

  Neural, rewired graph   0.185    0.0084 (6 df)  gate auth - random    +0.0048 [−0.0150, +0.0241]  +3%       +0.6 [-1.8, +3.1]
  -----------------------------------------------------------------------------------------------------------------------------

**Table S33.2a-target-anchored** Junyi, subsample 0, target rule, anchored

  ------------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD         Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  --------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.093    0.0039 (27 df)  input auth - empty    −0.0009 [−0.0051, +0.0034]  -1%       -0.2 [-1.4, +0.9]

  PA-PFA, α = 0           0.093    0.0039 (27 df)  input auth - rewired  −0.0003 [−0.0046, +0.0038]  -0%       -0.1 [-1.2, +1.0]

  PA-PFA, α = 0           0.093    0.0039 (27 df)  gate auth - none      −0.0123 [−0.0181, −0.0070]  -13%      -3.2 [-4.9, -1.6]

  PA-PFA, α = 0           0.093    0.0039 (27 df)  gate auth - roots     −0.0001 [−0.0071, +0.0067]  -0%       -0.0 [-1.8, +1.7]

  PA-PFA, α = 0           0.093    0.0039 (27 df)  gate auth - dp        −0.0019 [−0.0082, +0.0045]  -2%       -0.5 [-2.2, +1.1]

  PA-PFA, α = 0           0.093    0.0039 (27 df)  gate auth - random    −0.0117 [−0.0170, −0.0065]  -13%      -3.0 [-4.6, -1.5]

  PA-PFA, α = 1           0.093    0.0039 (27 df)  input auth - empty    −0.0010 [−0.0052, +0.0034]  -1%       -0.2 [-1.4, +0.9]

  PA-PFA, α = 1           0.093    0.0039 (27 df)  input auth - rewired  −0.0003 [−0.0046, +0.0037]  -0%       -0.1 [-1.2, +1.0]

  PA-PFA, α = 1           0.093    0.0039 (27 df)  gate auth - none      −0.0122 [−0.0180, −0.0070]  -13%      -3.1 [-4.9, -1.6]

  PA-PFA, α = 1           0.093    0.0039 (27 df)  gate auth - roots     +0.0001 [−0.0069, +0.0068]  +0%       +0.0 [-1.8, +1.8]

  PA-PFA, α = 1           0.093    0.0039 (27 df)  gate auth - dp        −0.0018 [−0.0081, +0.0046]  -2%       -0.5 [-2.2, +1.2]

  PA-PFA, α = 1           0.093    0.0039 (27 df)  gate auth - random    −0.0115 [−0.0169, −0.0064]  -12%      -3.0 [-4.6, -1.5]

  PA-PFA, α = 6           0.094    0.0039 (27 df)  input auth - empty    −0.0009 [−0.0052, +0.0035]  -1%       -0.2 [-1.4, +0.9]

  PA-PFA, α = 6           0.094    0.0039 (27 df)  input auth - rewired  −0.0003 [−0.0046, +0.0037]  -0%       -0.1 [-1.2, +0.9]

  PA-PFA, α = 6           0.094    0.0039 (27 df)  gate auth - none      −0.0087 [−0.0146, −0.0034]  -9%       -2.2 [-3.9, -0.8]

  PA-PFA, α = 6           0.094    0.0039 (27 df)  gate auth - roots     +0.0042 [−0.0027, +0.0108]  +4%       +1.1 [-0.7, +2.9]

  PA-PFA, α = 6           0.094    0.0039 (27 df)  gate auth - dp        +0.0023 [−0.0039, +0.0086]  +2%       +0.6 [-1.0, +2.3]

  PA-PFA, α = 6           0.094    0.0039 (27 df)  gate auth - random    −0.0081 [−0.0133, −0.0031]  -9%       -2.1 [-3.5, -0.8]

  PA-PFA refitted, α = 0  0.107    0.0031 (27 df)  input auth - empty    −0.0010 [−0.0050, +0.0030]  -1%       -0.3 [-1.7, +1.0]

  PA-PFA refitted, α = 0  0.107    0.0031 (27 df)  input auth - rewired  +0.0002 [−0.0038, +0.0039]  +0%       +0.1 [-1.3, +1.3]

  PA-PFA refitted, α = 0  0.107    0.0031 (27 df)  gate auth - none      −0.0187 [−0.0246, −0.0135]  -18%      -6.1 [-8.6, -3.8]

  PA-PFA refitted, α = 0  0.107    0.0031 (27 df)  gate auth - roots     +0.0000 [−0.0066, +0.0067]  +0%       +0.0 [-2.2, +2.2]

  PA-PFA refitted, α = 0  0.107    0.0031 (27 df)  gate auth - dp        −0.0018 [−0.0078, +0.0042]  -2%       -0.6 [-2.7, +1.4]

  PA-PFA refitted, α = 0  0.107    0.0031 (27 df)  gate auth - random    −0.0186 [−0.0235, −0.0138]  -17%      -6.1 [-8.4, -3.9]

  PA-PFA refitted, α = 1  0.107    0.0031 (27 df)  input auth - empty    −0.0011 [−0.0051, +0.0029]  -1%       -0.3 [-1.7, +1.0]

  PA-PFA refitted, α = 1  0.107    0.0031 (27 df)  input auth - rewired  +0.0001 [−0.0039, +0.0037]  +0%       +0.0 [-1.3, +1.2]

  PA-PFA refitted, α = 1  0.107    0.0031 (27 df)  gate auth - none      −0.0186 [−0.0243, −0.0134]  -17%      -6.1 [-8.6, -3.8]

  PA-PFA refitted, α = 1  0.107    0.0031 (27 df)  gate auth - roots     +0.0003 [−0.0064, +0.0068]  +0%       +0.1 [-2.1, +2.3]

  PA-PFA refitted, α = 1  0.107    0.0031 (27 df)  gate auth - dp        −0.0016 [−0.0077, +0.0044]  -1%       -0.5 [-2.7, +1.5]

  PA-PFA refitted, α = 1  0.107    0.0031 (27 df)  gate auth - random    −0.0184 [−0.0234, −0.0137]  -17%      -6.0 [-8.3, -3.9]

  PA-PFA refitted, α = 6  0.108    0.0031 (27 df)  input auth - empty    −0.0010 [−0.0051, +0.0031]  -1%       -0.3 [-1.7, +1.1]

  PA-PFA refitted, α = 6  0.108    0.0031 (27 df)  input auth - rewired  +0.0001 [−0.0039, +0.0038]  +0%       +0.0 [-1.3, +1.2]

  PA-PFA refitted, α = 6  0.108    0.0031 (27 df)  gate auth - none      −0.0155 [−0.0212, −0.0104]  -14%      -5.0 [-7.3, -3.0]

  PA-PFA refitted, α = 6  0.108    0.0031 (27 df)  gate auth - roots     +0.0040 [−0.0027, +0.0103]  +4%       +1.3 [-0.9, +3.5]

  PA-PFA refitted, α = 6  0.108    0.0031 (27 df)  gate auth - dp        +0.0021 [−0.0040, +0.0081]  +2%       +0.7 [-1.3, +2.7]

  PA-PFA refitted, α = 6  0.108    0.0031 (27 df)  gate auth - random    −0.0153 [−0.0203, −0.0107]  -14%      -5.0 [-7.1, -3.1]

  Neural, ∅               0.191    0.0055 (27 df)  input auth - empty    −0.0050 [−0.0120, +0.0015]  -3%       -0.9 [-2.2, +0.3]

  Neural, ∅               0.191    0.0055 (27 df)  input auth - rewired  −0.0011 [−0.0070, +0.0048]  -1%       -0.2 [-1.3, +0.9]

  Neural, ∅               0.191    0.0055 (27 df)  gate auth - none      −0.0069 [−0.0142, −0.0001]  -4%       -1.2 [-2.6, -0.0]

  Neural, ∅               0.191    0.0055 (27 df)  gate auth - roots     −0.0013 [−0.0068, +0.0043]  -1%       -0.2 [-1.2, +0.8]

  Neural, ∅               0.191    0.0055 (27 df)  gate auth - dp        −0.0010 [−0.0065, +0.0043]  -0%       -0.2 [-1.2, +0.7]

  Neural, ∅               0.191    0.0055 (27 df)  gate auth - random    −0.0045 [−0.0097, +0.0012]  -2%       -0.8 [-1.8, +0.2]

  Neural, authored graph  0.199    0.0051 (27 df)  input auth - empty    −0.0037 [−0.0096, +0.0021]  -2%       -0.7 [-1.9, +0.4]

  Neural, authored graph  0.199    0.0051 (27 df)  input auth - rewired  +0.0021 [−0.0046, +0.0084]  +1%       +0.4 [-0.9, +1.6]

  Neural, authored graph  0.199    0.0051 (27 df)  gate auth - none      −0.0126 [−0.0201, −0.0051]  -6%       -2.5 [-4.1, -1.0]

  Neural, authored graph  0.199    0.0051 (27 df)  gate auth - roots     −0.0015 [−0.0087, +0.0057]  -1%       -0.3 [-1.7, +1.1]

  Neural, authored graph  0.199    0.0051 (27 df)  gate auth - dp        −0.0021 [−0.0094, +0.0047]  -1%       -0.4 [-1.8, +0.9]

  Neural, authored graph  0.199    0.0051 (27 df)  gate auth - random    −0.0120 [−0.0189, −0.0050]  -6%       -2.3 [-3.8, -0.9]

  Neural, rewired graph   0.179    0.0042 (27 df)  input auth - empty    −0.0008 [−0.0066, +0.0052]  -0%       -0.2 [-1.6, +1.2]

  Neural, rewired graph   0.179    0.0042 (27 df)  input auth - rewired  +0.0010 [−0.0043, +0.0061]  +1%       +0.2 [-1.0, +1.5]

  Neural, rewired graph   0.179    0.0042 (27 df)  gate auth - none      −0.0098 [−0.0169, −0.0032]  -5%       -2.3 [-4.2, -0.7]

  Neural, rewired graph   0.179    0.0042 (27 df)  gate auth - roots     −0.0007 [−0.0065, +0.0051]  -0%       -0.2 [-1.5, +1.2]

  Neural, rewired graph   0.179    0.0042 (27 df)  gate auth - dp        −0.0017 [−0.0076, +0.0039]  -1%       -0.4 [-1.8, +0.9]

  Neural, rewired graph   0.179    0.0042 (27 df)  gate auth - random    −0.0105 [−0.0161, −0.0047]  -6%       -2.5 [-4.0, -1.1]
  ------------------------------------------------------------------------------------------------------------------------------

## Junyi, subsample 1

*Junyi, subsample 1.* 1190 decision points of 400 test learners. PA-PFA prerequisite weights (pass, attempt): fitted on all training learners +0.282, -0.041; refitted outside the subsample +0.269, -0.036. Share of the judge's values explained by KC: PA-PFA, α = 0 V 0.96, PA-PFA, α = 0 P 0.84, PA-PFA, α = 1 V 0.96, PA-PFA, α = 1 P 0.84, PA-PFA, α = 6 V 0.98, PA-PFA, α = 6 P 0.83, PA-PFA refitted, α = 0 V 0.96, PA-PFA refitted, α = 0 P 0.82, PA-PFA refitted, α = 1 V 0.96, PA-PFA refitted, α = 1 P 0.82, PA-PFA refitted, α = 6 V 0.98, PA-PFA refitted, α = 6 P 0.81, Neural, ∅ V 0.56, Neural, ∅ P 0.57, Neural, authored graph V 0.60, Neural, authored graph P 0.59.

First-attempt AUC of the decision models: empty|0 0.7842, empty|1 0.7717, empty|2 0.7811, map_emb|0 0.7917, map_emb|1 0.7867, map_emb|2 0.7949, map_dp_emb|0 0.7877, map_dp_emb|1 0.7806, map_dp_emb|2 0.7882, anc_empty|0 0.8070, anc_empty|1 0.8071, anc_empty|2 0.8098, anc_map_emb|0 0.8080, anc_map_emb|1 0.8075, anc_map_emb|2 0.8108, anc_map_dp_emb|0 0.8083, anc_map_dp_emb|1 0.8072, anc_map_dp_emb|2 0.8091.

**Table S33.2b-gain-anchors** Junyi, subsample 1, gain rule: mean loss of the anchors

  ----------------------------------------------------------------------
  Judge                   random  kc_rate_rule  largest_gamma  reference
  ----------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0           0.161   0.154         0.143          0.056

  PA-PFA, α = 1           0.167   0.163         0.151          0.062

  PA-PFA, α = 6           0.203   0.209         0.194          0.093

  PA-PFA refitted, α = 0  0.162   0.153         0.157          0.078

  PA-PFA refitted, α = 1  0.168   0.161         0.164          0.083

  PA-PFA refitted, α = 6  0.198   0.200         0.202          0.110

  Neural, ∅               0.261   0.271         0.247          0.190

  Neural, authored graph  0.216   0.189         0.216          0.118
  ----------------------------------------------------------------------

**Table S33.2b-gain-probe** Junyi, subsample 1, gain rule, probe

  -----------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.139    0.0074 (6 df)  input auth - empty    −0.0079 [−0.0130, −0.0034]  -6%       -1.1 [-2.1, -0.3]

  PA-PFA, α = 0           0.139    0.0074 (6 df)  input auth - rewired  +0.0045 [−0.0058, +0.0172]  +3%       +0.6 [-0.8, +2.4]

  PA-PFA, α = 0           0.139    0.0074 (6 df)  gate auth - none      +0.0066 [−0.0013, +0.0145]  +5%       +0.9 [-0.2, +2.2]

  PA-PFA, α = 0           0.139    0.0074 (6 df)  gate auth - roots     −0.0004 [−0.0105, +0.0098]  -0%       -0.1 [-1.5, +1.3]

  PA-PFA, α = 0           0.139    0.0074 (6 df)  gate auth - dp        +0.0003 [−0.0101, +0.0103]  +0%       +0.0 [-1.5, +1.4]

  PA-PFA, α = 0           0.139    0.0074 (6 df)  gate auth - random    +0.0086 [+0.0014, +0.0171]  +6%       +1.2 [+0.1, +2.6]

  PA-PFA, α = 1           0.148    0.0060 (6 df)  input auth - empty    −0.0051 [−0.0126, +0.0016]  -3%       -0.9 [-2.3, +0.2]

  PA-PFA, α = 1           0.148    0.0060 (6 df)  input auth - rewired  +0.0032 [−0.0047, +0.0117]  +2%       +0.5 [-0.8, +2.1]

  PA-PFA, α = 1           0.148    0.0060 (6 df)  gate auth - none      −0.0004 [−0.0094, +0.0087]  -0%       -0.1 [-1.7, +1.5]

  PA-PFA, α = 1           0.148    0.0060 (6 df)  gate auth - roots     −0.0004 [−0.0112, +0.0105]  -0%       -0.1 [-1.9, +1.8]

  PA-PFA, α = 1           0.148    0.0060 (6 df)  gate auth - dp        +0.0001 [−0.0109, +0.0108]  +0%       +0.0 [-1.9, +1.8]

  PA-PFA, α = 1           0.148    0.0060 (6 df)  gate auth - random    +0.0020 [−0.0063, +0.0113]  +1%       +0.3 [-1.0, +2.0]

  PA-PFA, α = 6           0.196    0.0169 (6 df)  input auth - empty    +0.0097 [−0.0110, +0.0288]  +5%       +0.6 [-0.7, +1.9]

  PA-PFA, α = 6           0.196    0.0169 (6 df)  input auth - rewired  −0.0041 [−0.0274, +0.0218]  -2%       -0.2 [-1.6, +1.3]

  PA-PFA, α = 6           0.196    0.0169 (6 df)  gate auth - none      −0.0363 [−0.0530, −0.0202]  -19%      -2.1 [-3.9, -0.8]

  PA-PFA, α = 6           0.196    0.0169 (6 df)  gate auth - roots     +0.0007 [−0.0143, +0.0155]  +0%       +0.0 [-0.9, +0.9]

  PA-PFA, α = 6           0.196    0.0169 (6 df)  gate auth - dp        −0.0001 [−0.0149, +0.0149]  -0%       -0.0 [-1.0, +0.9]

  PA-PFA, α = 6           0.196    0.0169 (6 df)  gate auth - random    −0.0313 [−0.0465, −0.0162]  -16%      -1.8 [-3.4, -0.6]

  PA-PFA refitted, α = 0  0.144    0.0076 (6 df)  input auth - empty    −0.0127 [−0.0194, −0.0067]  -9%       -1.7 [-3.2, -0.6]

  PA-PFA refitted, α = 0  0.144    0.0076 (6 df)  input auth - rewired  +0.0011 [−0.0104, +0.0130]  +1%       +0.1 [-1.4, +1.8]

  PA-PFA refitted, α = 0  0.144    0.0076 (6 df)  gate auth - none      +0.0092 [−0.0057, +0.0277]  +6%       +1.2 [-0.8, +3.8]

  PA-PFA refitted, α = 0  0.144    0.0076 (6 df)  gate auth - roots     −0.0006 [−0.0229, +0.0217]  -0%       -0.1 [-3.1, +3.1]

  PA-PFA refitted, α = 0  0.144    0.0076 (6 df)  gate auth - dp        +0.0003 [−0.0228, +0.0232]  +0%       +0.0 [-3.1, +3.1]

  PA-PFA refitted, α = 0  0.144    0.0076 (6 df)  gate auth - random    +0.0110 [−0.0034, +0.0289]  +8%       +1.4 [-0.4, +4.2]

  PA-PFA refitted, α = 1  0.151    0.0063 (6 df)  input auth - empty    −0.0102 [−0.0187, −0.0027]  -7%       -1.6 [-3.5, -0.3]

  PA-PFA refitted, α = 1  0.151    0.0063 (6 df)  input auth - rewired  −0.0004 [−0.0100, +0.0087]  -0%       -0.1 [-1.6, +1.4]

  PA-PFA refitted, α = 1  0.151    0.0063 (6 df)  gate auth - none      +0.0030 [−0.0121, +0.0211]  +2%       +0.5 [-2.1, +3.4]

  PA-PFA refitted, α = 1  0.151    0.0063 (6 df)  gate auth - roots     −0.0005 [−0.0225, +0.0213]  -0%       -0.1 [-3.7, +3.7]

  PA-PFA refitted, α = 1  0.151    0.0063 (6 df)  gate auth - dp        +0.0001 [−0.0225, +0.0226]  +0%       +0.0 [-3.6, +3.7]

  PA-PFA refitted, α = 1  0.151    0.0063 (6 df)  gate auth - random    +0.0052 [−0.0097, +0.0221]  +3%       +0.8 [-1.5, +3.8]

  PA-PFA refitted, α = 6  0.192    0.0155 (6 df)  input auth - empty    +0.0028 [−0.0163, +0.0207]  +1%       +0.2 [-1.2, +1.4]

  PA-PFA refitted, α = 6  0.192    0.0155 (6 df)  input auth - rewired  −0.0082 [−0.0307, +0.0163]  -4%       -0.5 [-2.1, +1.0]

  PA-PFA refitted, α = 6  0.192    0.0155 (6 df)  gate auth - none      −0.0287 [−0.0460, −0.0120]  -15%      -1.8 [-3.5, -0.6]

  PA-PFA refitted, α = 6  0.192    0.0155 (6 df)  gate auth - roots     +0.0003 [−0.0199, +0.0203]  +0%       +0.0 [-1.3, +1.4]

  PA-PFA refitted, α = 6  0.192    0.0155 (6 df)  gate auth - dp        −0.0001 [−0.0204, +0.0195]  -0%       -0.0 [-1.3, +1.3]

  PA-PFA refitted, α = 6  0.192    0.0155 (6 df)  gate auth - random    −0.0240 [−0.0412, −0.0079]  -13%      -1.5 [-3.2, -0.4]

  Neural, ∅               0.202    0.0273 (6 df)  input auth - empty    −0.0817 [−0.1144, −0.0466]  -40%      -3.0 [-5.3, -1.1]

  Neural, ∅               0.202    0.0273 (6 df)  input auth - rewired  −0.0437 [−0.0772, −0.0107]  -22%      -1.6 [-3.4, -0.3]

  Neural, ∅               0.202    0.0273 (6 df)  gate auth - none      +0.0476 [+0.0091, +0.0881]  +24%      +1.7 [+0.2, +3.8]

  Neural, ∅               0.202    0.0273 (6 df)  gate auth - roots     −0.0011 [−0.0392, +0.0373]  -1%       -0.0 [-1.4, +1.4]

  Neural, ∅               0.202    0.0273 (6 df)  gate auth - dp        −0.0008 [−0.0396, +0.0374]  -0%       -0.0 [-1.4, +1.4]

  Neural, ∅               0.202    0.0273 (6 df)  gate auth - random    +0.0278 [−0.0007, +0.0570]  +14%      +1.0 [-0.0, +2.4]

  Neural, authored graph  0.172    0.0233 (6 df)  input auth - empty    −0.0737 [−0.1082, −0.0379]  -43%      -3.2 [-5.8, -1.1]

  Neural, authored graph  0.172    0.0233 (6 df)  input auth - rewired  −0.0496 [−0.0754, −0.0225]  -29%      -2.1 [-4.0, -0.7]

  Neural, authored graph  0.172    0.0233 (6 df)  gate auth - none      +0.0435 [+0.0149, +0.0731]  +25%      +1.9 [+0.5, +3.8]

  Neural, authored graph  0.172    0.0233 (6 df)  gate auth - roots     −0.0014 [−0.0207, +0.0182]  -1%       -0.1 [-0.9, +0.8]

  Neural, authored graph  0.172    0.0233 (6 df)  gate auth - dp        −0.0016 [−0.0209, +0.0181]  -1%       -0.1 [-0.9, +0.8]

  Neural, authored graph  0.172    0.0233 (6 df)  gate auth - random    +0.0294 [+0.0136, +0.0457]  +17%      +1.3 [+0.4, +2.4]
  -----------------------------------------------------------------------------------------------------------------------------

**Table S33.2b-gain-anchored** Junyi, subsample 1, gain rule, anchored

  -----------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.076    0.0150 (6 df)  input auth - empty    +0.0441 [+0.0250, +0.0667]  +58%      +2.9 [+1.1, +5.2]

  PA-PFA, α = 0           0.076    0.0150 (6 df)  input auth - rewired  +0.0161 [−0.0032, +0.0390]  +21%      +1.1 [-0.2, +3.0]

  PA-PFA, α = 0           0.076    0.0150 (6 df)  gate auth - none      +0.0404 [+0.0074, +0.0655]  +53%      +2.7 [+0.4, +5.3]

  PA-PFA, α = 0           0.076    0.0150 (6 df)  gate auth - roots     −0.0014 [−0.0373, +0.0346]  -2%       -0.1 [-3.0, +2.6]

  PA-PFA, α = 0           0.076    0.0150 (6 df)  gate auth - dp        −0.0014 [−0.0368, +0.0339]  -2%       -0.1 [-2.9, +2.5]

  PA-PFA, α = 0           0.076    0.0150 (6 df)  gate auth - random    +0.0250 [−0.0093, +0.0449]  +33%      +1.7 [-0.5, +3.9]

  PA-PFA, α = 1           0.083    0.0144 (6 df)  input auth - empty    +0.0476 [+0.0290, +0.0678]  +57%      +3.3 [+1.3, +5.7]

  PA-PFA, α = 1           0.083    0.0144 (6 df)  input auth - rewired  +0.0137 [−0.0059, +0.0351]  +16%      +1.0 [-0.4, +2.8]

  PA-PFA, α = 1           0.083    0.0144 (6 df)  gate auth - none      +0.0408 [+0.0081, +0.0650]  +49%      +2.8 [+0.5, +5.5]

  PA-PFA, α = 1           0.083    0.0144 (6 df)  gate auth - roots     −0.0013 [−0.0370, +0.0344]  -2%       -0.1 [-3.1, +2.7]

  PA-PFA, α = 1           0.083    0.0144 (6 df)  gate auth - dp        −0.0014 [−0.0363, +0.0337]  -2%       -0.1 [-3.0, +2.6]

  PA-PFA, α = 1           0.083    0.0144 (6 df)  gate auth - random    +0.0230 [−0.0110, +0.0436]  +28%      +1.6 [-0.6, +3.9]

  PA-PFA, α = 6           0.121    0.0230 (6 df)  input auth - empty    +0.0660 [+0.0386, +0.0917]  +54%      +2.9 [+1.1, +5.1]

  PA-PFA, α = 6           0.121    0.0230 (6 df)  input auth - rewired  +0.0013 [−0.0333, +0.0343]  +1%       +0.1 [-1.4, +1.6]

  PA-PFA, α = 6           0.121    0.0230 (6 df)  gate auth - none      +0.0421 [+0.0094, +0.0681]  +35%      +1.8 [+0.3, +3.6]

  PA-PFA, α = 6           0.121    0.0230 (6 df)  gate auth - roots     −0.0003 [−0.0343, +0.0342]  -0%       -0.0 [-1.7, +1.6]

  PA-PFA, α = 6           0.121    0.0230 (6 df)  gate auth - dp        −0.0004 [−0.0338, +0.0334]  -0%       -0.0 [-1.7, +1.6]

  PA-PFA, α = 6           0.121    0.0230 (6 df)  gate auth - random    +0.0134 [−0.0190, +0.0416]  +11%      +0.6 [-0.8, +2.0]

  PA-PFA refitted, α = 0  0.094    0.0157 (6 df)  input auth - empty    +0.0383 [+0.0183, +0.0601]  +41%      +2.4 [+0.9, +4.5]

  PA-PFA refitted, α = 0  0.094    0.0157 (6 df)  input auth - rewired  +0.0197 [−0.0006, +0.0425]  +21%      +1.3 [-0.0, +3.2]

  PA-PFA refitted, α = 0  0.094    0.0157 (6 df)  gate auth - none      +0.0434 [+0.0140, +0.0676]  +46%      +2.8 [+0.7, +5.3]

  PA-PFA refitted, α = 0  0.094    0.0157 (6 df)  gate auth - roots     −0.0015 [−0.0336, +0.0305]  -2%       -0.1 [-2.5, +2.2]

  PA-PFA refitted, α = 0  0.094    0.0157 (6 df)  gate auth - dp        −0.0012 [−0.0329, +0.0303]  -1%       -0.1 [-2.5, +2.2]

  PA-PFA refitted, α = 0  0.094    0.0157 (6 df)  gate auth - random    +0.0273 [−0.0025, +0.0462]  +29%      +1.7 [-0.1, +3.7]

  PA-PFA refitted, α = 1  0.100    0.0152 (6 df)  input auth - empty    +0.0412 [+0.0227, +0.0609]  +41%      +2.7 [+1.0, +4.8]

  PA-PFA refitted, α = 1  0.100    0.0152 (6 df)  input auth - rewired  +0.0177 [−0.0037, +0.0401]  +18%      +1.2 [-0.2, +3.1]

  PA-PFA refitted, α = 1  0.100    0.0152 (6 df)  gate auth - none      +0.0436 [+0.0145, +0.0662]  +44%      +2.9 [+0.8, +5.4]

  PA-PFA refitted, α = 1  0.100    0.0152 (6 df)  gate auth - roots     −0.0015 [−0.0331, +0.0301]  -1%       -0.1 [-2.6, +2.2]

  PA-PFA refitted, α = 1  0.100    0.0152 (6 df)  gate auth - dp        −0.0012 [−0.0325, +0.0300]  -1%       -0.1 [-2.5, +2.2]

  PA-PFA refitted, α = 1  0.100    0.0152 (6 df)  gate auth - random    +0.0255 [−0.0041, +0.0442]  +26%      +1.7 [-0.2, +3.7]

  PA-PFA refitted, α = 6  0.132    0.0211 (6 df)  input auth - empty    +0.0564 [+0.0346, +0.0739]  +43%      +2.7 [+1.1, +4.6]

  PA-PFA refitted, α = 6  0.132    0.0211 (6 df)  input auth - rewired  +0.0068 [−0.0270, +0.0393]  +5%       +0.3 [-1.2, +2.0]

  PA-PFA refitted, α = 6  0.132    0.0211 (6 df)  gate auth - none      +0.0441 [+0.0172, +0.0625]  +33%      +2.1 [+0.7, +3.8]

  PA-PFA refitted, α = 6  0.132    0.0211 (6 df)  gate auth - roots     −0.0005 [−0.0305, +0.0296]  -0%       -0.0 [-1.6, +1.5]

  PA-PFA refitted, α = 6  0.132    0.0211 (6 df)  gate auth - dp        −0.0003 [−0.0298, +0.0295]  -0%       -0.0 [-1.6, +1.5]

  PA-PFA refitted, α = 6  0.132    0.0211 (6 df)  gate auth - random    +0.0164 [−0.0120, +0.0402]  +12%      +0.8 [-0.5, +2.2]

  Neural, ∅               0.178    0.0312 (6 df)  input auth - empty    −0.0200 [−0.0643, +0.0271]  -11%      -0.6 [-2.3, +0.9]

  Neural, ∅               0.178    0.0312 (6 df)  input auth - rewired  +0.0401 [+0.0031, +0.0804]  +23%      +1.3 [+0.1, +3.0]

  Neural, ∅               0.178    0.0312 (6 df)  gate auth - none      +0.0972 [+0.0731, +0.1357]  +55%      +3.1 [+1.3, +5.5]

  Neural, ∅               0.178    0.0312 (6 df)  gate auth - roots     −0.0021 [−0.0074, +0.0034]  -1%       -0.1 [-0.3, +0.1]

  Neural, ∅               0.178    0.0312 (6 df)  gate auth - dp        −0.0009 [−0.0064, +0.0049]  -0%       -0.0 [-0.2, +0.2]

  Neural, ∅               0.178    0.0312 (6 df)  gate auth - random    +0.0623 [+0.0534, +0.0720]  +35%      +2.0 [+0.9, +3.2]

  Neural, authored graph  0.133    0.0231 (6 df)  input auth - empty    −0.0088 [−0.0457, +0.0273]  -7%       -0.4 [-2.1, +1.2]

  Neural, authored graph  0.133    0.0231 (6 df)  input auth - rewired  +0.0312 [+0.0017, +0.0580]  +23%      +1.3 [+0.1, +3.0]

  Neural, authored graph  0.133    0.0231 (6 df)  gate auth - none      +0.1102 [+0.0844, +0.1362]  +83%      +4.8 [+2.0, +7.9]

  Neural, authored graph  0.133    0.0231 (6 df)  gate auth - roots     −0.0024 [−0.0137, +0.0089]  -2%       -0.1 [-0.7, +0.4]

  Neural, authored graph  0.133    0.0231 (6 df)  gate auth - dp        +0.0001 [−0.0118, +0.0126]  +0%       +0.0 [-0.6, +0.6]

  Neural, authored graph  0.133    0.0231 (6 df)  gate auth - random    +0.0739 [+0.0614, +0.0855]  +55%      +3.2 [+1.4, +5.1]
  -----------------------------------------------------------------------------------------------------------------------------

**Table S33.2b-target-anchors** Junyi, subsample 1, target rule: mean loss of the anchors

  ----------------------------------------------------------------------
  Judge                   random  kc_rate_rule  largest_gamma  reference
  ----------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0           0.151   0.070         0.443          0.070

  PA-PFA, α = 1           0.151   0.070         0.443          0.070

  PA-PFA, α = 6           0.151   0.071         0.442          0.071

  PA-PFA refitted, α = 0  0.146   0.069         0.462          0.087

  PA-PFA refitted, α = 1  0.146   0.069         0.462          0.087

  PA-PFA refitted, α = 6  0.147   0.070         0.461          0.088

  Neural, ∅               0.222   0.185         0.378          0.191

  Neural, authored graph  0.235   0.221         0.448          0.218
  ----------------------------------------------------------------------

**Table S33.2b-target-probe** Junyi, subsample 1, target rule, probe

  -----------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.136    0.0043 (6 df)  input auth - empty    −0.0038 [−0.0126, +0.0045]  -3%       -0.9 [-3.1, +1.0]

  PA-PFA, α = 0           0.136    0.0043 (6 df)  input auth - rewired  −0.0042 [−0.0114, +0.0035]  -3%       -1.0 [-3.0, +0.8]

  PA-PFA, α = 0           0.136    0.0043 (6 df)  gate auth - none      −0.0129 [−0.0238, −0.0018]  -9%       -3.0 [-6.3, -0.3]

  PA-PFA, α = 0           0.136    0.0043 (6 df)  gate auth - roots     −0.0001 [−0.0112, +0.0122]  -0%       -0.0 [-2.7, +2.8]

  PA-PFA, α = 0           0.136    0.0043 (6 df)  gate auth - dp        −0.0002 [−0.0130, +0.0128]  -0%       -0.0 [-2.8, +3.0]

  PA-PFA, α = 0           0.136    0.0043 (6 df)  gate auth - random    −0.0134 [−0.0237, −0.0023]  -10%      -3.1 [-6.6, -0.4]

  PA-PFA, α = 1           0.136    0.0044 (6 df)  input auth - empty    −0.0038 [−0.0126, +0.0044]  -3%       -0.9 [-3.1, +1.0]

  PA-PFA, α = 1           0.136    0.0044 (6 df)  input auth - rewired  −0.0043 [−0.0114, +0.0035]  -3%       -1.0 [-3.0, +0.8]

  PA-PFA, α = 1           0.136    0.0044 (6 df)  gate auth - none      −0.0129 [−0.0238, −0.0018]  -10%      -3.0 [-6.3, -0.3]

  PA-PFA, α = 1           0.136    0.0044 (6 df)  gate auth - roots     −0.0002 [−0.0113, +0.0121]  -0%       -0.0 [-2.7, +2.8]

  PA-PFA, α = 1           0.136    0.0044 (6 df)  gate auth - dp        −0.0003 [−0.0129, +0.0126]  -0%       -0.1 [-2.8, +2.9]

  PA-PFA, α = 1           0.136    0.0044 (6 df)  gate auth - random    −0.0135 [−0.0237, −0.0023]  -10%      -3.1 [-6.5, -0.4]

  PA-PFA, α = 6           0.136    0.0044 (6 df)  input auth - empty    −0.0035 [−0.0123, +0.0044]  -3%       -0.8 [-2.9, +1.1]

  PA-PFA, α = 6           0.136    0.0044 (6 df)  input auth - rewired  −0.0043 [−0.0116, +0.0037]  -3%       -1.0 [-2.9, +0.8]

  PA-PFA, α = 6           0.136    0.0044 (6 df)  gate auth - none      −0.0109 [−0.0215, +0.0001]  -8%       -2.5 [-5.5, +0.0]

  PA-PFA, α = 6           0.136    0.0044 (6 df)  gate auth - roots     +0.0022 [−0.0089, +0.0143]  +2%       +0.5 [-2.0, +3.3]

  PA-PFA, α = 6           0.136    0.0044 (6 df)  gate auth - dp        +0.0021 [−0.0105, +0.0145]  +2%       +0.5 [-2.2, +3.4]

  PA-PFA, α = 6           0.136    0.0044 (6 df)  gate auth - random    −0.0116 [−0.0214, −0.0007]  -9%       -2.6 [-5.7, -0.1]

  PA-PFA refitted, α = 0  0.134    0.0041 (6 df)  input auth - empty    −0.0040 [−0.0123, +0.0040]  -3%       -1.0 [-3.2, +1.0]

  PA-PFA refitted, α = 0  0.134    0.0041 (6 df)  input auth - rewired  −0.0033 [−0.0101, +0.0040]  -2%       -0.8 [-2.8, +0.9]

  PA-PFA refitted, α = 0  0.134    0.0041 (6 df)  gate auth - none      −0.0124 [−0.0226, −0.0020]  -9%       -3.0 [-6.4, -0.4]

  PA-PFA refitted, α = 0  0.134    0.0041 (6 df)  gate auth - roots     +0.0000 [−0.0097, +0.0110]  +0%       +0.0 [-2.5, +2.7]

  PA-PFA refitted, α = 0  0.134    0.0041 (6 df)  gate auth - dp        +0.0002 [−0.0113, +0.0118]  +0%       +0.1 [-2.6, +2.9]

  PA-PFA refitted, α = 0  0.134    0.0041 (6 df)  gate auth - random    −0.0125 [−0.0215, −0.0023]  -9%       -3.1 [-6.3, -0.5]

  PA-PFA refitted, α = 1  0.134    0.0041 (6 df)  input auth - empty    −0.0040 [−0.0122, +0.0039]  -3%       -1.0 [-3.2, +1.0]

  PA-PFA refitted, α = 1  0.134    0.0041 (6 df)  input auth - rewired  −0.0034 [−0.0103, +0.0040]  -3%       -0.8 [-2.8, +0.9]

  PA-PFA refitted, α = 1  0.134    0.0041 (6 df)  gate auth - none      −0.0126 [−0.0225, −0.0022]  -9%       -3.1 [-6.4, -0.5]

  PA-PFA refitted, α = 1  0.134    0.0041 (6 df)  gate auth - roots     −0.0001 [−0.0100, +0.0107]  -0%       -0.0 [-2.5, +2.6]

  PA-PFA refitted, α = 1  0.134    0.0041 (6 df)  gate auth - dp        −0.0000 [−0.0114, +0.0116]  -0%       -0.0 [-2.6, +2.7]

  PA-PFA refitted, α = 1  0.134    0.0041 (6 df)  gate auth - random    −0.0127 [−0.0215, −0.0026]  -9%       -3.1 [-6.3, -0.5]

  PA-PFA refitted, α = 6  0.134    0.0041 (6 df)  input auth - empty    −0.0036 [−0.0118, +0.0043]  -3%       -0.9 [-3.1, +1.1]

  PA-PFA refitted, α = 6  0.134    0.0041 (6 df)  input auth - rewired  −0.0034 [−0.0103, +0.0041]  -3%       -0.8 [-2.8, +0.9]

  PA-PFA refitted, α = 6  0.134    0.0041 (6 df)  gate auth - none      −0.0106 [−0.0207, −0.0006]  -8%       -2.6 [-5.7, -0.1]

  PA-PFA refitted, α = 6  0.134    0.0041 (6 df)  gate auth - roots     +0.0021 [−0.0080, +0.0132]  +2%       +0.5 [-1.9, +3.2]

  PA-PFA refitted, α = 6  0.134    0.0041 (6 df)  gate auth - dp        +0.0022 [−0.0091, +0.0137]  +2%       +0.5 [-2.0, +3.4]

  PA-PFA refitted, α = 6  0.134    0.0041 (6 df)  gate auth - random    −0.0109 [−0.0194, −0.0008]  -8%       -2.6 [-5.6, -0.2]

  Neural, ∅               0.192    0.0067 (6 df)  input auth - empty    −0.0065 [−0.0196, +0.0059]  -3%       -1.0 [-3.4, +0.9]

  Neural, ∅               0.192    0.0067 (6 df)  input auth - rewired  −0.0113 [−0.0250, +0.0021]  -6%       -1.7 [-4.1, +0.3]

  Neural, ∅               0.192    0.0067 (6 df)  gate auth - none      +0.0172 [+0.0030, +0.0312]  +9%       +2.6 [+0.4, +5.4]

  Neural, ∅               0.192    0.0067 (6 df)  gate auth - roots     −0.0010 [−0.0185, +0.0166]  -0%       -0.1 [-2.8, +2.5]

  Neural, ∅               0.192    0.0067 (6 df)  gate auth - dp        −0.0002 [−0.0192, +0.0180]  -0%       -0.0 [-2.7, +2.7]

  Neural, ∅               0.192    0.0067 (6 df)  gate auth - random    +0.0133 [−0.0035, +0.0301]  +7%       +2.0 [-0.5, +5.0]

  Neural, authored graph  0.208    0.0096 (6 df)  input auth - empty    −0.0135 [−0.0320, +0.0023]  -6%       -1.4 [-3.8, +0.2]

  Neural, authored graph  0.208    0.0096 (6 df)  input auth - rewired  −0.0151 [−0.0324, +0.0005]  -7%       -1.6 [-3.8, +0.0]

  Neural, authored graph  0.208    0.0096 (6 df)  gate auth - none      +0.0086 [−0.0067, +0.0228]  +4%       +0.9 [-0.7, +2.7]

  Neural, authored graph  0.208    0.0096 (6 df)  gate auth - roots     −0.0010 [−0.0181, +0.0168]  -0%       -0.1 [-1.9, +1.7]

  Neural, authored graph  0.208    0.0096 (6 df)  gate auth - dp        +0.0008 [−0.0172, +0.0180]  +0%       +0.1 [-1.8, +2.1]

  Neural, authored graph  0.208    0.0096 (6 df)  gate auth - random    +0.0046 [−0.0118, +0.0200]  +2%       +0.5 [-1.2, +2.2]
  -----------------------------------------------------------------------------------------------------------------------------

**Table S33.2b-target-anchored** Junyi, subsample 1, target rule, anchored

  -----------------------------------------------------------------------------------------------------------------------------
  Judge                   Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0           0.086    0.0044 (6 df)  input auth - empty    +0.0025 [−0.0053, +0.0103]  +3%       +0.6 [-1.2, +2.6]

  PA-PFA, α = 0           0.086    0.0044 (6 df)  input auth - rewired  −0.0031 [−0.0098, +0.0036]  -4%       -0.7 [-2.5, +0.8]

  PA-PFA, α = 0           0.086    0.0044 (6 df)  gate auth - none      −0.0043 [−0.0140, +0.0048]  -5%       -1.0 [-3.6, +1.1]

  PA-PFA, α = 0           0.086    0.0044 (6 df)  gate auth - roots     −0.0007 [−0.0111, +0.0096]  -1%       -0.1 [-2.7, +2.2]

  PA-PFA, α = 0           0.086    0.0044 (6 df)  gate auth - dp        −0.0004 [−0.0112, +0.0104]  -0%       -0.1 [-2.7, +2.3]

  PA-PFA, α = 0           0.086    0.0044 (6 df)  gate auth - random    −0.0067 [−0.0159, +0.0018]  -8%       -1.5 [-4.1, +0.4]

  PA-PFA, α = 1           0.086    0.0043 (6 df)  input auth - empty    +0.0027 [−0.0051, +0.0104]  +3%       +0.6 [-1.1, +2.7]

  PA-PFA, α = 1           0.086    0.0043 (6 df)  input auth - rewired  −0.0030 [−0.0097, +0.0036]  -4%       -0.7 [-2.5, +0.8]

  PA-PFA, α = 1           0.086    0.0043 (6 df)  gate auth - none      −0.0040 [−0.0135, +0.0050]  -5%       -0.9 [-3.6, +1.1]

  PA-PFA, α = 1           0.086    0.0043 (6 df)  gate auth - roots     −0.0005 [−0.0108, +0.0095]  -1%       -0.1 [-2.7, +2.2]

  PA-PFA, α = 1           0.086    0.0043 (6 df)  gate auth - dp        −0.0002 [−0.0108, +0.0104]  -0%       -0.0 [-2.6, +2.4]

  PA-PFA, α = 1           0.086    0.0043 (6 df)  gate auth - random    −0.0065 [−0.0157, +0.0016]  -8%       -1.5 [-4.1, +0.3]

  PA-PFA, α = 6           0.086    0.0044 (6 df)  input auth - empty    +0.0028 [−0.0050, +0.0104]  +3%       +0.6 [-1.1, +2.7]

  PA-PFA, α = 6           0.086    0.0044 (6 df)  input auth - rewired  −0.0027 [−0.0092, +0.0038]  -3%       -0.6 [-2.3, +0.8]

  PA-PFA, α = 6           0.086    0.0044 (6 df)  gate auth - none      −0.0002 [−0.0096, +0.0085]  -0%       -0.0 [-2.2, +1.9]

  PA-PFA, α = 6           0.086    0.0044 (6 df)  gate auth - roots     +0.0041 [−0.0055, +0.0137]  +5%       +0.9 [-1.3, +3.3]

  PA-PFA, α = 6           0.086    0.0044 (6 df)  gate auth - dp        +0.0043 [−0.0059, +0.0145]  +5%       +1.0 [-1.3, +3.4]

  PA-PFA, α = 6           0.086    0.0044 (6 df)  gate auth - random    −0.0026 [−0.0112, +0.0050]  -3%       -0.6 [-2.7, +1.1]

  PA-PFA refitted, α = 0  0.096    0.0040 (6 df)  input auth - empty    +0.0018 [−0.0058, +0.0092]  +2%       +0.5 [-1.4, +2.6]

  PA-PFA refitted, α = 0  0.096    0.0040 (6 df)  input auth - rewired  −0.0032 [−0.0100, +0.0033]  -3%       -0.8 [-2.8, +0.8]

  PA-PFA refitted, α = 0  0.096    0.0040 (6 df)  gate auth - none      −0.0107 [−0.0209, −0.0015]  -11%      -2.7 [-6.1, -0.3]

  PA-PFA refitted, α = 0  0.096    0.0040 (6 df)  gate auth - roots     −0.0002 [−0.0113, +0.0105]  -0%       -0.1 [-3.1, +2.7]

  PA-PFA refitted, α = 0  0.096    0.0040 (6 df)  gate auth - dp        −0.0002 [−0.0117, +0.0117]  -0%       -0.1 [-3.1, +2.8]

  PA-PFA refitted, α = 0  0.096    0.0040 (6 df)  gate auth - random    −0.0134 [−0.0231, −0.0046]  -14%      -3.4 [-6.9, -0.9]

  PA-PFA refitted, α = 1  0.095    0.0039 (6 df)  input auth - empty    +0.0020 [−0.0054, +0.0092]  +2%       +0.5 [-1.4, +2.7]

  PA-PFA refitted, α = 1  0.095    0.0039 (6 df)  input auth - rewired  −0.0031 [−0.0099, +0.0032]  -3%       -0.8 [-2.8, +0.8]

  PA-PFA refitted, α = 1  0.095    0.0039 (6 df)  gate auth - none      −0.0109 [−0.0210, −0.0016]  -11%      -2.8 [-6.3, -0.3]

  PA-PFA refitted, α = 1  0.095    0.0039 (6 df)  gate auth - roots     −0.0005 [−0.0117, +0.0102]  -1%       -0.1 [-3.2, +2.7]

  PA-PFA refitted, α = 1  0.095    0.0039 (6 df)  gate auth - dp        −0.0005 [−0.0118, +0.0115]  -1%       -0.1 [-3.3, +2.8]

  PA-PFA refitted, α = 1  0.095    0.0039 (6 df)  gate auth - random    −0.0136 [−0.0233, −0.0049]  -14%      -3.5 [-7.2, -1.0]

  PA-PFA refitted, α = 6  0.096    0.0040 (6 df)  input auth - empty    +0.0020 [−0.0053, +0.0094]  +2%       +0.5 [-1.4, +2.5]

  PA-PFA refitted, α = 6  0.096    0.0040 (6 df)  input auth - rewired  −0.0029 [−0.0095, +0.0034]  -3%       -0.7 [-2.7, +0.8]

  PA-PFA refitted, α = 6  0.096    0.0040 (6 df)  gate auth - none      −0.0077 [−0.0173, +0.0012]  -8%       -1.9 [-5.0, +0.3]

  PA-PFA refitted, α = 6  0.096    0.0040 (6 df)  gate auth - roots     +0.0034 [−0.0071, +0.0136]  +4%       +0.9 [-1.8, +3.6]

  PA-PFA refitted, α = 6  0.096    0.0040 (6 df)  gate auth - dp        +0.0034 [−0.0073, +0.0146]  +4%       +0.9 [-1.9, +3.8]

  PA-PFA refitted, α = 6  0.096    0.0040 (6 df)  gate auth - random    −0.0103 [−0.0191, −0.0022]  -11%      -2.6 [-5.8, -0.4]

  Neural, ∅               0.182    0.0065 (6 df)  input auth - empty    −0.0049 [−0.0148, +0.0055]  -3%       -0.8 [-2.5, +0.9]

  Neural, ∅               0.182    0.0065 (6 df)  input auth - rewired  +0.0015 [−0.0111, +0.0134]  +1%       +0.2 [-1.7, +2.2]

  Neural, ∅               0.182    0.0065 (6 df)  gate auth - none      +0.0046 [−0.0050, +0.0150]  +3%       +0.7 [-0.8, +2.5]

  Neural, ∅               0.182    0.0065 (6 df)  gate auth - roots     −0.0003 [−0.0109, +0.0101]  -0%       -0.0 [-1.7, +1.6]

  Neural, ∅               0.182    0.0065 (6 df)  gate auth - dp        −0.0000 [−0.0102, +0.0102]  -0%       -0.0 [-1.5, +1.6]

  Neural, ∅               0.182    0.0065 (6 df)  gate auth - random    +0.0068 [−0.0015, +0.0164]  +4%       +1.1 [-0.2, +2.8]

  Neural, authored graph  0.195    0.0078 (6 df)  input auth - empty    −0.0104 [−0.0226, +0.0022]  -5%       -1.3 [-3.1, +0.3]

  Neural, authored graph  0.195    0.0078 (6 df)  input auth - rewired  −0.0037 [−0.0169, +0.0086]  -2%       -0.5 [-2.3, +1.1]

  Neural, authored graph  0.195    0.0078 (6 df)  gate auth - none      −0.0060 [−0.0174, +0.0041]  -3%       -0.8 [-2.5, +0.5]

  Neural, authored graph  0.195    0.0078 (6 df)  gate auth - roots     −0.0008 [−0.0055, +0.0041]  -0%       -0.1 [-0.7, +0.6]

  Neural, authored graph  0.195    0.0078 (6 df)  gate auth - dp        −0.0005 [−0.0060, +0.0049]  -0%       -0.1 [-0.7, +0.6]

  Neural, authored graph  0.195    0.0078 (6 df)  gate auth - random    −0.0034 [−0.0091, +0.0026]  -2%       -0.4 [-1.3, +0.3]
  -----------------------------------------------------------------------------------------------------------------------------

## DBE-KT22, subsample 0

*DBE-KT22, subsample 0.* 942 decision points of 227 test learners. PA-PFA prerequisite weights (pass, attempt): fitted on all training learners +0.246, +0.117; refitted outside the subsample +0.259, +0.008. Share of the judge's values explained by KC: PA-PFA, α = 0 V 0.97, PA-PFA, α = 0 P 0.78, PA-PFA, α = 1 V 0.97, PA-PFA, α = 1 P 0.78, PA-PFA, α = 6 V 0.94, PA-PFA, α = 6 P 0.77, PA-PFA refitted, α = 0 V 0.98, PA-PFA refitted, α = 0 P 0.77, PA-PFA refitted, α = 1 V 0.98, PA-PFA refitted, α = 1 P 0.77, PA-PFA refitted, α = 6 V 0.97, PA-PFA refitted, α = 6 P 0.76, Neural, ∅ V 0.52, Neural, ∅ P 0.40, Neural, authored graph V 0.53, Neural, authored graph P 0.43, Neural, rewired graph V 0.59, Neural, rewired graph P 0.40, Neural, undirected relations V 0.58, Neural, undirected relations P 0.42.

First-attempt AUC of the decision models: empty|0 0.8166, empty|1 0.8163, empty|2 0.8188, expert_emb|0 0.8147, expert_emb|1 0.8139, expert_emb|2 0.8134, expert_dp_emb|0 0.8170, expert_dp_emb|1 0.8166, expert_dp_emb|2 0.8136, sym_emb|0 0.8173, sym_emb|1 0.8164, sym_emb|2 0.8127, symrw_emb|0 0.8178, symrw_emb|1 0.8165, symrw_emb|2 0.8165, gkt_empty|0 0.7940, gkt_empty|1 0.7966, gkt_empty|2 0.7932, gkt_auth|0 0.7963, gkt_auth|1 0.7970, gkt_auth|2 0.7975, gkt_authdp|0 0.7826, gkt_authdp|1 0.7869, gkt_authdp|2 0.7817.

**Table S33.2c-gain-anchors** DBE-KT22, subsample 0, gain rule: mean loss of the anchors

  ----------------------------------------------------------------------------
  Judge                         random  kc_rate_rule  largest_gamma  reference
  ----------------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0                 0.464   0.432         0.001          0.032

  PA-PFA, α = 1                 0.529   0.485         0.001          0.067

  PA-PFA, α = 6                 0.826   0.734         0.016          0.241

  PA-PFA refitted, α = 0        0.465   0.444         0.001          0.074

  PA-PFA refitted, α = 1        0.469   0.447         0.001          0.076

  PA-PFA refitted, α = 6        0.489   0.464         0.001          0.088

  Neural, ∅                     0.242   0.273         0.178          0.193

  Neural, authored graph        0.232   0.267         0.124          0.136

  Neural, rewired graph         0.228   0.271         0.131          0.169

  Neural, undirected relations  0.254   0.308         0.125          0.144
  ----------------------------------------------------------------------------

**Table S33.2c-gain-probe** DBE-KT22, subsample 0, gain rule, probe

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.328    0.0431 (6 df)  input auth - empty    +0.0252 [−0.0434, +0.0951]  +8%       +0.6 [-0.9, +2.4]

  PA-PFA, α = 0                 0.328    0.0431 (6 df)  input auth - rewired  −0.0228 [−0.0383, −0.0083]  -7%       -0.5 [-1.0, -0.1]

  PA-PFA, α = 0                 0.328    0.0431 (6 df)  gate auth - none      +0.0573 [−0.0131, +0.1290]  +17%      +1.3 [-0.3, +3.5]

  PA-PFA, α = 0                 0.328    0.0431 (6 df)  gate auth - roots     −0.0010 [−0.0393, +0.0366]  -0%       -0.0 [-1.0, +1.0]

  PA-PFA, α = 0                 0.328    0.0431 (6 df)  gate auth - dp        −0.0286 [−0.0671, +0.0115]  -9%       -0.7 [-1.8, +0.2]

  PA-PFA, α = 0                 0.328    0.0431 (6 df)  gate auth - random    −0.0020 [−0.0398, +0.0296]  -1%       -0.0 [-1.0, +0.7]

  PA-PFA, α = 1                 0.403    0.0424 (6 df)  input auth - empty    +0.0230 [−0.0457, +0.0916]  +6%       +0.5 [-1.0, +2.3]

  PA-PFA, α = 1                 0.403    0.0424 (6 df)  input auth - rewired  −0.0256 [−0.0410, −0.0104]  -6%       -0.6 [-1.2, -0.2]

  PA-PFA, α = 1                 0.403    0.0424 (6 df)  gate auth - none      +0.0486 [−0.0223, +0.1205]  +12%      +1.1 [-0.5, +3.3]

  PA-PFA, α = 1                 0.403    0.0424 (6 df)  gate auth - roots     −0.0005 [−0.0419, +0.0394]  -0%       -0.0 [-1.0, +1.0]

  PA-PFA, α = 1                 0.403    0.0424 (6 df)  gate auth - dp        −0.0330 [−0.0741, +0.0095]  -8%       -0.8 [-2.0, +0.2]

  PA-PFA, α = 1                 0.403    0.0424 (6 df)  gate auth - random    −0.0076 [−0.0472, +0.0250]  -2%       -0.2 [-1.1, +0.6]

  PA-PFA, α = 6                 0.743    0.0410 (6 df)  input auth - empty    +0.0133 [−0.0526, +0.0758]  +2%       +0.3 [-1.3, +2.0]

  PA-PFA, α = 6                 0.743    0.0410 (6 df)  input auth - rewired  −0.0368 [−0.0614, −0.0115]  -5%       -0.9 [-1.7, -0.2]

  PA-PFA, α = 6                 0.743    0.0410 (6 df)  gate auth - none      +0.0109 [−0.0599, +0.0826]  +1%       +0.3 [-1.6, +2.2]

  PA-PFA, α = 6                 0.743    0.0410 (6 df)  gate auth - roots     +0.0036 [−0.0499, +0.0546]  +0%       +0.1 [-1.2, +1.5]

  PA-PFA, α = 6                 0.743    0.0410 (6 df)  gate auth - dp        −0.0499 [−0.1039, +0.0043]  -7%       -1.2 [-2.9, +0.1]

  PA-PFA, α = 6                 0.743    0.0410 (6 df)  gate auth - random    −0.0306 [−0.0767, +0.0065]  -4%       -0.7 [-2.0, +0.1]

  PA-PFA refitted, α = 0        0.349    0.0355 (6 df)  input auth - empty    +0.0181 [−0.0390, +0.0760]  +5%       +0.5 [-1.0, +2.3]

  PA-PFA refitted, α = 0        0.349    0.0355 (6 df)  input auth - rewired  −0.0246 [−0.0374, −0.0119]  -7%       -0.7 [-1.3, -0.2]

  PA-PFA refitted, α = 0        0.349    0.0355 (6 df)  gate auth - none      +0.0487 [−0.0093, +0.1077]  +14%      +1.4 [-0.3, +3.5]

  PA-PFA refitted, α = 0        0.349    0.0355 (6 df)  gate auth - roots     −0.0007 [−0.0320, +0.0300]  -0%       -0.0 [-0.9, +0.9]

  PA-PFA refitted, α = 0        0.349    0.0355 (6 df)  gate auth - dp        −0.0264 [−0.0586, +0.0078]  -8%       -0.7 [-1.9, +0.2]

  PA-PFA refitted, α = 0        0.349    0.0355 (6 df)  gate auth - random    −0.0001 [−0.0314, +0.0269]  -0%       -0.0 [-0.9, +0.8]

  PA-PFA refitted, α = 1        0.354    0.0354 (6 df)  input auth - empty    +0.0179 [−0.0392, +0.0755]  +5%       +0.5 [-1.0, +2.3]

  PA-PFA refitted, α = 1        0.354    0.0354 (6 df)  input auth - rewired  −0.0248 [−0.0377, −0.0121]  -7%       -0.7 [-1.3, -0.2]

  PA-PFA refitted, α = 1        0.354    0.0354 (6 df)  gate auth - none      +0.0481 [−0.0099, +0.1070]  +14%      +1.4 [-0.3, +3.5]

  PA-PFA refitted, α = 1        0.354    0.0354 (6 df)  gate auth - roots     −0.0008 [−0.0322, +0.0301]  -0%       -0.0 [-0.9, +0.9]

  PA-PFA refitted, α = 1        0.354    0.0354 (6 df)  gate auth - dp        −0.0267 [−0.0591, +0.0075]  -8%       -0.8 [-1.9, +0.2]

  PA-PFA refitted, α = 1        0.354    0.0354 (6 df)  gate auth - random    −0.0006 [−0.0318, +0.0264]  -0%       -0.0 [-0.9, +0.8]

  PA-PFA refitted, α = 6        0.378    0.0351 (6 df)  input auth - empty    +0.0173 [−0.0396, +0.0741]  +5%       +0.5 [-1.0, +2.3]

  PA-PFA refitted, α = 6        0.378    0.0351 (6 df)  input auth - rewired  −0.0254 [−0.0383, −0.0126]  -7%       -0.7 [-1.3, -0.3]

  PA-PFA refitted, α = 6        0.378    0.0351 (6 df)  gate auth - none      +0.0453 [−0.0125, +0.1040]  +12%      +1.3 [-0.4, +3.4]

  PA-PFA refitted, α = 6        0.378    0.0351 (6 df)  gate auth - roots     +0.0000 [−0.0323, +0.0315]  +0%       +0.0 [-1.0, +1.0]

  PA-PFA refitted, α = 6        0.378    0.0351 (6 df)  gate auth - dp        −0.0275 [−0.0608, +0.0076]  -7%       -0.8 [-2.0, +0.2]

  PA-PFA refitted, α = 6        0.378    0.0351 (6 df)  gate auth - random    −0.0023 [−0.0341, +0.0244]  -1%       -0.1 [-1.0, +0.7]

  Neural, ∅                     0.104    0.0383 (6 df)  input auth - empty    −0.0254 [−0.0845, +0.0329]  -24%      -0.7 [-2.4, +0.9]

  Neural, ∅                     0.104    0.0383 (6 df)  input auth - rewired  −0.0058 [−0.0358, +0.0249]  -6%       -0.2 [-1.0, +0.6]

  Neural, ∅                     0.104    0.0383 (6 df)  gate auth - none      −0.0445 [−0.0963, +0.0115]  -43%      -1.2 [-3.0, +0.3]

  Neural, ∅                     0.104    0.0383 (6 df)  gate auth - roots     −0.0004 [−0.0199, +0.0189]  -0%       -0.0 [-0.6, +0.5]

  Neural, ∅                     0.104    0.0383 (6 df)  gate auth - dp        −0.0055 [−0.0401, +0.0282]  -5%       -0.1 [-1.1, +0.8]

  Neural, ∅                     0.104    0.0383 (6 df)  gate auth - random    −0.1013 [−0.1274, −0.0707]  -98%      -2.6 [-4.4, -1.2]

  Neural, authored graph        0.087    0.0186 (6 df)  input auth - empty    −0.0104 [−0.0394, +0.0172]  -12%      -0.6 [-2.4, +1.0]

  Neural, authored graph        0.087    0.0186 (6 df)  input auth - rewired  −0.0188 [−0.0407, +0.0008]  -22%      -1.0 [-2.5, +0.0]

  Neural, authored graph        0.087    0.0186 (6 df)  gate auth - none      +0.0104 [−0.0095, +0.0333]  +12%      +0.6 [-0.5, +1.9]

  Neural, authored graph        0.087    0.0186 (6 df)  gate auth - roots     −0.0006 [−0.0083, +0.0072]  -1%       -0.0 [-0.5, +0.4]

  Neural, authored graph        0.087    0.0186 (6 df)  gate auth - dp        −0.0004 [−0.0078, +0.0069]  -0%       -0.0 [-0.4, +0.4]

  Neural, authored graph        0.087    0.0186 (6 df)  gate auth - random    −0.0553 [−0.0657, −0.0440]  -64%      -3.0 [-4.8, -1.4]

  Neural, rewired graph         0.082    0.0193 (6 df)  input auth - empty    −0.0059 [−0.0292, +0.0147]  -7%       -0.3 [-1.6, +0.8]

  Neural, rewired graph         0.082    0.0193 (6 df)  input auth - rewired  +0.0109 [−0.0175, +0.0393]  +13%      +0.6 [-0.9, +2.2]

  Neural, rewired graph         0.082    0.0193 (6 df)  gate auth - none      −0.0100 [−0.0269, +0.0071]  -12%      -0.5 [-1.6, +0.4]

  Neural, rewired graph         0.082    0.0193 (6 df)  gate auth - roots     +0.0005 [−0.0142, +0.0161]  +1%       +0.0 [-0.8, +0.8]

  Neural, rewired graph         0.082    0.0193 (6 df)  gate auth - dp        +0.0053 [−0.0130, +0.0230]  +6%       +0.3 [-0.6, +1.3]

  Neural, rewired graph         0.082    0.0193 (6 df)  gate auth - random    −0.0775 [−0.0909, −0.0637]  -94%      -4.0 [-6.4, -1.8]

  Neural, undirected relations  0.084    0.0169 (6 df)  input auth - empty    +0.0069 [−0.0184, +0.0287]  +8%       +0.4 [-1.1, +1.9]

  Neural, undirected relations  0.084    0.0169 (6 df)  input auth - rewired  +0.0075 [−0.0170, +0.0300]  +9%       +0.4 [-1.0, +1.9]

  Neural, undirected relations  0.084    0.0169 (6 df)  gate auth - none      −0.0010 [−0.0203, +0.0193]  -1%       -0.1 [-1.2, +1.2]

  Neural, undirected relations  0.084    0.0169 (6 df)  gate auth - roots     −0.0005 [−0.0194, +0.0199]  -1%       -0.0 [-1.2, +1.1]

  Neural, undirected relations  0.084    0.0169 (6 df)  gate auth - dp        −0.0056 [−0.0250, +0.0132]  -7%       -0.3 [-1.5, +0.8]

  Neural, undirected relations  0.084    0.0169 (6 df)  gate auth - random    −0.0776 [−0.0920, −0.0616]  -92%      -4.6 [-7.5, -2.1]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2c-gain-sym** DBE-KT22, subsample 0, gain rule, sym

  ------------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs          
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  ------------------
  PA-PFA, α = 0                 0.328    0.0497 (6 df)  input auth - empty    −0.0096 [−0.0828, +0.0650]  -3%       -0.2 [-1.7, +1.3]

  PA-PFA, α = 0                 0.328    0.0497 (6 df)  input auth - rewired  −0.0592 [−0.1045, −0.0191]  -18%      -1.2 [-2.4, -0.3]

  PA-PFA, α = 0                 0.328    0.0497 (6 df)  gate auth - none      +0.0573 [−0.0131, +0.1290]  +17%      +1.2 [-0.3, +3.0]

  PA-PFA, α = 0                 0.328    0.0497 (6 df)  gate auth - roots     −0.0010 [−0.0393, +0.0366]  -0%       -0.0 [-0.8, +0.8]

  PA-PFA, α = 0                 0.328    0.0497 (6 df)  gate auth - dp        −0.0286 [−0.0671, +0.0115]  -9%       -0.6 [-1.5, +0.2]

  PA-PFA, α = 0                 0.328    0.0497 (6 df)  gate auth - random    −0.0020 [−0.0398, +0.0296]  -1%       -0.0 [-0.8, +0.6]

  PA-PFA, α = 1                 0.403    0.0491 (6 df)  input auth - empty    −0.0081 [−0.0813, +0.0654]  -2%       -0.2 [-1.6, +1.3]

  PA-PFA, α = 1                 0.403    0.0491 (6 df)  input auth - rewired  −0.0592 [−0.1041, −0.0191]  -15%      -1.2 [-2.5, -0.3]

  PA-PFA, α = 1                 0.403    0.0491 (6 df)  gate auth - none      +0.0486 [−0.0223, +0.1205]  +12%      +1.0 [-0.5, +2.8]

  PA-PFA, α = 1                 0.403    0.0491 (6 df)  gate auth - roots     −0.0005 [−0.0419, +0.0394]  -0%       -0.0 [-0.9, +0.9]

  PA-PFA, α = 1                 0.403    0.0491 (6 df)  gate auth - dp        −0.0330 [−0.0741, +0.0095]  -8%       -0.7 [-1.7, +0.2]

  PA-PFA, α = 1                 0.403    0.0491 (6 df)  gate auth - random    −0.0076 [−0.0472, +0.0250]  -2%       -0.2 [-1.0, +0.5]

  PA-PFA, α = 6                 0.743    0.0459 (6 df)  input auth - empty    −0.0015 [−0.0709, +0.0642]  -0%       -0.0 [-1.5, +1.4]

  PA-PFA, α = 6                 0.743    0.0459 (6 df)  input auth - rewired  −0.0582 [−0.1021, −0.0189]  -8%       -1.3 [-2.6, -0.3]

  PA-PFA, α = 6                 0.743    0.0459 (6 df)  gate auth - none      +0.0109 [−0.0599, +0.0826]  +1%       +0.2 [-1.4, +2.0]

  PA-PFA, α = 6                 0.743    0.0459 (6 df)  gate auth - roots     +0.0036 [−0.0499, +0.0546]  +0%       +0.1 [-1.1, +1.3]

  PA-PFA, α = 6                 0.743    0.0459 (6 df)  gate auth - dp        −0.0499 [−0.1039, +0.0043]  -7%       -1.1 [-2.6, +0.1]

  PA-PFA, α = 6                 0.743    0.0459 (6 df)  gate auth - random    −0.0306 [−0.0767, +0.0065]  -4%       -0.7 [-1.8, +0.1]

  PA-PFA refitted, α = 0        0.349    0.0404 (6 df)  input auth - empty    −0.0074 [−0.0677, +0.0534]  -2%       -0.2 [-1.7, +1.3]

  PA-PFA refitted, α = 0        0.349    0.0404 (6 df)  input auth - rewired  −0.0516 [−0.0873, −0.0197]  -15%      -1.3 [-2.5, -0.4]

  PA-PFA refitted, α = 0        0.349    0.0404 (6 df)  gate auth - none      +0.0487 [−0.0093, +0.1077]  +14%      +1.2 [-0.2, +3.1]

  PA-PFA refitted, α = 0        0.349    0.0404 (6 df)  gate auth - roots     −0.0007 [−0.0320, +0.0300]  -0%       -0.0 [-0.8, +0.8]

  PA-PFA refitted, α = 0        0.349    0.0404 (6 df)  gate auth - dp        −0.0264 [−0.0586, +0.0078]  -8%       -0.7 [-1.7, +0.2]

  PA-PFA refitted, α = 0        0.349    0.0404 (6 df)  gate auth - random    −0.0001 [−0.0314, +0.0269]  -0%       -0.0 [-0.8, +0.7]

  PA-PFA refitted, α = 1        0.354    0.0404 (6 df)  input auth - empty    −0.0073 [−0.0675, +0.0534]  -2%       -0.2 [-1.7, +1.3]

  PA-PFA refitted, α = 1        0.354    0.0404 (6 df)  input auth - rewired  −0.0516 [−0.0873, −0.0197]  -15%      -1.3 [-2.5, -0.4]

  PA-PFA refitted, α = 1        0.354    0.0404 (6 df)  gate auth - none      +0.0481 [−0.0099, +0.1070]  +14%      +1.2 [-0.2, +3.1]

  PA-PFA refitted, α = 1        0.354    0.0404 (6 df)  gate auth - roots     −0.0008 [−0.0322, +0.0301]  -0%       -0.0 [-0.8, +0.8]

  PA-PFA refitted, α = 1        0.354    0.0404 (6 df)  gate auth - dp        −0.0267 [−0.0591, +0.0075]  -8%       -0.7 [-1.7, +0.2]

  PA-PFA refitted, α = 1        0.354    0.0404 (6 df)  gate auth - random    −0.0006 [−0.0318, +0.0264]  -0%       -0.0 [-0.8, +0.7]

  PA-PFA refitted, α = 6        0.378    0.0400 (6 df)  input auth - empty    −0.0070 [−0.0670, +0.0530]  -2%       -0.2 [-1.7, +1.3]

  PA-PFA refitted, α = 6        0.378    0.0400 (6 df)  input auth - rewired  −0.0515 [−0.0871, −0.0202]  -14%      -1.3 [-2.5, -0.4]

  PA-PFA refitted, α = 6        0.378    0.0400 (6 df)  gate auth - none      +0.0453 [−0.0125, +0.1040]  +12%      +1.1 [-0.3, +3.0]

  PA-PFA refitted, α = 6        0.378    0.0400 (6 df)  gate auth - roots     +0.0000 [−0.0323, +0.0315]  +0%       +0.0 [-0.8, +0.9]

  PA-PFA refitted, α = 6        0.378    0.0400 (6 df)  gate auth - dp        −0.0275 [−0.0608, +0.0076]  -7%       -0.7 [-1.7, +0.2]

  PA-PFA refitted, α = 6        0.378    0.0400 (6 df)  gate auth - random    −0.0023 [−0.0341, +0.0244]  -1%       -0.1 [-0.9, +0.7]

  Neural, ∅                     0.104    0.0346 (6 df)  input auth - empty    +0.0211 [−0.0318, +0.0772]  +20%      +0.6 [-0.9, +2.4]

  Neural, ∅                     0.104    0.0346 (6 df)  input auth - rewired  +0.0363 [+0.0203, +0.0537]  +35%      +1.1 [+0.4, +1.9]

  Neural, ∅                     0.104    0.0346 (6 df)  gate auth - none      −0.0445 [−0.0963, +0.0115]  -43%      -1.3 [-3.3, +0.3]

  Neural, ∅                     0.104    0.0346 (6 df)  gate auth - roots     −0.0004 [−0.0199, +0.0189]  -0%       -0.0 [-0.6, +0.6]

  Neural, ∅                     0.104    0.0346 (6 df)  gate auth - dp        −0.0055 [−0.0401, +0.0282]  -5%       -0.2 [-1.2, +0.9]

  Neural, ∅                     0.104    0.0346 (6 df)  gate auth - random    −0.1013 [−0.1274, −0.0707]  -98%      -2.9 [-4.9, -1.3]

  Neural, authored graph        0.087    0.0137 (6 df)  input auth - empty    +0.0069 [−0.0140, +0.0296]  +8%       +0.5 [-1.1, +2.4]

  Neural, authored graph        0.087    0.0137 (6 df)  input auth - rewired  +0.0005 [−0.0078, +0.0090]  +1%       +0.0 [-0.6, +0.7]

  Neural, authored graph        0.087    0.0137 (6 df)  gate auth - none      +0.0104 [−0.0095, +0.0333]  +12%      +0.8 [-0.7, +2.6]

  Neural, authored graph        0.087    0.0137 (6 df)  gate auth - roots     −0.0006 [−0.0083, +0.0072]  -1%       -0.0 [-0.6, +0.6]

  Neural, authored graph        0.087    0.0137 (6 df)  gate auth - dp        −0.0004 [−0.0078, +0.0069]  -0%       -0.0 [-0.6, +0.5]

  Neural, authored graph        0.087    0.0137 (6 df)  gate auth - random    −0.0553 [−0.0657, −0.0440]  -64%      -4.0 [-6.5, -1.9]

  Neural, rewired graph         0.082    0.0116 (6 df)  input auth - empty    +0.0069 [−0.0081, +0.0228]  +8%       +0.6 [-0.7, +2.1]

  Neural, rewired graph         0.082    0.0116 (6 df)  input auth - rewired  +0.0215 [+0.0081, +0.0362]  +26%      +1.8 [+0.5, +3.7]

  Neural, rewired graph         0.082    0.0116 (6 df)  gate auth - none      −0.0100 [−0.0269, +0.0071]  -12%      -0.9 [-2.6, +0.6]

  Neural, rewired graph         0.082    0.0116 (6 df)  gate auth - roots     +0.0005 [−0.0142, +0.0161]  +1%       +0.0 [-1.3, +1.4]

  Neural, rewired graph         0.082    0.0116 (6 df)  gate auth - dp        +0.0053 [−0.0130, +0.0230]  +6%       +0.5 [-1.1, +2.1]

  Neural, rewired graph         0.082    0.0116 (6 df)  gate auth - random    −0.0775 [−0.0909, −0.0637]  -94%      -6.7 [-10.7, -3.0]

  Neural, undirected relations  0.084    0.0146 (6 df)  input auth - empty    −0.0117 [−0.0303, +0.0081]  -14%      -0.8 [-2.4, +0.5]

  Neural, undirected relations  0.084    0.0146 (6 df)  input auth - rewired  −0.0133 [−0.0318, +0.0067]  -16%      -0.9 [-2.4, +0.4]

  Neural, undirected relations  0.084    0.0146 (6 df)  gate auth - none      −0.0010 [−0.0203, +0.0193]  -1%       -0.1 [-1.4, +1.3]

  Neural, undirected relations  0.084    0.0146 (6 df)  gate auth - roots     −0.0005 [−0.0194, +0.0199]  -1%       -0.0 [-1.4, +1.3]

  Neural, undirected relations  0.084    0.0146 (6 df)  gate auth - dp        −0.0056 [−0.0250, +0.0132]  -7%       -0.4 [-1.8, +1.0]

  Neural, undirected relations  0.084    0.0146 (6 df)  gate auth - random    −0.0776 [−0.0920, −0.0616]  -92%      -5.3 [-8.6, -2.4]
  ------------------------------------------------------------------------------------------------------------------------------------

**Table S33.2c-gain-gkt** DBE-KT22, subsample 0, gain rule, gkt

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.003    0.0690 (6 df)  input auth - empty    +0.2486 [+0.1587, +0.3416]  +7952%    +3.6 [+1.4, +6.0]

  PA-PFA, α = 0                 0.003    0.0690 (6 df)  input auth - rewired  +0.0578 [−0.0486, +0.1683]  +1850%    +0.8 [-0.7, +2.6]

  PA-PFA, α = 0                 0.003    0.0690 (6 df)  gate auth - none      +0.0089 [+0.0056, +0.0124]  +284%     +0.1 [+0.1, +0.2]

  PA-PFA, α = 0                 0.003    0.0690 (6 df)  gate auth - roots     −0.0017 [−0.0035, −0.0002]  -55%      -0.0 [-0.1, -0.0]

  PA-PFA, α = 0                 0.003    0.0690 (6 df)  gate auth - dp        −0.0005 [−0.0023, +0.0012]  -16%      -0.0 [-0.0, +0.0]

  PA-PFA, α = 0                 0.003    0.0690 (6 df)  gate auth - random    −0.2046 [−0.2152, −0.1942]  -6544%    -3.0 [-4.6, -1.4]

  PA-PFA, α = 1                 0.004    0.0743 (6 df)  input auth - empty    +0.3245 [+0.2353, +0.4164]  +8704%    +4.4 [+1.8, +7.1]

  PA-PFA, α = 1                 0.004    0.0743 (6 df)  input auth - rewired  +0.0877 [−0.0278, +0.2063]  +2351%    +1.2 [-0.3, +3.0]

  PA-PFA, α = 1                 0.004    0.0743 (6 df)  gate auth - none      +0.0083 [+0.0051, +0.0117]  +224%     +0.1 [+0.0, +0.2]

  PA-PFA, α = 1                 0.004    0.0743 (6 df)  gate auth - roots     −0.0015 [−0.0032, −0.0001]  -40%      -0.0 [-0.0, -0.0]

  PA-PFA, α = 1                 0.004    0.0743 (6 df)  gate auth - dp        −0.0010 [−0.0029, +0.0006]  -27%      -0.0 [-0.0, +0.0]

  PA-PFA, α = 1                 0.004    0.0743 (6 df)  gate auth - random    −0.2573 [−0.2690, −0.2459]  -6901%    -3.5 [-5.3, -1.6]

  PA-PFA, α = 6                 0.022    0.1027 (6 df)  input auth - empty    +0.6591 [+0.5717, +0.7502]  +2949%    +6.4 [+2.8, +9.9]

  PA-PFA, α = 6                 0.022    0.1027 (6 df)  input auth - rewired  +0.2212 [+0.0678, +0.3896]  +990%     +2.2 [+0.5, +4.3]

  PA-PFA, α = 6                 0.022    0.1027 (6 df)  gate auth - none      +0.0054 [+0.0020, +0.0089]  +24%      +0.1 [+0.0, +0.1]

  PA-PFA, α = 6                 0.022    0.1027 (6 df)  gate auth - roots     +0.0009 [−0.0018, +0.0037]  +4%       +0.0 [-0.0, +0.0]

  PA-PFA, α = 6                 0.022    0.1027 (6 df)  gate auth - dp        −0.0020 [−0.0048, +0.0009]  -9%       -0.0 [-0.1, +0.0]

  PA-PFA, α = 6                 0.022    0.1027 (6 df)  gate auth - random    −0.4886 [−0.5069, −0.4707]  -2186%    -4.8 [-7.3, -2.3]

  PA-PFA refitted, α = 0        0.003    0.0641 (6 df)  input auth - empty    +0.2757 [+0.2079, +0.3608]  +9602%    +4.3 [+1.8, +7.0]

  PA-PFA refitted, α = 0        0.003    0.0641 (6 df)  input auth - rewired  +0.0684 [−0.0299, +0.1703]  +2380%    +1.1 [-0.4, +2.9]

  PA-PFA refitted, α = 0        0.003    0.0641 (6 df)  gate auth - none      +0.0079 [+0.0050, +0.0110]  +276%     +0.1 [+0.0, +0.2]

  PA-PFA refitted, α = 0        0.003    0.0641 (6 df)  gate auth - roots     −0.0016 [−0.0031, −0.0002]  -54%      -0.0 [-0.1, -0.0]

  PA-PFA refitted, α = 0        0.003    0.0641 (6 df)  gate auth - dp        −0.0001 [−0.0017, +0.0014]  -4%       -0.0 [-0.0, +0.0]

  PA-PFA refitted, α = 0        0.003    0.0641 (6 df)  gate auth - random    −0.2226 [−0.2328, −0.2129]  -7752%    -3.5 [-5.3, -1.6]

  PA-PFA refitted, α = 1        0.003    0.0646 (6 df)  input auth - empty    +0.2808 [+0.2127, +0.3662]  +9669%    +4.3 [+1.8, +7.1]

  PA-PFA refitted, α = 1        0.003    0.0646 (6 df)  input auth - rewired  +0.0704 [−0.0287, +0.1734]  +2426%    +1.1 [-0.4, +2.9]

  PA-PFA refitted, α = 1        0.003    0.0646 (6 df)  gate auth - none      +0.0079 [+0.0050, +0.0110]  +272%     +0.1 [+0.0, +0.2]

  PA-PFA refitted, α = 1        0.003    0.0646 (6 df)  gate auth - roots     −0.0016 [−0.0031, −0.0003]  -55%      -0.0 [-0.1, -0.0]

  PA-PFA refitted, α = 1        0.003    0.0646 (6 df)  gate auth - dp        −0.0002 [−0.0018, +0.0013]  -7%       -0.0 [-0.0, +0.0]

  PA-PFA refitted, α = 1        0.003    0.0646 (6 df)  gate auth - random    −0.2260 [−0.2363, −0.2162]  -7784%    -3.5 [-5.4, -1.7]

  PA-PFA refitted, α = 6        0.003    0.0676 (6 df)  input auth - empty    +0.3075 [+0.2381, +0.3966]  +10414%   +4.5 [+1.9, +7.4]

  PA-PFA refitted, α = 6        0.003    0.0676 (6 df)  input auth - rewired  +0.0823 [−0.0217, +0.1906]  +2789%    +1.2 [-0.3, +3.1]

  PA-PFA refitted, α = 6        0.003    0.0676 (6 df)  gate auth - none      +0.0077 [+0.0048, +0.0107]  +260%     +0.1 [+0.0, +0.2]

  PA-PFA refitted, α = 6        0.003    0.0676 (6 df)  gate auth - roots     −0.0010 [−0.0021, −0.0001]  -35%      -0.0 [-0.0, -0.0]

  PA-PFA refitted, α = 6        0.003    0.0676 (6 df)  gate auth - dp        +0.0001 [−0.0011, +0.0013]  +4%       +0.0 [-0.0, +0.0]

  PA-PFA refitted, α = 6        0.003    0.0676 (6 df)  gate auth - random    −0.2431 [−0.2535, −0.2329]  -8232%    -3.6 [-5.5, -1.7]

  Neural, ∅                     0.176    0.0567 (6 df)  input auth - empty    +0.0162 [−0.0849, +0.0897]  +9%       +0.3 [-1.4, +1.8]

  Neural, ∅                     0.176    0.0567 (6 df)  input auth - rewired  +0.0547 [−0.0443, +0.1384]  +31%      +1.0 [-0.6, +2.8]

  Neural, ∅                     0.176    0.0567 (6 df)  gate auth - none      +0.0029 [+0.0010, +0.0051]  +2%       +0.1 [+0.0, +0.1]

  Neural, ∅                     0.176    0.0567 (6 df)  gate auth - roots     −0.0002 [−0.0010, +0.0006]  -0%       -0.0 [-0.0, +0.0]

  Neural, ∅                     0.176    0.0567 (6 df)  gate auth - dp        +0.0019 [+0.0005, +0.0034]  +1%       +0.0 [+0.0, +0.1]

  Neural, ∅                     0.176    0.0567 (6 df)  gate auth - random    −0.0022 [−0.0070, +0.0030]  -1%       -0.0 [-0.1, +0.1]

  Neural, authored graph        0.125    0.0388 (6 df)  input auth - empty    +0.0401 [−0.0061, +0.1133]  +32%      +1.0 [-0.1, +3.1]

  Neural, authored graph        0.125    0.0388 (6 df)  input auth - rewired  +0.0451 [−0.0009, +0.1209]  +36%      +1.2 [-0.0, +3.1]

  Neural, authored graph        0.125    0.0388 (6 df)  gate auth - none      +0.0038 [+0.0015, +0.0063]  +3%       +0.1 [+0.0, +0.2]

  Neural, authored graph        0.125    0.0388 (6 df)  gate auth - roots     −0.0007 [−0.0018, +0.0003]  -1%       -0.0 [-0.1, +0.0]

  Neural, authored graph        0.125    0.0388 (6 df)  gate auth - dp        +0.0014 [−0.0001, +0.0030]  +1%       +0.0 [-0.0, +0.1]

  Neural, authored graph        0.125    0.0388 (6 df)  gate auth - random    −0.0335 [−0.0409, −0.0263]  -27%      -0.9 [-1.4, -0.4]

  Neural, rewired graph         0.132    0.0269 (6 df)  input auth - empty    +0.0186 [−0.0237, +0.0616]  +14%      +0.7 [-0.9, +2.5]

  Neural, rewired graph         0.132    0.0269 (6 df)  input auth - rewired  +0.0116 [−0.0303, +0.0584]  +9%       +0.4 [-1.2, +2.2]

  Neural, rewired graph         0.132    0.0269 (6 df)  gate auth - none      +0.0023 [+0.0004, +0.0044]  +2%       +0.1 [+0.0, +0.2]

  Neural, rewired graph         0.132    0.0269 (6 df)  gate auth - roots     +0.0004 [−0.0001, +0.0011]  +0%       +0.0 [-0.0, +0.0]

  Neural, rewired graph         0.132    0.0269 (6 df)  gate auth - dp        +0.0021 [+0.0004, +0.0042]  +2%       +0.1 [+0.0, +0.2]

  Neural, rewired graph         0.132    0.0269 (6 df)  gate auth - random    −0.0219 [−0.0273, −0.0163]  -17%      -0.8 [-1.3, -0.4]

  Neural, undirected relations  0.126    0.0534 (6 df)  input auth - empty    +0.0432 [−0.0177, +0.1445]  +34%      +0.8 [-0.3, +2.7]

  Neural, undirected relations  0.126    0.0534 (6 df)  input auth - rewired  +0.0382 [−0.0243, +0.1422]  +30%      +0.7 [-0.5, +2.6]

  Neural, undirected relations  0.126    0.0534 (6 df)  gate auth - none      +0.0024 [+0.0005, +0.0043]  +2%       +0.0 [+0.0, +0.1]

  Neural, undirected relations  0.126    0.0534 (6 df)  gate auth - roots     −0.0001 [−0.0009, +0.0008]  -0%       -0.0 [-0.0, +0.0]

  Neural, undirected relations  0.126    0.0534 (6 df)  gate auth - dp        +0.0004 [−0.0011, +0.0020]  +0%       +0.0 [-0.0, +0.0]

  Neural, undirected relations  0.126    0.0534 (6 df)  gate auth - random    −0.0425 [−0.0522, −0.0322]  -34%      -0.8 [-1.3, -0.4]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2c-target-anchors** DBE-KT22, subsample 0, target rule: mean loss of the anchors

  ----------------------------------------------------------------------------
  Judge                         random  kc_rate_rule  largest_gamma  reference
  ----------------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0                 0.171   0.127         0.282          0.035

  PA-PFA, α = 1                 0.172   0.128         0.282          0.034

  PA-PFA, α = 6                 0.174   0.127         0.278          0.039

  PA-PFA refitted, α = 0        0.164   0.128         0.293          0.034

  PA-PFA refitted, α = 1        0.165   0.128         0.293          0.034

  PA-PFA refitted, α = 6        0.166   0.127         0.291          0.035

  Neural, ∅                     0.155   0.162         0.208          0.103

  Neural, authored graph        0.152   0.114         0.264          0.106

  Neural, rewired graph         0.160   0.181         0.237          0.099

  Neural, undirected relations  0.157   0.108         0.291          0.125
  ----------------------------------------------------------------------------

**Table S33.2c-target-probe** DBE-KT22, subsample 0, target rule, probe

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.120    0.0116 (6 df)  input auth - empty    +0.0153 [−0.0031, +0.0354]  +13%      +1.3 [-0.3, +3.5]

  PA-PFA, α = 0                 0.120    0.0116 (6 df)  input auth - rewired  +0.0064 [−0.0050, +0.0196]  +5%       +0.6 [-0.4, +1.8]

  PA-PFA, α = 0                 0.120    0.0116 (6 df)  gate auth - none      +0.0096 [−0.0142, +0.0321]  +8%       +0.8 [-1.2, +3.0]

  PA-PFA, α = 0                 0.120    0.0116 (6 df)  gate auth - roots     +0.0028 [−0.0206, +0.0260]  +2%       +0.2 [-1.9, +2.4]

  PA-PFA, α = 0                 0.120    0.0116 (6 df)  gate auth - dp        −0.0006 [−0.0227, +0.0215]  -0%       -0.1 [-2.1, +2.0]

  PA-PFA, α = 0                 0.120    0.0116 (6 df)  gate auth - random    +0.0028 [−0.0147, +0.0187]  +2%       +0.2 [-1.3, +1.7]

  PA-PFA, α = 1                 0.120    0.0117 (6 df)  input auth - empty    +0.0149 [−0.0036, +0.0353]  +12%      +1.3 [-0.3, +3.4]

  PA-PFA, α = 1                 0.120    0.0117 (6 df)  input auth - rewired  +0.0060 [−0.0053, +0.0191]  +5%       +0.5 [-0.5, +1.8]

  PA-PFA, α = 1                 0.120    0.0117 (6 df)  gate auth - none      +0.0110 [−0.0133, +0.0340]  +9%       +0.9 [-1.2, +3.2]

  PA-PFA, α = 1                 0.120    0.0117 (6 df)  gate auth - roots     +0.0037 [−0.0199, +0.0272]  +3%       +0.3 [-1.8, +2.5]

  PA-PFA, α = 1                 0.120    0.0117 (6 df)  gate auth - dp        +0.0004 [−0.0224, +0.0229]  +0%       +0.0 [-2.0, +2.1]

  PA-PFA, α = 1                 0.120    0.0117 (6 df)  gate auth - random    +0.0038 [−0.0140, +0.0200]  +3%       +0.3 [-1.2, +1.8]

  PA-PFA, α = 6                 0.122    0.0125 (6 df)  input auth - empty    +0.0149 [−0.0044, +0.0366]  +12%      +1.2 [-0.4, +3.3]

  PA-PFA, α = 6                 0.122    0.0125 (6 df)  input auth - rewired  +0.0063 [−0.0062, +0.0198]  +5%       +0.5 [-0.5, +1.7]

  PA-PFA, α = 6                 0.122    0.0125 (6 df)  gate auth - none      +0.0136 [−0.0108, +0.0374]  +11%      +1.1 [-0.8, +3.3]

  PA-PFA, α = 6                 0.122    0.0125 (6 df)  gate auth - roots     +0.0090 [−0.0149, +0.0319]  +7%       +0.7 [-1.2, +2.8]

  PA-PFA, α = 6                 0.122    0.0125 (6 df)  gate auth - dp        +0.0046 [−0.0180, +0.0268]  +4%       +0.4 [-1.5, +2.4]

  PA-PFA, α = 6                 0.122    0.0125 (6 df)  gate auth - random    +0.0060 [−0.0118, +0.0223]  +5%       +0.5 [-0.9, +1.9]

  PA-PFA refitted, α = 0        0.115    0.0110 (6 df)  input auth - empty    +0.0128 [−0.0043, +0.0317]  +11%      +1.2 [-0.4, +3.3]

  PA-PFA refitted, α = 0        0.115    0.0110 (6 df)  input auth - rewired  +0.0053 [−0.0059, +0.0182]  +5%       +0.5 [-0.6, +1.8]

  PA-PFA refitted, α = 0        0.115    0.0110 (6 df)  gate auth - none      +0.0093 [−0.0143, +0.0315]  +8%       +0.9 [-1.3, +3.2]

  PA-PFA refitted, α = 0        0.115    0.0110 (6 df)  gate auth - roots     +0.0025 [−0.0223, +0.0269]  +2%       +0.2 [-2.2, +2.6]

  PA-PFA refitted, α = 0        0.115    0.0110 (6 df)  gate auth - dp        −0.0015 [−0.0242, +0.0218]  -1%       -0.1 [-2.4, +2.1]

  PA-PFA refitted, α = 0        0.115    0.0110 (6 df)  gate auth - random    +0.0036 [−0.0143, +0.0206]  +3%       +0.3 [-1.3, +2.0]

  PA-PFA refitted, α = 1        0.115    0.0110 (6 df)  input auth - empty    +0.0128 [−0.0042, +0.0317]  +11%      +1.2 [-0.4, +3.3]

  PA-PFA refitted, α = 1        0.115    0.0110 (6 df)  input auth - rewired  +0.0051 [−0.0061, +0.0180]  +4%       +0.5 [-0.6, +1.8]

  PA-PFA refitted, α = 1        0.115    0.0110 (6 df)  gate auth - none      +0.0106 [−0.0135, +0.0329]  +9%       +1.0 [-1.2, +3.3]

  PA-PFA refitted, α = 1        0.115    0.0110 (6 df)  gate auth - roots     +0.0034 [−0.0215, +0.0280]  +3%       +0.3 [-2.1, +2.7]

  PA-PFA refitted, α = 1        0.115    0.0110 (6 df)  gate auth - dp        −0.0006 [−0.0235, +0.0227]  -1%       -0.1 [-2.3, +2.1]

  PA-PFA refitted, α = 1        0.115    0.0110 (6 df)  gate auth - random    +0.0045 [−0.0135, +0.0214]  +4%       +0.4 [-1.2, +2.1]

  PA-PFA refitted, α = 6        0.115    0.0112 (6 df)  input auth - empty    +0.0132 [−0.0041, +0.0323]  +11%      +1.2 [-0.4, +3.3]

  PA-PFA refitted, α = 6        0.115    0.0112 (6 df)  input auth - rewired  +0.0053 [−0.0065, +0.0179]  +5%       +0.5 [-0.6, +1.7]

  PA-PFA refitted, α = 6        0.115    0.0112 (6 df)  gate auth - none      +0.0149 [−0.0089, +0.0375]  +13%      +1.3 [-0.7, +3.7]

  PA-PFA refitted, α = 6        0.115    0.0112 (6 df)  gate auth - roots     +0.0083 [−0.0164, +0.0322]  +7%       +0.7 [-1.5, +3.1]

  PA-PFA refitted, α = 6        0.115    0.0112 (6 df)  gate auth - dp        +0.0036 [−0.0187, +0.0260]  +3%       +0.3 [-1.8, +2.5]

  PA-PFA refitted, α = 6        0.115    0.0112 (6 df)  gate auth - random    +0.0081 [−0.0094, +0.0244]  +7%       +0.7 [-0.8, +2.3]

  Neural, ∅                     0.109    0.0229 (6 df)  input auth - empty    +0.0021 [−0.0310, +0.0392]  +2%       +0.1 [-1.6, +1.8]

  Neural, ∅                     0.109    0.0229 (6 df)  input auth - rewired  +0.0031 [−0.0178, +0.0213]  +3%       +0.1 [-0.7, +1.0]

  Neural, ∅                     0.109    0.0229 (6 df)  gate auth - none      +0.0002 [−0.0354, +0.0374]  +0%       +0.0 [-1.8, +1.8]

  Neural, ∅                     0.109    0.0229 (6 df)  gate auth - roots     +0.0021 [−0.0274, +0.0312]  +2%       +0.1 [-1.3, +1.6]

  Neural, ∅                     0.109    0.0229 (6 df)  gate auth - dp        +0.0014 [−0.0312, +0.0352]  +1%       +0.1 [-1.5, +1.7]

  Neural, ∅                     0.109    0.0229 (6 df)  gate auth - random    −0.0025 [−0.0311, +0.0273]  -2%       -0.1 [-1.5, +1.3]

  Neural, authored graph        0.117    0.0155 (6 df)  input auth - empty    −0.0045 [−0.0264, +0.0182]  -4%       -0.3 [-1.9, +1.2]

  Neural, authored graph        0.117    0.0155 (6 df)  input auth - rewired  −0.0034 [−0.0277, +0.0208]  -3%       -0.2 [-1.9, +1.5]

  Neural, authored graph        0.117    0.0155 (6 df)  gate auth - none      +0.0161 [−0.0043, +0.0355]  +14%      +1.0 [-0.3, +2.6]

  Neural, authored graph        0.117    0.0155 (6 df)  gate auth - roots     +0.0013 [−0.0244, +0.0277]  +1%       +0.1 [-1.7, +1.9]

  Neural, authored graph        0.117    0.0155 (6 df)  gate auth - dp        +0.0094 [−0.0155, +0.0347]  +8%       +0.6 [-1.0, +2.5]

  Neural, authored graph        0.117    0.0155 (6 df)  gate auth - random    +0.0156 [−0.0043, +0.0357]  +13%      +1.0 [-0.2, +2.5]

  Neural, rewired graph         0.125    0.0141 (6 df)  input auth - empty    +0.0004 [−0.0180, +0.0185]  +0%       +0.0 [-1.4, +1.4]

  Neural, rewired graph         0.125    0.0141 (6 df)  input auth - rewired  +0.0174 [−0.0019, +0.0371]  +14%      +1.2 [-0.1, +3.1]

  Neural, rewired graph         0.125    0.0141 (6 df)  gate auth - none      +0.0009 [−0.0287, +0.0272]  +1%       +0.1 [-2.1, +2.1]

  Neural, rewired graph         0.125    0.0141 (6 df)  gate auth - roots     −0.0010 [−0.0366, +0.0351]  -1%       -0.1 [-2.7, +2.6]

  Neural, rewired graph         0.125    0.0141 (6 df)  gate auth - dp        −0.0006 [−0.0358, +0.0377]  -0%       -0.0 [-2.7, +2.8]

  Neural, rewired graph         0.125    0.0141 (6 df)  gate auth - random    +0.0037 [−0.0213, +0.0291]  +3%       +0.3 [-1.6, +2.1]

  Neural, undirected relations  0.126    0.0164 (6 df)  input auth - empty    −0.0045 [−0.0295, +0.0195]  -4%       -0.3 [-2.0, +1.2]

  Neural, undirected relations  0.126    0.0164 (6 df)  input auth - rewired  −0.0047 [−0.0276, +0.0155]  -4%       -0.3 [-1.7, +1.0]

  Neural, undirected relations  0.126    0.0164 (6 df)  gate auth - none      +0.0160 [−0.0059, +0.0393]  +13%      +1.0 [-0.3, +2.7]

  Neural, undirected relations  0.126    0.0164 (6 df)  gate auth - roots     +0.0017 [−0.0210, +0.0240]  +1%       +0.1 [-1.4, +1.6]

  Neural, undirected relations  0.126    0.0164 (6 df)  gate auth - dp        +0.0032 [−0.0186, +0.0264]  +3%       +0.2 [-1.2, +1.7]

  Neural, undirected relations  0.126    0.0164 (6 df)  gate auth - random    +0.0177 [−0.0013, +0.0393]  +14%      +1.1 [-0.1, +2.7]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2c-target-sym** DBE-KT22, subsample 0, target rule, sym

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.120    0.0120 (6 df)  input auth - empty    +0.0176 [−0.0012, +0.0381]  +15%      +1.5 [-0.1, +3.6]

  PA-PFA, α = 0                 0.120    0.0120 (6 df)  input auth - rewired  +0.0085 [−0.0035, +0.0227]  +7%       +0.7 [-0.3, +2.1]

  PA-PFA, α = 0                 0.120    0.0120 (6 df)  gate auth - none      +0.0096 [−0.0142, +0.0321]  +8%       +0.8 [-1.2, +2.9]

  PA-PFA, α = 0                 0.120    0.0120 (6 df)  gate auth - roots     +0.0028 [−0.0206, +0.0260]  +2%       +0.2 [-1.8, +2.3]

  PA-PFA, α = 0                 0.120    0.0120 (6 df)  gate auth - dp        −0.0006 [−0.0227, +0.0215]  -0%       -0.0 [-2.0, +1.9]

  PA-PFA, α = 0                 0.120    0.0120 (6 df)  gate auth - random    +0.0028 [−0.0147, +0.0187]  +2%       +0.2 [-1.2, +1.6]

  PA-PFA, α = 1                 0.120    0.0122 (6 df)  input auth - empty    +0.0176 [−0.0017, +0.0383]  +15%      +1.4 [-0.1, +3.6]

  PA-PFA, α = 1                 0.120    0.0122 (6 df)  input auth - rewired  +0.0079 [−0.0043, +0.0223]  +7%       +0.6 [-0.3, +2.0]

  PA-PFA, α = 1                 0.120    0.0122 (6 df)  gate auth - none      +0.0110 [−0.0133, +0.0340]  +9%       +0.9 [-1.1, +3.1]

  PA-PFA, α = 1                 0.120    0.0122 (6 df)  gate auth - roots     +0.0037 [−0.0199, +0.0272]  +3%       +0.3 [-1.7, +2.4]

  PA-PFA, α = 1                 0.120    0.0122 (6 df)  gate auth - dp        +0.0004 [−0.0224, +0.0229]  +0%       +0.0 [-1.9, +2.0]

  PA-PFA, α = 1                 0.120    0.0122 (6 df)  gate auth - random    +0.0038 [−0.0140, +0.0200]  +3%       +0.3 [-1.2, +1.7]

  PA-PFA, α = 6                 0.122    0.0126 (6 df)  input auth - empty    +0.0163 [−0.0038, +0.0380]  +13%      +1.3 [-0.3, +3.4]

  PA-PFA, α = 6                 0.122    0.0126 (6 df)  input auth - rewired  +0.0065 [−0.0055, +0.0206]  +5%       +0.5 [-0.5, +1.8]

  PA-PFA, α = 6                 0.122    0.0126 (6 df)  gate auth - none      +0.0136 [−0.0108, +0.0374]  +11%      +1.1 [-0.8, +3.3]

  PA-PFA, α = 6                 0.122    0.0126 (6 df)  gate auth - roots     +0.0090 [−0.0149, +0.0319]  +7%       +0.7 [-1.2, +2.7]

  PA-PFA, α = 6                 0.122    0.0126 (6 df)  gate auth - dp        +0.0046 [−0.0180, +0.0268]  +4%       +0.4 [-1.4, +2.4]

  PA-PFA, α = 6                 0.122    0.0126 (6 df)  gate auth - random    +0.0060 [−0.0118, +0.0223]  +5%       +0.5 [-0.9, +1.9]

  PA-PFA refitted, α = 0        0.115    0.0112 (6 df)  input auth - empty    +0.0128 [−0.0051, +0.0315]  +11%      +1.1 [-0.4, +3.2]

  PA-PFA refitted, α = 0        0.115    0.0112 (6 df)  input auth - rewired  +0.0060 [−0.0056, +0.0196]  +5%       +0.5 [-0.5, +1.9]

  PA-PFA refitted, α = 0        0.115    0.0112 (6 df)  gate auth - none      +0.0093 [−0.0143, +0.0315]  +8%       +0.8 [-1.3, +3.1]

  PA-PFA refitted, α = 0        0.115    0.0112 (6 df)  gate auth - roots     +0.0025 [−0.0223, +0.0269]  +2%       +0.2 [-2.1, +2.5]

  PA-PFA refitted, α = 0        0.115    0.0112 (6 df)  gate auth - dp        −0.0015 [−0.0242, +0.0218]  -1%       -0.1 [-2.4, +2.0]

  PA-PFA refitted, α = 0        0.115    0.0112 (6 df)  gate auth - random    +0.0036 [−0.0143, +0.0206]  +3%       +0.3 [-1.3, +1.9]

  PA-PFA refitted, α = 1        0.115    0.0112 (6 df)  input auth - empty    +0.0129 [−0.0050, +0.0318]  +11%      +1.2 [-0.4, +3.2]

  PA-PFA refitted, α = 1        0.115    0.0112 (6 df)  input auth - rewired  +0.0057 [−0.0056, +0.0191]  +5%       +0.5 [-0.5, +1.9]

  PA-PFA refitted, α = 1        0.115    0.0112 (6 df)  gate auth - none      +0.0106 [−0.0135, +0.0329]  +9%       +0.9 [-1.2, +3.3]

  PA-PFA refitted, α = 1        0.115    0.0112 (6 df)  gate auth - roots     +0.0034 [−0.0215, +0.0280]  +3%       +0.3 [-2.0, +2.6]

  PA-PFA refitted, α = 1        0.115    0.0112 (6 df)  gate auth - dp        −0.0006 [−0.0235, +0.0227]  -1%       -0.1 [-2.3, +2.1]

  PA-PFA refitted, α = 1        0.115    0.0112 (6 df)  gate auth - random    +0.0045 [−0.0135, +0.0214]  +4%       +0.4 [-1.2, +2.0]

  PA-PFA refitted, α = 6        0.115    0.0111 (6 df)  input auth - empty    +0.0133 [−0.0045, +0.0325]  +12%      +1.2 [-0.4, +3.3]

  PA-PFA refitted, α = 6        0.115    0.0111 (6 df)  input auth - rewired  +0.0057 [−0.0050, +0.0181]  +5%       +0.5 [-0.4, +1.8]

  PA-PFA refitted, α = 6        0.115    0.0111 (6 df)  gate auth - none      +0.0149 [−0.0089, +0.0375]  +13%      +1.3 [-0.8, +3.8]

  PA-PFA refitted, α = 6        0.115    0.0111 (6 df)  gate auth - roots     +0.0083 [−0.0164, +0.0322]  +7%       +0.7 [-1.5, +3.1]

  PA-PFA refitted, α = 6        0.115    0.0111 (6 df)  gate auth - dp        +0.0036 [−0.0187, +0.0260]  +3%       +0.3 [-1.8, +2.5]

  PA-PFA refitted, α = 6        0.115    0.0111 (6 df)  gate auth - random    +0.0081 [−0.0094, +0.0244]  +7%       +0.7 [-0.8, +2.4]

  Neural, ∅                     0.109    0.0223 (6 df)  input auth - empty    +0.0143 [−0.0137, +0.0501]  +13%      +0.6 [-0.6, +2.3]

  Neural, ∅                     0.109    0.0223 (6 df)  input auth - rewired  +0.0029 [−0.0148, +0.0214]  +3%       +0.1 [-0.7, +1.1]

  Neural, ∅                     0.109    0.0223 (6 df)  gate auth - none      +0.0002 [−0.0354, +0.0374]  +0%       +0.0 [-1.8, +1.9]

  Neural, ∅                     0.109    0.0223 (6 df)  gate auth - roots     +0.0021 [−0.0274, +0.0312]  +2%       +0.1 [-1.4, +1.6]

  Neural, ∅                     0.109    0.0223 (6 df)  gate auth - dp        +0.0014 [−0.0312, +0.0352]  +1%       +0.1 [-1.6, +1.8]

  Neural, ∅                     0.109    0.0223 (6 df)  gate auth - random    −0.0025 [−0.0311, +0.0273]  -2%       -0.1 [-1.5, +1.3]

  Neural, authored graph        0.117    0.0090 (6 df)  input auth - empty    −0.0060 [−0.0174, +0.0059]  -5%       -0.7 [-2.2, +0.7]

  Neural, authored graph        0.117    0.0090 (6 df)  input auth - rewired  −0.0046 [−0.0187, +0.0101]  -4%       -0.5 [-2.1, +1.1]

  Neural, authored graph        0.117    0.0090 (6 df)  gate auth - none      +0.0161 [−0.0043, +0.0355]  +14%      +1.8 [-0.5, +4.5]

  Neural, authored graph        0.117    0.0090 (6 df)  gate auth - roots     +0.0013 [−0.0244, +0.0277]  +1%       +0.1 [-2.9, +3.2]

  Neural, authored graph        0.117    0.0090 (6 df)  gate auth - dp        +0.0094 [−0.0155, +0.0347]  +8%       +1.0 [-1.8, +4.3]

  Neural, authored graph        0.117    0.0090 (6 df)  gate auth - random    +0.0156 [−0.0043, +0.0357]  +13%      +1.7 [-0.4, +4.3]

  Neural, rewired graph         0.125    0.0152 (6 df)  input auth - empty    −0.0000 [−0.0156, +0.0158]  -0%       -0.0 [-1.1, +1.1]

  Neural, rewired graph         0.125    0.0152 (6 df)  input auth - rewired  +0.0078 [−0.0122, +0.0311]  +6%       +0.5 [-0.8, +2.2]

  Neural, rewired graph         0.125    0.0152 (6 df)  gate auth - none      +0.0009 [−0.0287, +0.0272]  +1%       +0.1 [-1.9, +1.9]

  Neural, rewired graph         0.125    0.0152 (6 df)  gate auth - roots     −0.0010 [−0.0366, +0.0351]  -1%       -0.1 [-2.5, +2.4]

  Neural, rewired graph         0.125    0.0152 (6 df)  gate auth - dp        −0.0006 [−0.0358, +0.0377]  -0%       -0.0 [-2.5, +2.6]

  Neural, rewired graph         0.125    0.0152 (6 df)  gate auth - random    +0.0037 [−0.0213, +0.0291]  +3%       +0.2 [-1.5, +1.9]

  Neural, undirected relations  0.126    0.0128 (6 df)  input auth - empty    −0.0030 [−0.0212, +0.0164]  -2%       -0.2 [-1.9, +1.3]

  Neural, undirected relations  0.126    0.0128 (6 df)  input auth - rewired  −0.0076 [−0.0212, +0.0065]  -6%       -0.6 [-1.8, +0.5]

  Neural, undirected relations  0.126    0.0128 (6 df)  gate auth - none      +0.0160 [−0.0059, +0.0393]  +13%      +1.2 [-0.4, +3.4]

  Neural, undirected relations  0.126    0.0128 (6 df)  gate auth - roots     +0.0017 [−0.0210, +0.0240]  +1%       +0.1 [-1.8, +2.1]

  Neural, undirected relations  0.126    0.0128 (6 df)  gate auth - dp        +0.0032 [−0.0186, +0.0264]  +3%       +0.2 [-1.5, +2.2]

  Neural, undirected relations  0.126    0.0128 (6 df)  gate auth - random    +0.0177 [−0.0013, +0.0393]  +14%      +1.4 [-0.1, +3.5]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2c-target-gkt** DBE-KT22, subsample 0, target rule, gkt

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.084    0.0314 (6 df)  input auth - empty    +0.0530 [+0.0159, +0.1096]  +63%      +1.7 [+0.4, +3.8]

  PA-PFA, α = 0                 0.084    0.0314 (6 df)  input auth - rewired  +0.0368 [−0.0016, +0.0954]  +44%      +1.2 [-0.1, +3.1]

  PA-PFA, α = 0                 0.084    0.0314 (6 df)  gate auth - none      +0.0268 [+0.0227, +0.0311]  +32%      +0.9 [+0.4, +1.3]

  PA-PFA, α = 0                 0.084    0.0314 (6 df)  gate auth - roots     −0.0013 [−0.0023, −0.0004]  -2%       -0.0 [-0.1, -0.0]

  PA-PFA, α = 0                 0.084    0.0314 (6 df)  gate auth - dp        +0.0198 [+0.0161, +0.0235]  +23%      +0.6 [+0.3, +1.0]

  PA-PFA, α = 0                 0.084    0.0314 (6 df)  gate auth - random    +0.0099 [+0.0058, +0.0142]  +12%      +0.3 [+0.1, +0.6]

  PA-PFA, α = 1                 0.085    0.0314 (6 df)  input auth - empty    +0.0532 [+0.0161, +0.1096]  +63%      +1.7 [+0.4, +3.8]

  PA-PFA, α = 1                 0.085    0.0314 (6 df)  input auth - rewired  +0.0372 [−0.0014, +0.0959]  +44%      +1.2 [-0.0, +3.1]

  PA-PFA, α = 1                 0.085    0.0314 (6 df)  gate auth - none      +0.0265 [+0.0223, +0.0309]  +31%      +0.8 [+0.4, +1.3]

  PA-PFA, α = 1                 0.085    0.0314 (6 df)  gate auth - roots     −0.0017 [−0.0028, −0.0006]  -2%       -0.1 [-0.1, -0.0]

  PA-PFA, α = 1                 0.085    0.0314 (6 df)  gate auth - dp        +0.0195 [+0.0156, +0.0233]  +23%      +0.6 [+0.3, +1.0]

  PA-PFA, α = 1                 0.085    0.0314 (6 df)  gate auth - random    +0.0101 [+0.0059, +0.0145]  +12%      +0.3 [+0.1, +0.6]

  PA-PFA, α = 6                 0.086    0.0312 (6 df)  input auth - empty    +0.0528 [+0.0140, +0.1078]  +62%      +1.7 [+0.3, +3.8]

  PA-PFA, α = 6                 0.086    0.0312 (6 df)  input auth - rewired  +0.0374 [−0.0025, +0.0944]  +44%      +1.2 [-0.1, +3.1]

  PA-PFA, α = 6                 0.086    0.0312 (6 df)  gate auth - none      +0.0274 [+0.0231, +0.0316]  +32%      +0.9 [+0.4, +1.4]

  PA-PFA, α = 6                 0.086    0.0312 (6 df)  gate auth - roots     +0.0009 [+0.0001, +0.0020]  +1%       +0.0 [+0.0, +0.1]

  PA-PFA, α = 6                 0.086    0.0312 (6 df)  gate auth - dp        +0.0209 [+0.0172, +0.0246]  +24%      +0.7 [+0.3, +1.1]

  PA-PFA, α = 6                 0.086    0.0312 (6 df)  gate auth - random    +0.0109 [+0.0065, +0.0156]  +13%      +0.3 [+0.1, +0.6]

  PA-PFA refitted, α = 0        0.081    0.0326 (6 df)  input auth - empty    +0.0578 [+0.0219, +0.1169]  +71%      +1.8 [+0.4, +4.0]

  PA-PFA refitted, α = 0        0.081    0.0326 (6 df)  input auth - rewired  +0.0439 [+0.0054, +0.1047]  +54%      +1.3 [+0.1, +3.3]

  PA-PFA refitted, α = 0        0.081    0.0326 (6 df)  gate auth - none      +0.0273 [+0.0231, +0.0316]  +34%      +0.8 [+0.4, +1.3]

  PA-PFA refitted, α = 0        0.081    0.0326 (6 df)  gate auth - roots     −0.0016 [−0.0029, −0.0005]  -2%       -0.1 [-0.1, -0.0]

  PA-PFA refitted, α = 0        0.081    0.0326 (6 df)  gate auth - dp        +0.0192 [+0.0153, +0.0231]  +24%      +0.6 [+0.3, +1.0]

  PA-PFA refitted, α = 0        0.081    0.0326 (6 df)  gate auth - random    +0.0083 [+0.0037, +0.0130]  +10%      +0.3 [+0.1, +0.5]

  PA-PFA refitted, α = 1        0.082    0.0326 (6 df)  input auth - empty    +0.0578 [+0.0219, +0.1170]  +71%      +1.8 [+0.4, +4.0]

  PA-PFA refitted, α = 1        0.082    0.0326 (6 df)  input auth - rewired  +0.0439 [+0.0053, +0.1047]  +54%      +1.3 [+0.1, +3.3]

  PA-PFA refitted, α = 1        0.082    0.0326 (6 df)  gate auth - none      +0.0272 [+0.0229, +0.0315]  +33%      +0.8 [+0.4, +1.3]

  PA-PFA refitted, α = 1        0.082    0.0326 (6 df)  gate auth - roots     −0.0017 [−0.0030, −0.0005]  -2%       -0.1 [-0.1, -0.0]

  PA-PFA refitted, α = 1        0.082    0.0326 (6 df)  gate auth - dp        +0.0191 [+0.0152, +0.0231]  +23%      +0.6 [+0.3, +1.0]

  PA-PFA refitted, α = 1        0.082    0.0326 (6 df)  gate auth - random    +0.0082 [+0.0037, +0.0130]  +10%      +0.3 [+0.1, +0.5]

  PA-PFA refitted, α = 6        0.082    0.0326 (6 df)  input auth - empty    +0.0575 [+0.0217, +0.1168]  +70%      +1.8 [+0.4, +3.9]

  PA-PFA refitted, α = 6        0.082    0.0326 (6 df)  input auth - rewired  +0.0437 [+0.0050, +0.1041]  +54%      +1.3 [+0.1, +3.3]

  PA-PFA refitted, α = 6        0.082    0.0326 (6 df)  gate auth - none      +0.0287 [+0.0244, +0.0330]  +35%      +0.9 [+0.4, +1.4]

  PA-PFA refitted, α = 6        0.082    0.0326 (6 df)  gate auth - roots     +0.0004 [−0.0003, +0.0013]  +1%       +0.0 [-0.0, +0.0]

  PA-PFA refitted, α = 6        0.082    0.0326 (6 df)  gate auth - dp        +0.0209 [+0.0170, +0.0246]  +26%      +0.6 [+0.3, +1.0]

  PA-PFA refitted, α = 6        0.082    0.0326 (6 df)  gate auth - random    +0.0093 [+0.0047, +0.0141]  +11%      +0.3 [+0.1, +0.5]

  Neural, ∅                     0.140    0.0077 (6 df)  input auth - empty    −0.0098 [−0.0202, +0.0018]  -7%       -1.3 [-3.2, +0.2]

  Neural, ∅                     0.140    0.0077 (6 df)  input auth - rewired  −0.0082 [−0.0211, +0.0053]  -6%       -1.1 [-3.0, +0.6]

  Neural, ∅                     0.140    0.0077 (6 df)  gate auth - none      −0.0041 [−0.0079, +0.0001]  -3%       -0.5 [-1.2, +0.0]

  Neural, ∅                     0.140    0.0077 (6 df)  gate auth - roots     +0.0006 [+0.0000, +0.0014]  +0%       +0.1 [+0.0, +0.2]

  Neural, ∅                     0.140    0.0077 (6 df)  gate auth - dp        −0.0034 [−0.0071, +0.0002]  -2%       -0.4 [-1.0, +0.0]

  Neural, ∅                     0.140    0.0077 (6 df)  gate auth - random    −0.0039 [−0.0083, +0.0008]  -3%       -0.5 [-1.2, +0.1]

  Neural, authored graph        0.107    0.0115 (6 df)  input auth - empty    +0.0218 [+0.0112, +0.0323]  +20%      +1.9 [+0.6, +3.5]

  Neural, authored graph        0.107    0.0115 (6 df)  input auth - rewired  +0.0062 [−0.0117, +0.0254]  +6%       +0.5 [-1.0, +2.4]

  Neural, authored graph        0.107    0.0115 (6 df)  gate auth - none      +0.0027 [−0.0028, +0.0084]  +2%       +0.2 [-0.2, +0.8]

  Neural, authored graph        0.107    0.0115 (6 df)  gate auth - roots     +0.0002 [−0.0006, +0.0011]  +0%       +0.0 [-0.1, +0.1]

  Neural, authored graph        0.107    0.0115 (6 df)  gate auth - dp        +0.0025 [−0.0005, +0.0059]  +2%       +0.2 [-0.0, +0.6]

  Neural, authored graph        0.107    0.0115 (6 df)  gate auth - random    −0.0089 [−0.0137, −0.0043]  -8%       -0.8 [-1.4, -0.3]

  Neural, rewired graph         0.170    0.0107 (6 df)  input auth - empty    −0.0250 [−0.0424, −0.0081]  -15%      -2.3 [-4.6, -0.7]

  Neural, rewired graph         0.170    0.0107 (6 df)  input auth - rewired  −0.0082 [−0.0253, +0.0090]  -5%       -0.8 [-2.6, +0.8]

  Neural, rewired graph         0.170    0.0107 (6 df)  gate auth - none      −0.0037 [−0.0075, +0.0003]  -2%       -0.3 [-0.8, +0.0]

  Neural, rewired graph         0.170    0.0107 (6 df)  gate auth - roots     −0.0002 [−0.0014, +0.0010]  -0%       -0.0 [-0.1, +0.1]

  Neural, rewired graph         0.170    0.0107 (6 df)  gate auth - dp        −0.0041 [−0.0071, −0.0011]  -2%       -0.4 [-0.8, -0.1]

  Neural, rewired graph         0.170    0.0107 (6 df)  gate auth - random    +0.0091 [+0.0049, +0.0135]  +5%       +0.8 [+0.3, +1.6]

  Neural, undirected relations  0.104    0.0086 (6 df)  input auth - empty    +0.0307 [+0.0202, +0.0423]  +29%      +3.6 [+1.5, +6.2]

  Neural, undirected relations  0.104    0.0086 (6 df)  input auth - rewired  −0.0037 [−0.0171, +0.0095]  -4%       -0.4 [-2.1, +1.2]

  Neural, undirected relations  0.104    0.0086 (6 df)  gate auth - none      +0.0123 [+0.0070, +0.0175]  +12%      +1.4 [+0.5, +2.5]

  Neural, undirected relations  0.104    0.0086 (6 df)  gate auth - roots     +0.0001 [−0.0005, +0.0007]  +0%       +0.0 [-0.1, +0.1]

  Neural, undirected relations  0.104    0.0086 (6 df)  gate auth - dp        +0.0142 [+0.0111, +0.0174]  +14%      +1.6 [+0.7, +2.7]

  Neural, undirected relations  0.104    0.0086 (6 df)  gate auth - random    −0.0068 [−0.0109, −0.0027]  -7%       -0.8 [-1.5, -0.2]
  -----------------------------------------------------------------------------------------------------------------------------------

## DBE-KT22, subsample 1

*DBE-KT22, subsample 1.* 942 decision points of 227 test learners. PA-PFA prerequisite weights (pass, attempt): fitted on all training learners +0.246, +0.117; refitted outside the subsample +0.198, +0.122. Share of the judge's values explained by KC: PA-PFA, α = 0 V 0.97, PA-PFA, α = 0 P 0.78, PA-PFA, α = 1 V 0.97, PA-PFA, α = 1 P 0.78, PA-PFA, α = 6 V 0.94, PA-PFA, α = 6 P 0.77, PA-PFA refitted, α = 0 V 0.97, PA-PFA refitted, α = 0 P 0.78, PA-PFA refitted, α = 1 V 0.97, PA-PFA refitted, α = 1 P 0.78, PA-PFA refitted, α = 6 V 0.94, PA-PFA refitted, α = 6 P 0.77, Neural, ∅ V 0.56, Neural, ∅ P 0.43, Neural, authored graph V 0.54, Neural, authored graph P 0.42, Neural, rewired graph V 0.64, Neural, rewired graph P 0.46, Neural, undirected relations V 0.56, Neural, undirected relations P 0.40.

First-attempt AUC of the decision models: empty|0 0.8157, empty|1 0.8167, empty|2 0.8160, expert_emb|0 0.8162, expert_emb|1 0.8173, expert_emb|2 0.8157, expert_dp_emb|0 0.8147, expert_dp_emb|1 0.8166, expert_dp_emb|2 0.8151, sym_emb|0 0.8154, sym_emb|1 0.8149, sym_emb|2 0.8171, symrw_emb|0 0.8116, symrw_emb|1 0.8158, symrw_emb|2 0.8161, gkt_empty|0 0.7944, gkt_empty|1 0.7962, gkt_empty|2 0.7958, gkt_auth|0 0.7974, gkt_auth|1 0.8009, gkt_auth|2 0.8018, gkt_authdp|0 0.7806, gkt_authdp|1 0.7826, gkt_authdp|2 0.7829.

**Table S33.2d-gain-anchors** DBE-KT22, subsample 1, gain rule: mean loss of the anchors

  ----------------------------------------------------------------------------
  Judge                         random  kc_rate_rule  largest_gamma  reference
  ----------------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0                 0.464   0.477         0.001          0.000

  PA-PFA, α = 1                 0.529   0.555         0.001          0.001

  PA-PFA, α = 6                 0.826   0.909         0.016          0.018

  PA-PFA refitted, α = 0        0.450   0.465         0.001          0.001

  PA-PFA refitted, α = 1        0.518   0.546         0.001          0.001

  PA-PFA refitted, α = 6        0.825   0.913         0.016          0.019

  Neural, ∅                     0.246   0.228         0.157          0.157

  Neural, authored graph        0.223   0.217         0.098          0.099

  Neural, rewired graph         0.288   0.294         0.046          0.048

  Neural, undirected relations  0.234   0.208         0.089          0.090
  ----------------------------------------------------------------------------

**Table S33.2d-gain-probe** DBE-KT22, subsample 1, gain rule, probe

  -------------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs           
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -------------------
  PA-PFA, α = 0                 0.347    0.0298 (6 df)  input auth - empty    −0.0260 [−0.0619, +0.0060]  -8%       -0.9 [-2.2, +0.1]

  PA-PFA, α = 0                 0.347    0.0298 (6 df)  input auth - rewired  −0.0143 [−0.0635, +0.0314]  -4%       -0.5 [-2.3, +1.0]

  PA-PFA, α = 0                 0.347    0.0298 (6 df)  gate auth - none      +0.0358 [−0.0646, +0.0942]  +10%      +1.2 [-1.9, +4.0]

  PA-PFA, α = 0                 0.347    0.0298 (6 df)  gate auth - roots     −0.0015 [−0.1078, +0.1067]  -0%       -0.1 [-4.2, +4.0]

  PA-PFA, α = 0                 0.347    0.0298 (6 df)  gate auth - dp        +0.0460 [−0.0587, +0.1477]  +13%      +1.5 [-2.1, +5.6]

  PA-PFA, α = 0                 0.347    0.0298 (6 df)  gate auth - random    −0.0004 [−0.0791, +0.0710]  -0%       -0.0 [-2.9, +2.5]

  PA-PFA, α = 1                 0.421    0.0275 (6 df)  input auth - empty    −0.0260 [−0.0596, +0.0042]  -6%       -0.9 [-2.4, +0.1]

  PA-PFA, α = 1                 0.421    0.0275 (6 df)  input auth - rewired  −0.0133 [−0.0585, +0.0291]  -3%       -0.5 [-2.4, +1.1]

  PA-PFA, α = 1                 0.421    0.0275 (6 df)  gate auth - none      +0.0247 [−0.0804, +0.0833]  +6%       +0.9 [-2.6, +3.9]

  PA-PFA, α = 1                 0.421    0.0275 (6 df)  gate auth - roots     −0.0013 [−0.1108, +0.1086]  -0%       -0.0 [-4.7, +4.6]

  PA-PFA, α = 1                 0.421    0.0275 (6 df)  gate auth - dp        +0.0424 [−0.0652, +0.1447]  +10%      +1.5 [-2.6, +5.9]

  PA-PFA, α = 1                 0.421    0.0275 (6 df)  gate auth - random    −0.0071 [−0.0906, +0.0678]  -2%       -0.3 [-3.7, +2.6]

  PA-PFA, α = 6                 0.761    0.0188 (6 df)  input auth - empty    −0.0257 [−0.0524, −0.0007]  -3%       -1.4 [-3.1, -0.0]

  PA-PFA, α = 6                 0.761    0.0188 (6 df)  input auth - rewired  −0.0088 [−0.0395, +0.0209]  -1%       -0.5 [-2.3, +1.1]

  PA-PFA, α = 6                 0.761    0.0188 (6 df)  gate auth - none      −0.0220 [−0.1431, +0.0668]  -3%       -1.2 [-7.5, +3.7]

  PA-PFA, α = 6                 0.761    0.0188 (6 df)  gate auth - roots     +0.0015 [−0.1422, +0.1457]  +0%       +0.1 [-8.1, +7.9]

  PA-PFA, α = 6                 0.761    0.0188 (6 df)  gate auth - dp        +0.0281 [−0.0991, +0.1545]  +4%       +1.5 [-5.7, +9.0]

  PA-PFA, α = 6                 0.761    0.0188 (6 df)  gate auth - random    −0.0339 [−0.1410, +0.0681]  -4%       -1.8 [-8.1, +3.6]

  PA-PFA refitted, α = 0        0.340    0.0246 (6 df)  input auth - empty    −0.0256 [−0.0551, −0.0005]  -8%       -1.0 [-2.5, -0.0]

  PA-PFA refitted, α = 0        0.340    0.0246 (6 df)  input auth - rewired  −0.0121 [−0.0527, +0.0252]  -4%       -0.5 [-2.4, +1.0]

  PA-PFA refitted, α = 0        0.340    0.0246 (6 df)  gate auth - none      +0.0204 [−0.0785, +0.0789]  +6%       +0.8 [-2.8, +4.0]

  PA-PFA refitted, α = 0        0.340    0.0246 (6 df)  gate auth - roots     −0.0011 [−0.1065, +0.1061]  -0%       -0.0 [-5.0, +4.9]

  PA-PFA refitted, α = 0        0.340    0.0246 (6 df)  gate auth - dp        +0.0361 [−0.0670, +0.1345]  +11%      +1.5 [-2.9, +6.0]

  PA-PFA refitted, α = 0        0.340    0.0246 (6 df)  gate auth - random    −0.0126 [−0.0912, +0.0586]  -4%       -0.5 [-4.2, +2.5]

  PA-PFA refitted, α = 1        0.417    0.0221 (6 df)  input auth - empty    −0.0257 [−0.0529, −0.0021]  -6%       -1.2 [-2.7, -0.1]

  PA-PFA refitted, α = 1        0.417    0.0221 (6 df)  input auth - rewired  −0.0112 [−0.0478, +0.0230]  -3%       -0.5 [-2.4, +1.1]

  PA-PFA refitted, α = 1        0.417    0.0221 (6 df)  gate auth - none      +0.0086 [−0.0958, +0.0666]  +2%       +0.4 [-3.9, +3.9]

  PA-PFA refitted, α = 1        0.417    0.0221 (6 df)  gate auth - roots     −0.0009 [−0.1101, +0.1093]  -0%       -0.0 [-5.8, +5.7]

  PA-PFA refitted, α = 1        0.417    0.0221 (6 df)  gate auth - dp        +0.0322 [−0.0737, +0.1323]  +8%       +1.5 [-3.7, +6.7]

  PA-PFA refitted, α = 1        0.417    0.0221 (6 df)  gate auth - random    −0.0198 [−0.1027, +0.0551]  -5%       -0.9 [-5.2, +2.6]

  PA-PFA refitted, α = 6        0.768    0.0128 (6 df)  input auth - empty    −0.0257 [−0.0457, −0.0067]  -3%       -2.0 [-4.1, -0.4]

  PA-PFA refitted, α = 6        0.768    0.0128 (6 df)  input auth - rewired  −0.0074 [−0.0302, +0.0132]  -1%       -0.6 [-2.5, +1.1]

  PA-PFA refitted, α = 6        0.768    0.0128 (6 df)  gate auth - none      −0.0410 [−0.1665, +0.0498]  -5%       -3.2 [-12.9, +4.0]

  PA-PFA refitted, α = 6        0.768    0.0128 (6 df)  gate auth - roots     +0.0016 [−0.1466, +0.1502]  +0%       +0.1 [-12.3, +12.0]

  PA-PFA refitted, α = 6        0.768    0.0128 (6 df)  gate auth - dp        +0.0161 [−0.1140, +0.1440]  +2%       +1.3 [-9.6, +12.2]

  PA-PFA refitted, α = 6        0.768    0.0128 (6 df)  gate auth - random    −0.0491 [−0.1595, +0.0556]  -6%       -3.8 [-13.6, +4.3]

  Neural, ∅                     0.101    0.0333 (6 df)  input auth - empty    +0.0194 [−0.0209, +0.0686]  +19%      +0.6 [-0.7, +2.2]

  Neural, ∅                     0.101    0.0333 (6 df)  input auth - rewired  +0.0157 [−0.0178, +0.0482]  +16%      +0.5 [-0.5, +1.6]

  Neural, ∅                     0.101    0.0333 (6 df)  gate auth - none      +0.0078 [−0.0352, +0.0533]  +8%       +0.2 [-1.2, +1.8]

  Neural, ∅                     0.101    0.0333 (6 df)  gate auth - roots     −0.0011 [−0.0292, +0.0273]  -1%       -0.0 [-1.0, +0.9]

  Neural, ∅                     0.101    0.0333 (6 df)  gate auth - dp        +0.0094 [−0.0243, +0.0444]  +9%       +0.3 [-0.7, +1.5]

  Neural, ∅                     0.101    0.0333 (6 df)  gate auth - random    −0.0524 [−0.0868, −0.0131]  -52%      -1.6 [-3.2, -0.3]

  Neural, authored graph        0.081    0.0147 (6 df)  input auth - empty    −0.0082 [−0.0245, +0.0156]  -10%      -0.6 [-2.0, +1.0]

  Neural, authored graph        0.081    0.0147 (6 df)  input auth - rewired  +0.0036 [−0.0176, +0.0279]  +4%       +0.2 [-1.2, +2.1]

  Neural, authored graph        0.081    0.0147 (6 df)  gate auth - none      −0.0175 [−0.0291, −0.0047]  -22%      -1.2 [-2.4, -0.3]

  Neural, authored graph        0.081    0.0147 (6 df)  gate auth - roots     −0.0003 [−0.0164, +0.0154]  -0%       -0.0 [-1.1, +1.1]

  Neural, authored graph        0.081    0.0147 (6 df)  gate auth - dp        +0.0009 [−0.0135, +0.0169]  +1%       +0.1 [-1.0, +1.2]

  Neural, authored graph        0.081    0.0147 (6 df)  gate auth - random    −0.0743 [−0.0897, −0.0571]  -91%      -5.0 [-8.1, -2.3]

  Neural, rewired graph         0.177    0.0265 (6 df)  input auth - empty    +0.0037 [−0.0211, +0.0275]  +2%       +0.1 [-0.8, +1.1]

  Neural, rewired graph         0.177    0.0265 (6 df)  input auth - rewired  +0.0114 [−0.0273, +0.0505]  +6%       +0.4 [-1.0, +2.1]

  Neural, rewired graph         0.177    0.0265 (6 df)  gate auth - none      −0.0333 [−0.0516, −0.0153]  -19%      -1.3 [-2.4, -0.4]

  Neural, rewired graph         0.177    0.0265 (6 df)  gate auth - roots     +0.0005 [−0.0150, +0.0167]  +0%       +0.0 [-0.6, +0.7]

  Neural, rewired graph         0.177    0.0265 (6 df)  gate auth - dp        −0.0114 [−0.0324, +0.0114]  -6%       -0.4 [-1.4, +0.4]

  Neural, rewired graph         0.177    0.0265 (6 df)  gate auth - random    −0.0676 [−0.0908, −0.0388]  -38%      -2.6 [-4.4, -1.0]

  Neural, undirected relations  0.105    0.0171 (6 df)  input auth - empty    −0.0160 [−0.0355, −0.0009]  -15%      -0.9 [-2.3, -0.0]

  Neural, undirected relations  0.105    0.0171 (6 df)  input auth - rewired  −0.0035 [−0.0275, +0.0143]  -3%       -0.2 [-1.7, +0.9]

  Neural, undirected relations  0.105    0.0171 (6 df)  gate auth - none      −0.0079 [−0.0310, +0.0138]  -8%       -0.5 [-2.0, +0.8]

  Neural, undirected relations  0.105    0.0171 (6 df)  gate auth - roots     +0.0001 [−0.0205, +0.0203]  +0%       +0.0 [-1.2, +1.3]

  Neural, undirected relations  0.105    0.0171 (6 df)  gate auth - dp        +0.0091 [−0.0110, +0.0315]  +9%       +0.5 [-0.7, +2.0]

  Neural, undirected relations  0.105    0.0171 (6 df)  gate auth - random    −0.0602 [−0.0757, −0.0434]  -57%      -3.5 [-5.7, -1.5]
  -------------------------------------------------------------------------------------------------------------------------------------

**Table S33.2d-gain-sym** DBE-KT22, subsample 1, gain rule, sym

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.347    0.0258 (6 df)  input auth - empty    −0.0070 [−0.0498, +0.0240]  -2%       -0.3 [-2.0, +1.0]

  PA-PFA, α = 0                 0.347    0.0258 (6 df)  input auth - rewired  −0.0625 [−0.1047, −0.0252]  -18%      -2.4 [-4.8, -0.7]

  PA-PFA, α = 0                 0.347    0.0258 (6 df)  gate auth - none      +0.0358 [−0.0646, +0.0942]  +10%      +1.4 [-2.2, +4.7]

  PA-PFA, α = 0                 0.347    0.0258 (6 df)  gate auth - roots     −0.0015 [−0.1078, +0.1067]  -0%       -0.1 [-4.9, +4.6]

  PA-PFA, α = 0                 0.347    0.0258 (6 df)  gate auth - dp        +0.0460 [−0.0587, +0.1477]  +13%      +1.8 [-2.4, +6.4]

  PA-PFA, α = 0                 0.347    0.0258 (6 df)  gate auth - random    −0.0004 [−0.0791, +0.0710]  -0%       -0.0 [-3.4, +2.9]

  PA-PFA, α = 1                 0.421    0.0257 (6 df)  input auth - empty    −0.0059 [−0.0489, +0.0248]  -1%       -0.2 [-1.9, +1.1]

  PA-PFA, α = 1                 0.421    0.0257 (6 df)  input auth - rewired  −0.0614 [−0.1040, −0.0238]  -15%      -2.4 [-4.8, -0.7]

  PA-PFA, α = 1                 0.421    0.0257 (6 df)  gate auth - none      +0.0247 [−0.0804, +0.0833]  +6%       +1.0 [-2.8, +4.2]

  PA-PFA, α = 1                 0.421    0.0257 (6 df)  gate auth - roots     −0.0013 [−0.1108, +0.1086]  -0%       -0.1 [-5.0, +4.9]

  PA-PFA, α = 1                 0.421    0.0257 (6 df)  gate auth - dp        +0.0424 [−0.0652, +0.1447]  +10%      +1.7 [-2.8, +6.3]

  PA-PFA, α = 1                 0.421    0.0257 (6 df)  gate auth - random    −0.0071 [−0.0906, +0.0678]  -2%       -0.3 [-4.0, +2.8]

  PA-PFA, α = 6                 0.761    0.0262 (6 df)  input auth - empty    −0.0009 [−0.0430, +0.0327]  -0%       -0.0 [-1.7, +1.3]

  PA-PFA, α = 6                 0.761    0.0262 (6 df)  input auth - rewired  −0.0557 [−0.0994, −0.0172]  -7%       -2.1 [-4.5, -0.5]

  PA-PFA, α = 6                 0.761    0.0262 (6 df)  gate auth - none      −0.0220 [−0.1431, +0.0668]  -3%       -0.8 [-5.4, +2.7]

  PA-PFA, α = 6                 0.761    0.0262 (6 df)  gate auth - roots     +0.0015 [−0.1422, +0.1457]  +0%       +0.1 [-5.8, +5.6]

  PA-PFA, α = 6                 0.761    0.0262 (6 df)  gate auth - dp        +0.0281 [−0.0991, +0.1545]  +4%       +1.1 [-4.1, +6.4]

  PA-PFA, α = 6                 0.761    0.0262 (6 df)  gate auth - random    −0.0339 [−0.1410, +0.0681]  -4%       -1.3 [-5.8, +2.5]

  PA-PFA refitted, α = 0        0.340    0.0224 (6 df)  input auth - empty    −0.0086 [−0.0450, +0.0178]  -3%       -0.4 [-2.1, +0.9]

  PA-PFA refitted, α = 0        0.340    0.0224 (6 df)  input auth - rewired  −0.0543 [−0.0914, −0.0215]  -16%      -2.4 [-4.8, -0.7]

  PA-PFA refitted, α = 0        0.340    0.0224 (6 df)  gate auth - none      +0.0204 [−0.0785, +0.0789]  +6%       +0.9 [-3.1, +4.4]

  PA-PFA refitted, α = 0        0.340    0.0224 (6 df)  gate auth - roots     −0.0011 [−0.1065, +0.1061]  -0%       -0.1 [-5.5, +5.3]

  PA-PFA refitted, α = 0        0.340    0.0224 (6 df)  gate auth - dp        +0.0361 [−0.0670, +0.1345]  +11%      +1.6 [-3.2, +6.6]

  PA-PFA refitted, α = 0        0.340    0.0224 (6 df)  gate auth - random    −0.0126 [−0.0912, +0.0586]  -4%       -0.6 [-4.6, +2.7]

  PA-PFA refitted, α = 1        0.417    0.0222 (6 df)  input auth - empty    −0.0074 [−0.0435, +0.0188]  -2%       -0.3 [-2.0, +0.9]

  PA-PFA refitted, α = 1        0.417    0.0222 (6 df)  input auth - rewired  −0.0530 [−0.0905, −0.0198]  -13%      -2.4 [-4.8, -0.7]

  PA-PFA refitted, α = 1        0.417    0.0222 (6 df)  gate auth - none      +0.0086 [−0.0958, +0.0666]  +2%       +0.4 [-3.9, +3.8]

  PA-PFA refitted, α = 1        0.417    0.0222 (6 df)  gate auth - roots     −0.0009 [−0.1101, +0.1093]  -0%       -0.0 [-5.8, +5.7]

  PA-PFA refitted, α = 1        0.417    0.0222 (6 df)  gate auth - dp        +0.0322 [−0.0737, +0.1323]  +8%       +1.4 [-3.6, +6.6]

  PA-PFA refitted, α = 1        0.417    0.0222 (6 df)  gate auth - random    −0.0198 [−0.1027, +0.0551]  -5%       -0.9 [-5.2, +2.6]

  PA-PFA refitted, α = 6        0.768    0.0228 (6 df)  input auth - empty    −0.0021 [−0.0369, +0.0261]  -0%       -0.1 [-1.7, +1.2]

  PA-PFA refitted, α = 6        0.768    0.0228 (6 df)  input auth - rewired  −0.0473 [−0.0851, −0.0129]  -6%       -2.1 [-4.4, -0.4]

  PA-PFA refitted, α = 6        0.768    0.0228 (6 df)  gate auth - none      −0.0410 [−0.1665, +0.0498]  -5%       -1.8 [-7.3, +2.2]

  PA-PFA refitted, α = 6        0.768    0.0228 (6 df)  gate auth - roots     +0.0016 [−0.1466, +0.1502]  +0%       +0.1 [-6.9, +6.7]

  PA-PFA refitted, α = 6        0.768    0.0228 (6 df)  gate auth - dp        +0.0161 [−0.1140, +0.1440]  +2%       +0.7 [-5.4, +6.9]

  PA-PFA refitted, α = 6        0.768    0.0228 (6 df)  gate auth - random    −0.0491 [−0.1595, +0.0556]  -6%       -2.2 [-7.7, +2.4]

  Neural, ∅                     0.101    0.0321 (6 df)  input auth - empty    +0.0050 [−0.0379, +0.0544]  +5%       +0.2 [-1.3, +1.8]

  Neural, ∅                     0.101    0.0321 (6 df)  input auth - rewired  −0.0122 [−0.0408, +0.0186]  -12%      -0.4 [-1.4, +0.6]

  Neural, ∅                     0.101    0.0321 (6 df)  gate auth - none      +0.0078 [−0.0352, +0.0533]  +8%       +0.2 [-1.2, +1.9]

  Neural, ∅                     0.101    0.0321 (6 df)  gate auth - roots     −0.0011 [−0.0292, +0.0273]  -1%       -0.0 [-1.0, +1.0]

  Neural, ∅                     0.101    0.0321 (6 df)  gate auth - dp        +0.0094 [−0.0243, +0.0444]  +9%       +0.3 [-0.8, +1.5]

  Neural, ∅                     0.101    0.0321 (6 df)  gate auth - random    −0.0524 [−0.0868, −0.0131]  -52%      -1.6 [-3.3, -0.3]

  Neural, authored graph        0.081    0.0124 (6 df)  input auth - empty    −0.0015 [−0.0219, +0.0140]  -2%       -0.1 [-1.7, +1.2]

  Neural, authored graph        0.081    0.0124 (6 df)  input auth - rewired  +0.0040 [−0.0168, +0.0224]  +5%       +0.3 [-1.4, +2.0]

  Neural, authored graph        0.081    0.0124 (6 df)  gate auth - none      −0.0175 [−0.0291, −0.0047]  -22%      -1.4 [-2.9, -0.3]

  Neural, authored graph        0.081    0.0124 (6 df)  gate auth - roots     −0.0003 [−0.0164, +0.0154]  -0%       -0.0 [-1.3, +1.3]

  Neural, authored graph        0.081    0.0124 (6 df)  gate auth - dp        +0.0009 [−0.0135, +0.0169]  +1%       +0.1 [-1.2, +1.4]

  Neural, authored graph        0.081    0.0124 (6 df)  gate auth - random    −0.0743 [−0.0897, −0.0571]  -91%      -6.0 [-9.6, -2.7]

  Neural, rewired graph         0.177    0.0148 (6 df)  input auth - empty    −0.0043 [−0.0184, +0.0119]  -2%       -0.3 [-1.4, +0.8]

  Neural, rewired graph         0.177    0.0148 (6 df)  input auth - rewired  +0.0147 [−0.0047, +0.0326]  +8%       +1.0 [-0.3, +2.6]

  Neural, rewired graph         0.177    0.0148 (6 df)  gate auth - none      −0.0333 [−0.0516, −0.0153]  -19%      -2.3 [-4.4, -0.8]

  Neural, rewired graph         0.177    0.0148 (6 df)  gate auth - roots     +0.0005 [−0.0150, +0.0167]  +0%       +0.0 [-1.1, +1.2]

  Neural, rewired graph         0.177    0.0148 (6 df)  gate auth - dp        −0.0114 [−0.0324, +0.0114]  -6%       -0.8 [-2.5, +0.7]

  Neural, rewired graph         0.177    0.0148 (6 df)  gate auth - random    −0.0676 [−0.0908, −0.0388]  -38%      -4.6 [-7.8, -1.8]

  Neural, undirected relations  0.105    0.0179 (6 df)  input auth - empty    −0.0139 [−0.0397, +0.0144]  -13%      -0.8 [-2.5, +0.8]

  Neural, undirected relations  0.105    0.0179 (6 df)  input auth - rewired  −0.0184 [−0.0392, +0.0062]  -18%      -1.0 [-2.5, +0.3]

  Neural, undirected relations  0.105    0.0179 (6 df)  gate auth - none      −0.0079 [−0.0310, +0.0138]  -8%       -0.4 [-2.0, +0.8]

  Neural, undirected relations  0.105    0.0179 (6 df)  gate auth - roots     +0.0001 [−0.0205, +0.0203]  +0%       +0.0 [-1.2, +1.2]

  Neural, undirected relations  0.105    0.0179 (6 df)  gate auth - dp        +0.0091 [−0.0110, +0.0315]  +9%       +0.5 [-0.6, +1.9]

  Neural, undirected relations  0.105    0.0179 (6 df)  gate auth - random    −0.0602 [−0.0757, −0.0434]  -57%      -3.4 [-5.5, -1.5]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2d-gain-gkt** DBE-KT22, subsample 1, gain rule, gkt

  --------------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs            
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  --------------------
  PA-PFA, α = 0                 0.008    0.0112 (6 df)  input auth - empty    +0.3825 [+0.3646, +0.4005]  +4660%    +34.0 [+15.4, +52.9]

  PA-PFA, α = 0                 0.008    0.0112 (6 df)  input auth - rewired  +0.2978 [+0.2738, +0.3202]  +3628%    +26.5 [+12.3, +41.1]

  PA-PFA, α = 0                 0.008    0.0112 (6 df)  gate auth - none      +0.0043 [+0.0005, +0.0080]  +52%      +0.4 [+0.0, +0.8]

  PA-PFA, α = 0                 0.008    0.0112 (6 df)  gate auth - roots     −0.0011 [−0.0029, +0.0004]  -14%      -0.1 [-0.3, +0.0]

  PA-PFA, α = 0                 0.008    0.0112 (6 df)  gate auth - dp        +0.0055 [+0.0025, +0.0088]  +67%      +0.5 [+0.2, +0.9]

  PA-PFA, α = 0                 0.008    0.0112 (6 df)  gate auth - random    −0.2010 [−0.2098, −0.1921]  -2449%    -17.9 [-27.5, -8.5]

  PA-PFA, α = 1                 0.010    0.0118 (6 df)  input auth - empty    +0.4580 [+0.4387, +0.4778]  +4645%    +38.7 [+17.6, +60.1]

  PA-PFA, α = 1                 0.010    0.0118 (6 df)  input auth - rewired  +0.3369 [+0.3099, +0.3615]  +3417%    +28.4 [+13.2, +44.0]

  PA-PFA, α = 1                 0.010    0.0118 (6 df)  gate auth - none      +0.0031 [−0.0010, +0.0070]  +31%      +0.3 [-0.1, +0.7]

  PA-PFA, α = 1                 0.010    0.0118 (6 df)  gate auth - roots     −0.0009 [−0.0027, +0.0006]  -10%      -0.1 [-0.3, +0.0]

  PA-PFA, α = 1                 0.010    0.0118 (6 df)  gate auth - dp        +0.0056 [+0.0025, +0.0090]  +57%      +0.5 [+0.2, +0.9]

  PA-PFA, α = 1                 0.010    0.0118 (6 df)  gate auth - random    −0.2549 [−0.2649, −0.2448]  -2585%    -21.5 [-33.1, -10.3]

  PA-PFA, α = 6                 0.034    0.0153 (6 df)  input auth - empty    +0.7896 [+0.7607, +0.8197]  +2313%    +51.7 [+23.6, +80.5]

  PA-PFA, α = 6                 0.034    0.0153 (6 df)  input auth - rewired  +0.5126 [+0.4736, +0.5485]  +1501%    +33.6 [+15.7, +52.1]

  PA-PFA, α = 6                 0.034    0.0153 (6 df)  gate auth - none      −0.0024 [−0.0076, +0.0025]  -7%       -0.2 [-0.6, +0.2]

  PA-PFA, α = 6                 0.034    0.0153 (6 df)  gate auth - roots     +0.0025 [+0.0003, +0.0049]  +7%       +0.2 [+0.0, +0.4]

  PA-PFA, α = 6                 0.034    0.0153 (6 df)  gate auth - dp        +0.0076 [+0.0040, +0.0115]  +22%      +0.5 [+0.2, +0.9]

  PA-PFA, α = 6                 0.034    0.0153 (6 df)  gate auth - random    −0.4893 [−0.5067, −0.4721]  -1433%    -32.1 [-49.4, -15.3]

  PA-PFA refitted, α = 0        0.009    0.0108 (6 df)  input auth - empty    +0.3626 [+0.3452, +0.3792]  +3861%    +33.6 [+15.2, +52.3]

  PA-PFA refitted, α = 0        0.009    0.0108 (6 df)  input auth - rewired  +0.2671 [+0.2443, +0.2880]  +2843%    +24.8 [+11.5, +38.3]

  PA-PFA refitted, α = 0        0.009    0.0108 (6 df)  gate auth - none      +0.0018 [−0.0019, +0.0054]  +20%      +0.2 [-0.2, +0.5]

  PA-PFA refitted, α = 0        0.009    0.0108 (6 df)  gate auth - roots     −0.0006 [−0.0022, +0.0008]  -7%       -0.1 [-0.2, +0.1]

  PA-PFA refitted, α = 0        0.009    0.0108 (6 df)  gate auth - dp        +0.0049 [+0.0022, +0.0079]  +52%      +0.5 [+0.1, +0.9]

  PA-PFA refitted, α = 0        0.009    0.0108 (6 df)  gate auth - random    −0.2039 [−0.2122, −0.1953]  -2171%    -18.9 [-29.1, -9.0]

  PA-PFA refitted, α = 1        0.011    0.0114 (6 df)  input auth - empty    +0.4412 [+0.4225, +0.4598]  +3861%    +38.6 [+17.6, +60.1]

  PA-PFA refitted, α = 1        0.011    0.0114 (6 df)  input auth - rewired  +0.3076 [+0.2818, +0.3310]  +2692%    +26.9 [+12.5, +41.7]

  PA-PFA refitted, α = 1        0.011    0.0114 (6 df)  gate auth - none      +0.0004 [−0.0036, +0.0042]  +4%       +0.0 [-0.3, +0.4]

  PA-PFA refitted, α = 1        0.011    0.0114 (6 df)  gate auth - roots     −0.0003 [−0.0020, +0.0011]  -3%       -0.0 [-0.2, +0.1]

  PA-PFA refitted, α = 1        0.011    0.0114 (6 df)  gate auth - dp        +0.0050 [+0.0022, +0.0080]  +44%      +0.4 [+0.1, +0.8]

  PA-PFA refitted, α = 1        0.011    0.0114 (6 df)  gate auth - random    −0.2596 [−0.2692, −0.2497]  -2272%    -22.7 [-35.0, -10.8]

  PA-PFA refitted, α = 6        0.037    0.0149 (6 df)  input auth - empty    +0.7842 [+0.7553, +0.8134]  +2145%    +52.7 [+24.1, +81.9]

  PA-PFA refitted, α = 6        0.037    0.0149 (6 df)  input auth - rewired  +0.4876 [+0.4493, +0.5233]  +1333%    +32.8 [+15.3, +50.9]

  PA-PFA refitted, α = 6        0.037    0.0149 (6 df)  gate auth - none      −0.0061 [−0.0118, −0.0010]  -17%      -0.4 [-0.9, -0.1]

  PA-PFA refitted, α = 6        0.037    0.0149 (6 df)  gate auth - roots     +0.0028 [+0.0005, +0.0055]  +8%       +0.2 [+0.0, +0.4]

  PA-PFA refitted, α = 6        0.037    0.0149 (6 df)  gate auth - dp        +0.0066 [+0.0031, +0.0104]  +18%      +0.4 [+0.1, +0.8]

  PA-PFA refitted, α = 6        0.037    0.0149 (6 df)  gate auth - random    −0.5020 [−0.5189, −0.4850]  -1373%    -33.7 [-52.0, -16.1]

  Neural, ∅                     0.154    0.0113 (6 df)  input auth - empty    −0.0191 [−0.0377, +0.0002]  -12%      -1.7 [-3.9, +0.0]

  Neural, ∅                     0.154    0.0113 (6 df)  input auth - rewired  −0.0227 [−0.0425, −0.0038]  -15%      -2.0 [-4.1, -0.3]

  Neural, ∅                     0.154    0.0113 (6 df)  gate auth - none      +0.0035 [+0.0010, +0.0059]  +2%       +0.3 [+0.1, +0.6]

  Neural, ∅                     0.154    0.0113 (6 df)  gate auth - roots     −0.0010 [−0.0026, +0.0006]  -1%       -0.1 [-0.3, +0.1]

  Neural, ∅                     0.154    0.0113 (6 df)  gate auth - dp        +0.0023 [+0.0002, +0.0047]  +2%       +0.2 [+0.0, +0.5]

  Neural, ∅                     0.154    0.0113 (6 df)  gate auth - random    −0.0079 [−0.0155, −0.0005]  -5%       -0.7 [-1.5, -0.0]

  Neural, authored graph        0.097    0.0103 (6 df)  input auth - empty    −0.0194 [−0.0353, −0.0005]  -20%      -1.9 [-4.1, -0.0]

  Neural, authored graph        0.097    0.0103 (6 df)  input auth - rewired  −0.0251 [−0.0426, −0.0063]  -26%      -2.4 [-5.0, -0.5]

  Neural, authored graph        0.097    0.0103 (6 df)  gate auth - none      +0.0001 [−0.0024, +0.0024]  +0%       +0.0 [-0.3, +0.2]

  Neural, authored graph        0.097    0.0103 (6 df)  gate auth - roots     −0.0002 [−0.0015, +0.0011]  -0%       -0.0 [-0.2, +0.1]

  Neural, authored graph        0.097    0.0103 (6 df)  gate auth - dp        +0.0012 [−0.0006, +0.0032]  +1%       +0.1 [-0.1, +0.4]

  Neural, authored graph        0.097    0.0103 (6 df)  gate auth - random    −0.0428 [−0.0488, −0.0368]  -44%      -4.2 [-6.6, -1.9]

  Neural, rewired graph         0.043    0.0067 (6 df)  input auth - empty    +0.1220 [+0.1075, +0.1380]  +286%     +18.1 [+8.2, +28.2]

  Neural, rewired graph         0.043    0.0067 (6 df)  input auth - rewired  −0.0019 [−0.0149, +0.0122]  -5%       -0.3 [-2.2, +1.7]

  Neural, rewired graph         0.043    0.0067 (6 df)  gate auth - none      +0.0009 [−0.0010, +0.0028]  +2%       +0.1 [-0.1, +0.5]

  Neural, rewired graph         0.043    0.0067 (6 df)  gate auth - roots     +0.0006 [−0.0003, +0.0017]  +1%       +0.1 [-0.0, +0.3]

  Neural, rewired graph         0.043    0.0067 (6 df)  gate auth - dp        +0.0004 [−0.0013, +0.0020]  +1%       +0.1 [-0.2, +0.3]

  Neural, rewired graph         0.043    0.0067 (6 df)  gate auth - random    −0.1425 [−0.1517, −0.1333]  -334%     -21.2 [-32.8, -10.1]

  Neural, undirected relations  0.088    0.0092 (6 df)  input auth - empty    +0.0290 [+0.0130, +0.0436]  +33%      +3.2 [+1.0, +5.9]

  Neural, undirected relations  0.088    0.0092 (6 df)  input auth - rewired  +0.0173 [−0.0004, +0.0330]  +20%      +1.9 [-0.0, +4.3]

  Neural, undirected relations  0.088    0.0092 (6 df)  gate auth - none      +0.0005 [−0.0019, +0.0026]  +1%       +0.0 [-0.2, +0.3]

  Neural, undirected relations  0.088    0.0092 (6 df)  gate auth - roots     −0.0008 [−0.0019, +0.0001]  -1%       -0.1 [-0.2, +0.0]

  Neural, undirected relations  0.088    0.0092 (6 df)  gate auth - dp        +0.0010 [−0.0004, +0.0027]  +1%       +0.1 [-0.0, +0.3]

  Neural, undirected relations  0.088    0.0092 (6 df)  gate auth - random    −0.0538 [−0.0588, −0.0488]  -61%      -5.9 [-9.1, -2.8]
  --------------------------------------------------------------------------------------------------------------------------------------

**Table S33.2d-target-anchors** DBE-KT22, subsample 1, target rule: mean loss of the anchors

  ----------------------------------------------------------------------------
  Judge                         random  kc_rate_rule  largest_gamma  reference
  ----------------------------  ------  ------------  -------------  ---------
  PA-PFA, α = 0                 0.171   0.110         0.282          0.038

  PA-PFA, α = 1                 0.172   0.110         0.282          0.037

  PA-PFA, α = 6                 0.174   0.111         0.278          0.045

  PA-PFA refitted, α = 0        0.167   0.104         0.282          0.046

  PA-PFA refitted, α = 1        0.168   0.104         0.281          0.045

  PA-PFA refitted, α = 6        0.170   0.105         0.277          0.053

  Neural, ∅                     0.150   0.118         0.221          0.108

  Neural, authored graph        0.150   0.149         0.216          0.123

  Neural, rewired graph         0.143   0.140         0.260          0.122

  Neural, undirected relations  0.152   0.184         0.161          0.109
  ----------------------------------------------------------------------------

**Table S33.2d-target-probe** DBE-KT22, subsample 1, target rule, probe

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.126    0.0112 (6 df)  input auth - empty    +0.0045 [−0.0134, +0.0236]  +4%       +0.4 [-1.3, +2.3]

  PA-PFA, α = 0                 0.126    0.0112 (6 df)  input auth - rewired  −0.0002 [−0.0121, +0.0124]  -0%       -0.0 [-1.2, +1.1]

  PA-PFA, α = 0                 0.126    0.0112 (6 df)  gate auth - none      +0.0147 [−0.0030, +0.0324]  +12%      +1.3 [-0.3, +3.2]

  PA-PFA, α = 0                 0.126    0.0112 (6 df)  gate auth - roots     +0.0015 [−0.0130, +0.0150]  +1%       +0.1 [-1.1, +1.4]

  PA-PFA, α = 0                 0.126    0.0112 (6 df)  gate auth - dp        −0.0014 [−0.0216, +0.0167]  -1%       -0.1 [-2.1, +1.6]

  PA-PFA, α = 0                 0.126    0.0112 (6 df)  gate auth - random    +0.0122 [−0.0004, +0.0241]  +10%      +1.1 [-0.0, +2.5]

  PA-PFA, α = 1                 0.126    0.0109 (6 df)  input auth - empty    +0.0045 [−0.0130, +0.0231]  +4%       +0.4 [-1.3, +2.3]

  PA-PFA, α = 1                 0.126    0.0109 (6 df)  input auth - rewired  −0.0004 [−0.0120, +0.0118]  -0%       -0.0 [-1.2, +1.1]

  PA-PFA, α = 1                 0.126    0.0109 (6 df)  gate auth - none      +0.0155 [−0.0018, +0.0329]  +12%      +1.4 [-0.2, +3.4]

  PA-PFA, α = 1                 0.126    0.0109 (6 df)  gate auth - roots     +0.0018 [−0.0124, +0.0151]  +1%       +0.2 [-1.1, +1.5]

  PA-PFA, α = 1                 0.126    0.0109 (6 df)  gate auth - dp        −0.0011 [−0.0212, +0.0170]  -1%       -0.1 [-2.1, +1.6]

  PA-PFA, α = 1                 0.126    0.0109 (6 df)  gate auth - random    +0.0128 [+0.0006, +0.0244]  +10%      +1.2 [+0.1, +2.6]

  PA-PFA, α = 6                 0.127    0.0117 (6 df)  input auth - empty    +0.0049 [−0.0138, +0.0244]  +4%       +0.4 [-1.3, +2.2]

  PA-PFA, α = 6                 0.127    0.0117 (6 df)  input auth - rewired  −0.0004 [−0.0123, +0.0120]  -0%       -0.0 [-1.1, +1.1]

  PA-PFA, α = 6                 0.127    0.0117 (6 df)  gate auth - none      +0.0171 [−0.0016, +0.0358]  +14%      +1.5 [-0.1, +3.4]

  PA-PFA, α = 6                 0.127    0.0117 (6 df)  gate auth - roots     +0.0052 [−0.0092, +0.0188]  +4%       +0.4 [-0.8, +1.8]

  PA-PFA, α = 6                 0.127    0.0117 (6 df)  gate auth - dp        +0.0017 [−0.0185, +0.0203]  +1%       +0.1 [-1.7, +1.8]

  PA-PFA, α = 6                 0.127    0.0117 (6 df)  gate auth - random    +0.0139 [+0.0013, +0.0260]  +11%      +1.2 [+0.1, +2.6]

  PA-PFA refitted, α = 0        0.123    0.0113 (6 df)  input auth - empty    +0.0052 [−0.0126, +0.0244]  +4%       +0.5 [-1.2, +2.3]

  PA-PFA refitted, α = 0        0.123    0.0113 (6 df)  input auth - rewired  −0.0000 [−0.0124, +0.0118]  -0%       -0.0 [-1.2, +1.1]

  PA-PFA refitted, α = 0        0.123    0.0113 (6 df)  gate auth - none      +0.0168 [−0.0014, +0.0345]  +14%      +1.5 [-0.1, +3.4]

  PA-PFA refitted, α = 0        0.123    0.0113 (6 df)  gate auth - roots     +0.0016 [−0.0128, +0.0150]  +1%       +0.1 [-1.1, +1.4]

  PA-PFA refitted, α = 0        0.123    0.0113 (6 df)  gate auth - dp        +0.0009 [−0.0188, +0.0188]  +1%       +0.1 [-1.8, +1.8]

  PA-PFA refitted, α = 0        0.123    0.0113 (6 df)  gate auth - random    +0.0135 [+0.0010, +0.0250]  +11%      +1.2 [+0.1, +2.6]

  PA-PFA refitted, α = 1        0.122    0.0110 (6 df)  input auth - empty    +0.0054 [−0.0117, +0.0238]  +4%       +0.5 [-1.2, +2.3]

  PA-PFA refitted, α = 1        0.122    0.0110 (6 df)  input auth - rewired  −0.0002 [−0.0125, +0.0112]  -0%       -0.0 [-1.2, +1.1]

  PA-PFA refitted, α = 1        0.122    0.0110 (6 df)  gate auth - none      +0.0175 [−0.0003, +0.0349]  +14%      +1.6 [-0.0, +3.5]

  PA-PFA refitted, α = 1        0.122    0.0110 (6 df)  gate auth - roots     +0.0017 [−0.0122, +0.0148]  +1%       +0.2 [-1.1, +1.5]

  PA-PFA refitted, α = 1        0.122    0.0110 (6 df)  gate auth - dp        +0.0010 [−0.0187, +0.0187]  +1%       +0.1 [-1.8, +1.8]

  PA-PFA refitted, α = 1        0.122    0.0110 (6 df)  gate auth - random    +0.0139 [+0.0020, +0.0252]  +11%      +1.3 [+0.1, +2.7]

  PA-PFA refitted, α = 6        0.123    0.0118 (6 df)  input auth - empty    +0.0058 [−0.0129, +0.0250]  +5%       +0.5 [-1.2, +2.3]

  PA-PFA refitted, α = 6        0.123    0.0118 (6 df)  input auth - rewired  −0.0002 [−0.0129, +0.0118]  -0%       -0.0 [-1.1, +1.0]

  PA-PFA refitted, α = 6        0.123    0.0118 (6 df)  gate auth - none      +0.0189 [+0.0001, +0.0375]  +15%      +1.6 [+0.0, +3.6]

  PA-PFA refitted, α = 6        0.123    0.0118 (6 df)  gate auth - roots     +0.0048 [−0.0095, +0.0183]  +4%       +0.4 [-0.8, +1.7]

  PA-PFA refitted, α = 6        0.123    0.0118 (6 df)  gate auth - dp        +0.0036 [−0.0162, +0.0216]  +3%       +0.3 [-1.4, +2.0]

  PA-PFA refitted, α = 6        0.123    0.0118 (6 df)  gate auth - random    +0.0148 [+0.0026, +0.0265]  +12%      +1.3 [+0.2, +2.7]

  Neural, ∅                     0.097    0.0141 (6 df)  input auth - empty    +0.0089 [−0.0103, +0.0303]  +9%       +0.6 [-0.8, +2.4]

  Neural, ∅                     0.097    0.0141 (6 df)  input auth - rewired  +0.0083 [−0.0062, +0.0247]  +9%       +0.6 [-0.4, +2.0]

  Neural, ∅                     0.097    0.0141 (6 df)  gate auth - none      +0.0064 [−0.0220, +0.0323]  +7%       +0.5 [-1.6, +2.5]

  Neural, ∅                     0.097    0.0141 (6 df)  gate auth - roots     +0.0001 [−0.0296, +0.0301]  +0%       +0.0 [-2.3, +2.3]

  Neural, ∅                     0.097    0.0141 (6 df)  gate auth - dp        +0.0075 [−0.0216, +0.0365]  +8%       +0.5 [-1.6, +2.8]

  Neural, ∅                     0.097    0.0141 (6 df)  gate auth - random    +0.0022 [−0.0241, +0.0285]  +2%       +0.2 [-1.8, +2.2]

  Neural, authored graph        0.119    0.0142 (6 df)  input auth - empty    −0.0099 [−0.0318, +0.0132]  -8%       -0.7 [-2.7, +0.9]

  Neural, authored graph        0.119    0.0142 (6 df)  input auth - rewired  +0.0039 [−0.0153, +0.0214]  +3%       +0.3 [-1.1, +1.7]

  Neural, authored graph        0.119    0.0142 (6 df)  gate auth - none      −0.0042 [−0.0202, +0.0123]  -4%       -0.3 [-1.5, +0.9]

  Neural, authored graph        0.119    0.0142 (6 df)  gate auth - roots     +0.0006 [−0.0108, +0.0123]  +1%       +0.0 [-0.8, +0.9]

  Neural, authored graph        0.119    0.0142 (6 df)  gate auth - dp        −0.0000 [−0.0177, +0.0199]  -0%       -0.0 [-1.3, +1.4]

  Neural, authored graph        0.119    0.0142 (6 df)  gate auth - random    −0.0025 [−0.0136, +0.0082]  -2%       -0.2 [-1.0, +0.6]

  Neural, rewired graph         0.118    0.0165 (6 df)  input auth - empty    −0.0083 [−0.0293, +0.0143]  -7%       -0.5 [-2.0, +0.8]

  Neural, rewired graph         0.118    0.0165 (6 df)  input auth - rewired  +0.0154 [−0.0051, +0.0381]  +13%      +0.9 [-0.3, +2.7]

  Neural, rewired graph         0.118    0.0165 (6 df)  gate auth - none      +0.0008 [−0.0255, +0.0247]  +1%       +0.0 [-1.7, +1.6]

  Neural, rewired graph         0.118    0.0165 (6 df)  gate auth - roots     +0.0009 [−0.0255, +0.0282]  +1%       +0.1 [-1.7, +1.8]

  Neural, rewired graph         0.118    0.0165 (6 df)  gate auth - dp        −0.0009 [−0.0249, +0.0211]  -1%       -0.1 [-1.6, +1.4]

  Neural, rewired graph         0.118    0.0165 (6 df)  gate auth - random    +0.0033 [−0.0182, +0.0225]  +3%       +0.2 [-1.1, +1.4]

  Neural, undirected relations  0.101    0.0077 (6 df)  input auth - empty    +0.0155 [+0.0026, +0.0290]  +15%      +2.0 [+0.3, +4.3]

  Neural, undirected relations  0.101    0.0077 (6 df)  input auth - rewired  +0.0024 [−0.0078, +0.0117]  +2%       +0.3 [-1.1, +1.7]

  Neural, undirected relations  0.101    0.0077 (6 df)  gate auth - none      −0.0069 [−0.0178, +0.0044]  -7%       -0.9 [-2.6, +0.5]

  Neural, undirected relations  0.101    0.0077 (6 df)  gate auth - roots     +0.0005 [−0.0072, +0.0086]  +1%       +0.1 [-0.9, +1.1]

  Neural, undirected relations  0.101    0.0077 (6 df)  gate auth - dp        +0.0034 [−0.0073, +0.0162]  +3%       +0.4 [-1.0, +2.3]

  Neural, undirected relations  0.101    0.0077 (6 df)  gate auth - random    −0.0149 [−0.0218, −0.0067]  -15%      -1.9 [-3.5, -0.6]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2d-target-sym** DBE-KT22, subsample 1, target rule, sym

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.126    0.0100 (6 df)  input auth - empty    −0.0023 [−0.0172, +0.0141]  -2%       -0.2 [-1.9, +1.4]

  PA-PFA, α = 0                 0.126    0.0100 (6 df)  input auth - rewired  −0.0127 [−0.0231, −0.0033]  -10%      -1.3 [-2.7, -0.3]

  PA-PFA, α = 0                 0.126    0.0100 (6 df)  gate auth - none      +0.0147 [−0.0030, +0.0324]  +12%      +1.5 [-0.3, +3.6]

  PA-PFA, α = 0                 0.126    0.0100 (6 df)  gate auth - roots     +0.0015 [−0.0130, +0.0150]  +1%       +0.2 [-1.3, +1.6]

  PA-PFA, α = 0                 0.126    0.0100 (6 df)  gate auth - dp        −0.0014 [−0.0216, +0.0167]  -1%       -0.1 [-2.3, +1.8]

  PA-PFA, α = 0                 0.126    0.0100 (6 df)  gate auth - random    +0.0122 [−0.0004, +0.0241]  +10%      +1.2 [-0.0, +2.8]

  PA-PFA, α = 1                 0.126    0.0097 (6 df)  input auth - empty    −0.0018 [−0.0166, +0.0141]  -1%       -0.2 [-1.9, +1.5]

  PA-PFA, α = 1                 0.126    0.0097 (6 df)  input auth - rewired  −0.0123 [−0.0226, −0.0031]  -10%      -1.3 [-2.7, -0.3]

  PA-PFA, α = 1                 0.126    0.0097 (6 df)  gate auth - none      +0.0155 [−0.0018, +0.0329]  +12%      +1.6 [-0.2, +3.8]

  PA-PFA, α = 1                 0.126    0.0097 (6 df)  gate auth - roots     +0.0018 [−0.0124, +0.0151]  +1%       +0.2 [-1.2, +1.7]

  PA-PFA, α = 1                 0.126    0.0097 (6 df)  gate auth - dp        −0.0011 [−0.0212, +0.0170]  -1%       -0.1 [-2.3, +1.8]

  PA-PFA, α = 1                 0.126    0.0097 (6 df)  gate auth - random    +0.0128 [+0.0006, +0.0244]  +10%      +1.3 [+0.1, +2.9]

  PA-PFA, α = 6                 0.127    0.0105 (6 df)  input auth - empty    −0.0017 [−0.0177, +0.0148]  -1%       -0.2 [-1.9, +1.4]

  PA-PFA, α = 6                 0.127    0.0105 (6 df)  input auth - rewired  −0.0126 [−0.0231, −0.0036]  -10%      -1.2 [-2.5, -0.3]

  PA-PFA, α = 6                 0.127    0.0105 (6 df)  gate auth - none      +0.0171 [−0.0016, +0.0358]  +14%      +1.6 [-0.2, +3.8]

  PA-PFA, α = 6                 0.127    0.0105 (6 df)  gate auth - roots     +0.0052 [−0.0092, +0.0188]  +4%       +0.5 [-0.8, +2.0]

  PA-PFA, α = 6                 0.127    0.0105 (6 df)  gate auth - dp        +0.0017 [−0.0185, +0.0203]  +1%       +0.2 [-1.9, +2.0]

  PA-PFA, α = 6                 0.127    0.0105 (6 df)  gate auth - random    +0.0139 [+0.0013, +0.0260]  +11%      +1.3 [+0.1, +2.9]

  PA-PFA refitted, α = 0        0.123    0.0105 (6 df)  input auth - empty    +0.0000 [−0.0152, +0.0161]  +0%       +0.0 [-1.6, +1.6]

  PA-PFA refitted, α = 0        0.123    0.0105 (6 df)  input auth - rewired  −0.0127 [−0.0243, −0.0024]  -10%      -1.2 [-2.7, -0.2]

  PA-PFA refitted, α = 0        0.123    0.0105 (6 df)  gate auth - none      +0.0168 [−0.0014, +0.0345]  +14%      +1.6 [-0.1, +3.7]

  PA-PFA refitted, α = 0        0.123    0.0105 (6 df)  gate auth - roots     +0.0016 [−0.0128, +0.0150]  +1%       +0.2 [-1.2, +1.6]

  PA-PFA refitted, α = 0        0.123    0.0105 (6 df)  gate auth - dp        +0.0009 [−0.0188, +0.0188]  +1%       +0.1 [-1.9, +1.9]

  PA-PFA refitted, α = 0        0.123    0.0105 (6 df)  gate auth - random    +0.0135 [+0.0010, +0.0250]  +11%      +1.3 [+0.1, +2.8]

  PA-PFA refitted, α = 1        0.122    0.0102 (6 df)  input auth - empty    +0.0005 [−0.0145, +0.0161]  +0%       +0.0 [-1.5, +1.6]

  PA-PFA refitted, α = 1        0.122    0.0102 (6 df)  input auth - rewired  −0.0124 [−0.0235, −0.0025]  -10%      -1.2 [-2.6, -0.2]

  PA-PFA refitted, α = 1        0.122    0.0102 (6 df)  gate auth - none      +0.0175 [−0.0003, +0.0349]  +14%      +1.7 [-0.0, +3.8]

  PA-PFA refitted, α = 1        0.122    0.0102 (6 df)  gate auth - roots     +0.0017 [−0.0122, +0.0148]  +1%       +0.2 [-1.2, +1.6]

  PA-PFA refitted, α = 1        0.122    0.0102 (6 df)  gate auth - dp        +0.0010 [−0.0187, +0.0187]  +1%       +0.1 [-1.9, +2.0]

  PA-PFA refitted, α = 1        0.122    0.0102 (6 df)  gate auth - random    +0.0139 [+0.0020, +0.0252]  +11%      +1.4 [+0.2, +2.9]

  PA-PFA refitted, α = 6        0.123    0.0108 (6 df)  input auth - empty    +0.0007 [−0.0155, +0.0167]  +1%       +0.1 [-1.6, +1.7]

  PA-PFA refitted, α = 6        0.123    0.0108 (6 df)  input auth - rewired  −0.0125 [−0.0235, −0.0027]  -10%      -1.2 [-2.5, -0.2]

  PA-PFA refitted, α = 6        0.123    0.0108 (6 df)  gate auth - none      +0.0189 [+0.0001, +0.0375]  +15%      +1.7 [+0.0, +3.9]

  PA-PFA refitted, α = 6        0.123    0.0108 (6 df)  gate auth - roots     +0.0048 [−0.0095, +0.0183]  +4%       +0.4 [-0.8, +1.9]

  PA-PFA refitted, α = 6        0.123    0.0108 (6 df)  gate auth - dp        +0.0036 [−0.0162, +0.0216]  +3%       +0.3 [-1.5, +2.2]

  PA-PFA refitted, α = 6        0.123    0.0108 (6 df)  gate auth - random    +0.0148 [+0.0026, +0.0265]  +12%      +1.4 [+0.2, +2.9]

  Neural, ∅                     0.097    0.0123 (6 df)  input auth - empty    +0.0091 [−0.0079, +0.0284]  +9%       +0.7 [-0.6, +2.5]

  Neural, ∅                     0.097    0.0123 (6 df)  input auth - rewired  −0.0015 [−0.0123, +0.0102]  -2%       -0.1 [-1.0, +0.9]

  Neural, ∅                     0.097    0.0123 (6 df)  gate auth - none      +0.0064 [−0.0220, +0.0323]  +7%       +0.5 [-1.9, +2.9]

  Neural, ∅                     0.097    0.0123 (6 df)  gate auth - roots     +0.0001 [−0.0296, +0.0301]  +0%       +0.0 [-2.6, +2.6]

  Neural, ∅                     0.097    0.0123 (6 df)  gate auth - dp        +0.0075 [−0.0216, +0.0365]  +8%       +0.6 [-1.9, +3.2]

  Neural, ∅                     0.097    0.0123 (6 df)  gate auth - random    +0.0022 [−0.0241, +0.0285]  +2%       +0.2 [-2.1, +2.5]

  Neural, authored graph        0.119    0.0138 (6 df)  input auth - empty    −0.0152 [−0.0339, +0.0038]  -13%      -1.1 [-2.9, +0.2]

  Neural, authored graph        0.119    0.0138 (6 df)  input auth - rewired  −0.0213 [−0.0406, −0.0043]  -18%      -1.5 [-3.3, -0.3]

  Neural, authored graph        0.119    0.0138 (6 df)  gate auth - none      −0.0042 [−0.0202, +0.0123]  -4%       -0.3 [-1.6, +0.9]

  Neural, authored graph        0.119    0.0138 (6 df)  gate auth - roots     +0.0006 [−0.0108, +0.0123]  +1%       +0.0 [-0.8, +0.9]

  Neural, authored graph        0.119    0.0138 (6 df)  gate auth - dp        −0.0000 [−0.0177, +0.0199]  -0%       -0.0 [-1.4, +1.5]

  Neural, authored graph        0.119    0.0138 (6 df)  gate auth - random    −0.0025 [−0.0136, +0.0082]  -2%       -0.2 [-1.1, +0.6]

  Neural, rewired graph         0.118    0.0157 (6 df)  input auth - empty    −0.0127 [−0.0293, +0.0055]  -11%      -0.8 [-2.3, +0.3]

  Neural, rewired graph         0.118    0.0157 (6 df)  input auth - rewired  −0.0044 [−0.0237, +0.0154]  -4%       -0.3 [-1.6, +1.1]

  Neural, rewired graph         0.118    0.0157 (6 df)  gate auth - none      +0.0008 [−0.0255, +0.0247]  +1%       +0.0 [-1.8, +1.7]

  Neural, rewired graph         0.118    0.0157 (6 df)  gate auth - roots     +0.0009 [−0.0255, +0.0282]  +1%       +0.1 [-1.8, +1.9]

  Neural, rewired graph         0.118    0.0157 (6 df)  gate auth - dp        −0.0009 [−0.0249, +0.0211]  -1%       -0.1 [-1.7, +1.4]

  Neural, rewired graph         0.118    0.0157 (6 df)  gate auth - random    +0.0033 [−0.0182, +0.0225]  +3%       +0.2 [-1.2, +1.5]

  Neural, undirected relations  0.101    0.0158 (6 df)  input auth - empty    +0.0053 [−0.0189, +0.0279]  +5%       +0.3 [-1.4, +1.9]

  Neural, undirected relations  0.101    0.0158 (6 df)  input auth - rewired  −0.0211 [−0.0464, −0.0011]  -21%      -1.3 [-3.2, -0.1]

  Neural, undirected relations  0.101    0.0158 (6 df)  gate auth - none      −0.0069 [−0.0178, +0.0044]  -7%       -0.4 [-1.3, +0.3]

  Neural, undirected relations  0.101    0.0158 (6 df)  gate auth - roots     +0.0005 [−0.0072, +0.0086]  +1%       +0.0 [-0.5, +0.5]

  Neural, undirected relations  0.101    0.0158 (6 df)  gate auth - dp        +0.0034 [−0.0073, +0.0162]  +3%       +0.2 [-0.5, +1.1]

  Neural, undirected relations  0.101    0.0158 (6 df)  gate auth - random    −0.0149 [−0.0218, −0.0067]  -15%      -0.9 [-1.7, -0.3]
  -----------------------------------------------------------------------------------------------------------------------------------

**Table S33.2d-target-gkt** DBE-KT22, subsample 1, target rule, gkt

  -----------------------------------------------------------------------------------------------------------------------------------
  Judge                         Control  Seed SD        Comparison            Effect                      Relative  Seed SDs         
  ----------------------------  -------  -------------  --------------------  --------------------------  --------  -----------------
  PA-PFA, α = 0                 0.087    0.0199 (6 df)  input auth - empty    +0.0168 [−0.0056, +0.0498]  +19%      +0.8 [-0.3, +2.6]

  PA-PFA, α = 0                 0.087    0.0199 (6 df)  input auth - rewired  +0.0000 [−0.0285, +0.0342]  +0%       +0.0 [-1.5, +1.7]

  PA-PFA, α = 0                 0.087    0.0199 (6 df)  gate auth - none      −0.0002 [−0.0079, +0.0054]  -0%       -0.0 [-0.4, +0.3]

  PA-PFA, α = 0                 0.087    0.0199 (6 df)  gate auth - roots     −0.0003 [−0.0022, +0.0013]  -0%       -0.0 [-0.1, +0.1]

  PA-PFA, α = 0                 0.087    0.0199 (6 df)  gate auth - dp        −0.0023 [−0.0049, +0.0003]  -3%       -0.1 [-0.3, +0.0]

  PA-PFA, α = 0                 0.087    0.0199 (6 df)  gate auth - random    −0.0105 [−0.0136, −0.0073]  -12%      -0.5 [-0.9, -0.2]

  PA-PFA, α = 1                 0.087    0.0198 (6 df)  input auth - empty    +0.0171 [−0.0048, +0.0506]  +20%      +0.9 [-0.2, +2.6]

  PA-PFA, α = 1                 0.087    0.0198 (6 df)  input auth - rewired  −0.0000 [−0.0284, +0.0339]  -0%       -0.0 [-1.5, +1.7]

  PA-PFA, α = 1                 0.087    0.0198 (6 df)  gate auth - none      −0.0000 [−0.0075, +0.0052]  -0%       -0.0 [-0.4, +0.3]

  PA-PFA, α = 1                 0.087    0.0198 (6 df)  gate auth - roots     −0.0008 [−0.0028, +0.0008]  -1%       -0.0 [-0.2, +0.0]

  PA-PFA, α = 1                 0.087    0.0198 (6 df)  gate auth - dp        −0.0028 [−0.0053, −0.0002]  -3%       -0.1 [-0.3, -0.0]

  PA-PFA, α = 1                 0.087    0.0198 (6 df)  gate auth - random    −0.0103 [−0.0135, −0.0070]  -12%      -0.5 [-0.9, -0.2]

  PA-PFA, α = 6                 0.088    0.0198 (6 df)  input auth - empty    +0.0158 [−0.0071, +0.0490]  +18%      +0.8 [-0.3, +2.6]

  PA-PFA, α = 6                 0.088    0.0198 (6 df)  input auth - rewired  −0.0003 [−0.0286, +0.0336]  -0%       -0.0 [-1.5, +1.6]

  PA-PFA, α = 6                 0.088    0.0198 (6 df)  gate auth - none      +0.0014 [−0.0069, +0.0077]  +2%       +0.1 [-0.3, +0.4]

  PA-PFA, α = 6                 0.088    0.0198 (6 df)  gate auth - roots     +0.0023 [+0.0001, +0.0047]  +3%       +0.1 [+0.0, +0.3]

  PA-PFA, α = 6                 0.088    0.0198 (6 df)  gate auth - dp        +0.0002 [−0.0026, +0.0033]  +0%       +0.0 [-0.1, +0.2]

  PA-PFA, α = 6                 0.088    0.0198 (6 df)  gate auth - random    −0.0084 [−0.0121, −0.0049]  -10%      -0.4 [-0.7, -0.2]

  PA-PFA refitted, α = 0        0.085    0.0175 (6 df)  input auth - empty    +0.0146 [−0.0049, +0.0426]  +17%      +0.8 [-0.3, +2.6]

  PA-PFA refitted, α = 0        0.085    0.0175 (6 df)  input auth - rewired  +0.0028 [−0.0225, +0.0323]  +3%       +0.2 [-1.3, +1.9]

  PA-PFA refitted, α = 0        0.085    0.0175 (6 df)  gate auth - none      −0.0014 [−0.0078, +0.0031]  -2%       -0.1 [-0.5, +0.2]

  PA-PFA refitted, α = 0        0.085    0.0175 (6 df)  gate auth - roots     +0.0003 [−0.0014, +0.0018]  +0%       +0.0 [-0.1, +0.1]

  PA-PFA refitted, α = 0        0.085    0.0175 (6 df)  gate auth - dp        −0.0030 [−0.0055, −0.0006]  -4%       -0.2 [-0.4, -0.0]

  PA-PFA refitted, α = 0        0.085    0.0175 (6 df)  gate auth - random    −0.0132 [−0.0168, −0.0097]  -15%      -0.8 [-1.2, -0.3]

  PA-PFA refitted, α = 1        0.084    0.0174 (6 df)  input auth - empty    +0.0151 [−0.0045, +0.0430]  +18%      +0.9 [-0.2, +2.6]

  PA-PFA refitted, α = 1        0.084    0.0174 (6 df)  input auth - rewired  +0.0027 [−0.0226, +0.0323]  +3%       +0.2 [-1.3, +1.9]

  PA-PFA refitted, α = 1        0.084    0.0174 (6 df)  gate auth - none      −0.0016 [−0.0076, +0.0026]  -2%       -0.1 [-0.4, +0.2]

  PA-PFA refitted, α = 1        0.084    0.0174 (6 df)  gate auth - roots     −0.0006 [−0.0023, +0.0008]  -1%       -0.0 [-0.1, +0.0]

  PA-PFA refitted, α = 1        0.084    0.0174 (6 df)  gate auth - dp        −0.0039 [−0.0063, −0.0015]  -5%       -0.2 [-0.4, -0.1]

  PA-PFA refitted, α = 1        0.084    0.0174 (6 df)  gate auth - random    −0.0133 [−0.0170, −0.0098]  -16%      -0.8 [-1.3, -0.4]

  PA-PFA refitted, α = 6        0.086    0.0173 (6 df)  input auth - empty    +0.0135 [−0.0067, +0.0412]  +16%      +0.8 [-0.4, +2.5]

  PA-PFA refitted, α = 6        0.086    0.0173 (6 df)  input auth - rewired  +0.0020 [−0.0232, +0.0313]  +2%       +0.1 [-1.4, +1.8]

  PA-PFA refitted, α = 6        0.086    0.0173 (6 df)  gate auth - none      −0.0007 [−0.0079, +0.0044]  -1%       -0.0 [-0.5, +0.3]

  PA-PFA refitted, α = 6        0.086    0.0173 (6 df)  gate auth - roots     +0.0018 [−0.0001, +0.0039]  +2%       +0.1 [-0.0, +0.2]

  PA-PFA refitted, α = 6        0.086    0.0173 (6 df)  gate auth - dp        −0.0015 [−0.0040, +0.0012]  -2%       -0.1 [-0.3, +0.1]

  PA-PFA refitted, α = 6        0.086    0.0173 (6 df)  gate auth - random    −0.0116 [−0.0157, −0.0078]  -14%      -0.7 [-1.1, -0.3]

  Neural, ∅                     0.110    0.0174 (6 df)  input auth - empty    +0.0212 [−0.0033, +0.0428]  +19%      +1.2 [-0.2, +3.0]

  Neural, ∅                     0.110    0.0174 (6 df)  input auth - rewired  +0.0063 [−0.0209, +0.0334]  +6%       +0.4 [-1.3, +2.0]

  Neural, ∅                     0.110    0.0174 (6 df)  gate auth - none      −0.0060 [−0.0127, −0.0003]  -5%       -0.3 [-0.8, -0.0]

  Neural, ∅                     0.110    0.0174 (6 df)  gate auth - roots     −0.0007 [−0.0020, +0.0005]  -1%       -0.0 [-0.1, +0.0]

  Neural, ∅                     0.110    0.0174 (6 df)  gate auth - dp        −0.0016 [−0.0044, +0.0011]  -1%       -0.1 [-0.3, +0.1]

  Neural, ∅                     0.110    0.0174 (6 df)  gate auth - random    −0.0029 [−0.0075, +0.0018]  -3%       -0.2 [-0.5, +0.1]

  Neural, authored graph        0.133    0.0184 (6 df)  input auth - empty    +0.0022 [−0.0224, +0.0277]  +2%       +0.1 [-1.3, +1.7]

  Neural, authored graph        0.133    0.0184 (6 df)  input auth - rewired  −0.0033 [−0.0248, +0.0168]  -3%       -0.2 [-1.4, +1.0]

  Neural, authored graph        0.133    0.0184 (6 df)  gate auth - none      +0.0029 [−0.0127, +0.0272]  +2%       +0.2 [-0.8, +1.4]

  Neural, authored graph        0.133    0.0184 (6 df)  gate auth - roots     −0.0006 [−0.0030, +0.0019]  -0%       -0.0 [-0.2, +0.1]

  Neural, authored graph        0.133    0.0184 (6 df)  gate auth - dp        −0.0043 [−0.0080, −0.0007]  -3%       -0.2 [-0.5, -0.0]

  Neural, authored graph        0.133    0.0184 (6 df)  gate auth - random    +0.0051 [−0.0009, +0.0113]  +4%       +0.3 [-0.0, +0.7]

  Neural, rewired graph         0.125    0.0248 (6 df)  input auth - empty    +0.0070 [−0.0296, +0.0455]  +6%       +0.3 [-1.2, +2.0]

  Neural, rewired graph         0.125    0.0248 (6 df)  input auth - rewired  +0.0034 [−0.0257, +0.0309]  +3%       +0.1 [-1.1, +1.4]

  Neural, rewired graph         0.125    0.0248 (6 df)  gate auth - none      +0.0019 [−0.0190, +0.0334]  +2%       +0.1 [-0.9, +1.2]

  Neural, rewired graph         0.125    0.0248 (6 df)  gate auth - roots     −0.0001 [−0.0030, +0.0030]  -0%       -0.0 [-0.1, +0.1]

  Neural, rewired graph         0.125    0.0248 (6 df)  gate auth - dp        −0.0105 [−0.0146, −0.0066]  -8%       -0.4 [-0.7, -0.2]

  Neural, rewired graph         0.125    0.0248 (6 df)  gate auth - random    +0.0020 [−0.0036, +0.0078]  +2%       +0.1 [-0.1, +0.3]

  Neural, undirected relations  0.152    0.0343 (6 df)  input auth - empty    −0.0097 [−0.0569, +0.0474]  -6%       -0.3 [-1.8, +1.3]

  Neural, undirected relations  0.152    0.0343 (6 df)  input auth - rewired  −0.0122 [−0.0431, +0.0245]  -8%       -0.4 [-1.4, +0.7]

  Neural, undirected relations  0.152    0.0343 (6 df)  gate auth - none      +0.0173 [−0.0121, +0.0700]  +11%      +0.5 [-0.4, +2.0]

  Neural, undirected relations  0.152    0.0343 (6 df)  gate auth - roots     −0.0005 [−0.0041, +0.0030]  -0%       -0.0 [-0.1, +0.1]

  Neural, undirected relations  0.152    0.0343 (6 df)  gate auth - dp        −0.0073 [−0.0114, −0.0032]  -5%       -0.2 [-0.4, -0.1]

  Neural, undirected relations  0.152    0.0343 (6 df)  gate auth - random    +0.0367 [+0.0304, +0.0436]  +24%      +1.1 [+0.5, +1.7]
  -----------------------------------------------------------------------------------------------------------------------------------

# S33.3 A replay judge

`r33_replay.py`, `results_r33/replay_<corpus>.json`. A policy's choice is scored only where it equals the KC the learner practised next, with the observed first-attempt correctness (target rule) or the observed change at the next attempt on the same KC (gain rule). Seeds pooled; random choice: expected value with weights 1/|candidates|.

*dbe_kt22:* 942 decision points; the next KC was unattempted at 27.5% of them.

**Table S33.3-dbe_kt22** Replay matches and estimates

  ------------------------------------------------------------------------------------------
  Rule and policy            Matched decisions  Match rate  Replay estimate  95% interval   
  -------------------------  -----------------  ----------  ---------------  ---------------
  target|empty|none          3.3                0.35%       0.700            [0.333, 1.000]

  target|empty|auth          4.7                0.50%       0.714            [0.214, 1.000]

  target|expert_emb|none     5.3                0.57%       0.812            [0.583, 1.000]

  target|expert_emb|auth     5.3                0.57%       0.688            [0.200, 0.920]

  target|expert_dp_emb|none  4.3                0.46%       0.615            [0.214, 0.917]

  target|expert_dp_emb|auth  4.3                0.46%       0.846            [0.333, 1.000]

  target|sym_emb|none        3.3                0.35%       0.700            [0.357, 1.000]

  target|sym_emb|auth        4.7                0.50%       0.714            [0.143, 1.000]

  target|symrw_emb|none      3.3                0.35%       0.800            [0.429, 1.000]

  target|symrw_emb|auth      4.7                0.50%       0.643            [0.111, 0.929]

  target|gkt_empty|none      3.0                0.32%       1.000            [1.000, 1.000]

  target|gkt_empty|auth      4.0                0.42%       0.750            [0.000, 1.000]

  target|gkt_auth|none       0.3                0.04%       1.000            [1.000, 1.000]

  target|gkt_auth|auth       3.7                0.39%       0.727            [0.000, 1.000]

  target|gkt_authdp|none     1.0                0.11%       1.000            [1.000, 1.000]

  target|gkt_authdp|auth     2.3                0.25%       0.571            [0.000, 1.000]

  target|reference|none      10.0               1.06%       0.600            [0.250, 1.000]

  target|kc_rate             4.0                0.42%       0.250            [0.000, 1.000]

  target|easiest             7.0                0.74%       1.000            [1.000, 1.000]

  target|largest_gamma       6.0                0.64%       0.167            [0.000, 0.500]

  target|random              7.4                0.79%       0.719            [0.654, 0.785]

  gain|empty|none            9.0                0.96%       0.444            [0.056, 0.719]

  gain|empty|auth            6.3                0.67%       0.412            [-0.048, 0.818]

  gain|expert_emb|none       9.0                0.96%       0.480            [0.105, 0.750]

  gain|expert_emb|auth       6.7                0.71%       0.412            [0.000, 0.850]

  gain|expert_dp_emb|none    6.0                0.64%       0.611            [0.231, 0.895]

  gain|expert_dp_emb|auth    6.0                0.64%       0.533            [0.000, 0.937]

  gain|sym_emb|none          8.7                0.92%       0.565            [0.231, 0.857]

  gain|sym_emb|auth          7.0                0.74%       0.556            [0.091, 0.938]

  gain|symrw_emb|none        7.7                0.81%       0.591            [0.273, 0.857]

  gain|symrw_emb|auth        6.7                0.71%       0.529            [0.143, 0.938]

  gain|gkt_empty|none        5.7                0.60%       0.706            [0.250, 1.000]

  gain|gkt_empty|auth        5.0                0.53%       0.750            [0.000, 1.000]

  gain|gkt_auth|none         9.7                1.03%       0.571            [0.000, 0.875]

  gain|gkt_auth|auth         6.0                0.64%       0.636            [0.000, 1.000]

  gain|gkt_authdp|none       6.7                0.71%       0.647            [0.300, 0.933]

  gain|gkt_authdp|auth       8.3                0.88%       0.565            [0.214, 0.905]

  gain|reference|none        6.0                0.64%       0.667            [0.333, 1.000]

  gain|kc_rate               4.0                0.42%       0.500            [-1.000, 1.000]

  gain|easiest               7.0                0.74%       0.000            [0.000, 0.000]

  gain|largest_gamma         6.0                0.64%       0.667            [0.200, 1.000]

  gain|random                7.4                0.79%       -0.009           [-0.117, 0.104]
  ------------------------------------------------------------------------------------------

*junyi:* 1190 decision points; the next KC was unattempted at 8.6% of them.

**Table S33.3-junyi** Replay matches and estimates

  ------------------------------------------------------------------------------------------
  Rule and policy             Matched decisions  Match rate  Replay estimate  95% interval  
  --------------------------  -----------------  ----------  ---------------  --------------
  target|empty|none           0.0                0.00%       ---              ---

  target|empty|auth           0.3                0.03%       1.000            [1.000, 1.000]

  target|map_emb|none         0.0                0.00%       ---              ---

  target|map_emb|auth         0.3                0.03%       1.000            [1.000, 1.000]

  target|map_dp_emb|none      0.0                0.00%       ---              ---

  target|map_dp_emb|auth      0.0                0.00%       ---              ---

  target|anc_empty|none       0.0                0.00%       ---              ---

  target|anc_empty|auth       0.0                0.00%       ---              ---

  target|anc_map_emb|none     0.1                0.01%       0.000            [0.000, 0.000]

  target|anc_map_emb|auth     0.2                0.02%       1.000            [1.000, 1.000]

  target|anc_map_dp_emb|none  0.2                0.02%       1.000            [1.000, 1.000]

  target|anc_map_dp_emb|auth  0.2                0.02%       0.500            [0.000, 1.000]

  target|reference|none       0.0                0.00%       ---              ---

  target|kc_rate              0.0                0.00%       ---              ---

  target|easiest              0.0                0.00%       ---              ---

  target|largest_gamma        4.0                0.34%       0.000            [0.000, 0.000]

  target|random               0.1                0.01%       0.549            [0.452, 0.650]

  gain|empty|none             1.7                0.14%       1.000            [1.000, 1.000]

  gain|empty|auth             0.0                0.00%       ---              ---

  gain|map_emb|none           1.7                0.14%       1.000            [1.000, 1.000]

  gain|map_emb|auth           0.3                0.03%       0.000            [0.000, 0.000]

  gain|map_dp_emb|none        1.7                0.14%       1.000            [1.000, 1.000]

  gain|map_dp_emb|auth        0.3                0.03%       0.000            [0.000, 0.000]

  gain|anc_empty|none         0.1                0.01%       1.000            [1.000, 1.000]

  gain|anc_empty|auth         1.4                0.12%       0.000            [0.000, 0.000]

  gain|anc_map_emb|none       0.4                0.03%       1.000            [1.000, 1.000]

  gain|anc_map_emb|auth       1.1                0.09%       0.000            [0.000, 0.000]

  gain|anc_map_dp_emb|none    0.1                0.01%       1.000            [1.000, 1.000]

  gain|anc_map_dp_emb|auth    1.4                0.12%       0.000            [0.000, 0.000]

  gain|reference|none         0.0                0.00%       ---              ---

  gain|kc_rate                0.0                0.00%       ---              ---

  gain|easiest                0.0                0.00%       ---              ---

  gain|largest_gamma          4.0                0.34%       0.000            [0.000, 0.000]

  gain|random                 0.1                0.01%       0.152            [0.024, 0.287]
  ------------------------------------------------------------------------------------------

# S33.4 DBE-KT22 with the instructor relations undirected

DBE-KT22 lists 101 of 101 instructor relations in both directions; the published relation is undirected. `r33_controls.py` adds the relations as a symmetric adjacency (sym_emb) and its rewiring (symrw_emb: the first-encounter-oriented graph rewired with seed 1000 + sub and symmetrised).

**Table S33.4a** Calibrated free-form learning-level control (no prerequisite role): edge term of the true graph by orientation, 50%

  ------------------------------------------------------------------------------------------------------
  Edge term                           Pooled                      Within KC                   Subsamples
  ----------------------------------  --------------------------  --------------------------  ----------
  undirected                          +0.0010 [−0.0018, +0.0038]  +0.0008 [−0.0028, +0.0045]  5

  first_encounter                     +0.0021 [+0.0004, +0.0039]  +0.0028 [+0.0000, +0.0056]  5

  paired_undirected_minus_first       −0.0011 [−0.0037, +0.0015]  −0.0020 [−0.0058, +0.0018]  5

  edge_rev (release 16)               −0.0005 [−0.0030, +0.0020]  +0.0010 [−0.0028, +0.0048]  5

  edge_rnd (release 16)               −0.0012 [−0.0034, +0.0011]  −0.0006 [−0.0026, +0.0014]  5

  rev - first-encounter (release 16)  −0.0026 [−0.0062, +0.0010]  −0.0018 [−0.0065, +0.0028]  5

  rnd - first-encounter (release 16)  −0.0033 [−0.0064, −0.0002]  −0.0034 [−0.0075, +0.0007]  5
  ------------------------------------------------------------------------------------------------------

**Table S33.4b** Real DBE-KT22, 50%, subsample 0: first-attempt AUC of the decision models

  ------------------------------------------------
  Decision model  First-attempt AUC, seeds 0, 1, 2
  --------------  --------------------------------
  empty           0.8166, 0.8163, 0.8188

  expert_emb      0.8147, 0.8139, 0.8134

  expert_dp_emb   0.8170, 0.8166, 0.8136

  sym_emb         0.8173, 0.8164, 0.8127

  symrw_emb       0.8178, 0.8165, 0.8165

  gkt_empty       0.7940, 0.7966, 0.7932

  gkt_auth        0.7963, 0.7970, 0.7975

  gkt_authdp      0.7826, 0.7869, 0.7817
  ------------------------------------------------

Decision ladders with the undirected relations (family sym): Table S33.2c.

# S33.5 Corpus-matched controls: change against change, batches and detectable changes

*Change against change.* `r33_sim0.py` generates sim_pfa_mix0, sim-PFA-mix with RHO = 1: the learning increment no longer depends on the prerequisites' state; graph, KC parameters, graph-consistent initial mastery, curriculum walk and random streams unchanged. Probe at 10%, five subsamples (`runs_r33/sim0`), paired with the archived sim-PFA-mix runs (`runs_r25_sim`).

**Table S33.5a** Edge term and total gain of G* with (on) and without (off) the learning-level prerequisite effect

  ----------------------------------------------------------------------------------------
  Term                              Pooled                      Within KC                 
  --------------------------------  --------------------------  --------------------------
  edge_off                          +0.0074 [+0.0042, +0.0107]  +0.0070 [+0.0035, +0.0105]

  edge_on                           +0.0065 [+0.0042, +0.0088]  +0.0089 [+0.0051, +0.0127]

  total_off                         +0.0072 [+0.0040, +0.0105]  +0.0079 [+0.0023, +0.0135]

  total_on                          +0.0097 [+0.0060, +0.0134]  +0.0144 [+0.0117, +0.0171]

  change, effect on − off (paired)  −0.0009 [−0.0046, +0.0028]  +0.0019 [−0.0049, +0.0086]
  ----------------------------------------------------------------------------------------

*Batches of the Junyi answer-level control.* Subsamples 0 to 3 (release 13.0.0, `runs_r27/cmpc2`) and 4 to 9 (release 17.0.0, `runs_r31/cmpc`) were run with the same scripts and commands, the same generated corpora and the same seeding rule (seed = subsample); they differ only in the training learners drawn (generator seed 12345 + subsample). Rerunning one archived run of each batch with the current code reproduced it exactly (first-attempt AUC 0.729021, 0.717373).

**Table S33.5b** Junyi calibrated answer-level control by batch of subsamples

  -------------------------------------------------------------
  Batch        Edge term or change   Mean [95% t]              
  -----------  --------------------  --------------------------
  first (0-3)  junyi_c2t_a0          +0.0014 [−0.0070, +0.0098]

  first (0-3)  junyi_c2t_a0p64       −0.0005 [−0.0081, +0.0072]

  first (0-3)  junyi_c2t_a2p13       +0.0001 [−0.0036, +0.0038]

  first (0-3)  junyi_c2t_a0p64 - a0  −0.0019 [−0.0028, −0.0009]

  first (0-3)  junyi_c2t_a2p13 - a0  −0.0013 [−0.0091, +0.0065]

  later (4-9)  junyi_c2t_a0          +0.0042 [−0.0003, +0.0087]

  later (4-9)  junyi_c2t_a0p64       +0.0070 [+0.0043, +0.0098]

  later (4-9)  junyi_c2t_a2p13       +0.0073 [+0.0034, +0.0113]

  later (4-9)  junyi_c2t_a0p64 - a0  +0.0029 [−0.0026, +0.0083]

  later (4-9)  junyi_c2t_a2p13 - a0  +0.0031 [−0.0002, +0.0065]

  all (0-9)    junyi_c2t_a0          +0.0031 [−0.0003, +0.0064]

  all (0-9)    junyi_c2t_a0p64       +0.0040 [+0.0003, +0.0077]

  all (0-9)    junyi_c2t_a2p13       +0.0044 [+0.0010, +0.0079]

  all (0-9)    junyi_c2t_a0p64 - a0  +0.0010 [−0.0023, +0.0043]

  all (0-9)    junyi_c2t_a2p13 - a0  +0.0014 [−0.0017, +0.0045]
  -------------------------------------------------------------

**Table S33.5c** Batch × strength interaction

  -----------------------------------------------------------------
  Strength         Later − first batch, change from α = 0  Welch df
  ---------------  --------------------------------------  --------
  junyi_c2t_a0p64  +0.0047 [-0.0007, +0.0102]              5.2

  junyi_c2t_a2p13  +0.0044 [-0.0028, +0.0117]              4.7
  -----------------------------------------------------------------

**Table S33.5d** Smallest detectable paired change (80% power, two-sided 5%): MDE = half-width × (1 + t~0.80~ / t~0.975~)

  ----------------------------------------------------------------------------------------------------------------
  Paired change                                                         Mean     95% t               n   MDE (80%)
  --------------------------------------------------------------------  -------  ------------------  --  ---------
  r31 Junyi (10 subsamples) | junyi_c2t_a0p64 - a0 | pooled             +0.0010  [-0.0023, +0.0043]  10  0.0046

  r31 Junyi (10 subsamples) | junyi_c2t_a0p64 - a0 | within_kc          +0.0007  [-0.0048, +0.0061]  10  0.0076

  r31 Junyi (10 subsamples) | junyi_c2t_a2p13 - a0 | pooled             +0.0014  [-0.0017, +0.0045]  10  0.0043

  r31 Junyi (10 subsamples) | junyi_c2t_a2p13 - a0 | within_kc          -0.0033  [-0.0082, +0.0016]  10  0.0068

  r28 (4 subsamples) | Junyi calibrated, match - 0 | pooled             -0.0019  [-0.0028, -0.0009]  4   0.0012

  r28 (4 subsamples) | Junyi calibrated, match - 0 | within_kc          +0.0016  [-0.0138, +0.0169]  4   0.0201

  r28 (4 subsamples) | Junyi calibrated, strong - 0 | pooled            -0.0013  [-0.0091, +0.0065]  4   0.0102

  r28 (4 subsamples) | Junyi calibrated, strong - 0 | within_kc         -0.0013  [-0.0065, +0.0039]  4   0.0068

  r28 (4 subsamples) | DBE calibrated, match - 0 | pooled               +0.0003  [-0.0022, +0.0027]  4   0.0032

  r28 (4 subsamples) | DBE calibrated, match - 0 | within_kc            +0.0035  [-0.0019, +0.0089]  4   0.0071

  r28 (4 subsamples) | DBE calibrated, strong - 0 | pooled              -0.0007  [-0.0032, +0.0017]  4   0.0032

  r28 (4 subsamples) | DBE calibrated, strong - 0 | within_kc           +0.0052  [-0.0151, +0.0254]  4   0.0265

  r28 (4 subsamples) | DBE learning-mediated, gated - free | pooled     +0.0028  [-0.0007, +0.0063]  4   0.0046

  r28 (4 subsamples) | DBE learning-mediated, gated - free | within_kc  +0.0046  [-0.0014, +0.0106]  4   0.0079

  r29 learning-level (5 subsamples) | learnonly - free | pooled         +0.0000  [-0.0014, +0.0015]  5   0.0020

  r29 learning-level (5 subsamples) | learnonly - free | within_kc      -0.0006  [-0.0015, +0.0003]  5   0.0012

  r29 learning-level (5 subsamples) | gated - free | pooled             +0.0010  [-0.0044, +0.0065]  5   0.0073

  r29 learning-level (5 subsamples) | gated - free | within_kc          +0.0000  [-0.0057, +0.0057]  5   0.0076

  r29 learning-level (5 subsamples) | gated - learnonly | pooled        +0.0010  [-0.0041, +0.0061]  5   0.0068

  r29 learning-level (5 subsamples) | gated - learnonly | within_kc     +0.0006  [-0.0043, +0.0056]  5   0.0066

  r30 orientation (5 subsamples) | rev - first-encounter | pooled       -0.0026  [-0.0062, +0.0010]  5   0.0049

  r30 orientation (5 subsamples) | rev - first-encounter | within_kc    -0.0018  [-0.0065, +0.0028]  5   0.0062

  r30 orientation (5 subsamples) | rnd - first-encounter | pooled       -0.0033  [-0.0064, -0.0002]  5   0.0041

  r30 orientation (5 subsamples) | rnd - first-encounter | within_kc    -0.0034  [-0.0075, +0.0007]  5   0.0055
  ----------------------------------------------------------------------------------------------------------------

**Table S33.5e** Gain of the support graph at 100% of the learners: intervals with and without seed variation (supersedes the interval of Table S27.5)

  --------------------------------------------------------------------------------------------
  Outcome         Mean     t over corpus means  t over seed means   Bootstrap, corpora × seeds
  --------------  -------  -------------------  ------------------  --------------------------
  test_auc_first  +0.0007  [-0.0005, +0.0018]   [-0.0051, +0.0065]  [-0.0022, +0.0031]

  test_auc        +0.0003  [-0.0001, +0.0007]   [-0.0010, +0.0016]  [-0.0004, +0.0011]
  --------------------------------------------------------------------------------------------

# S33.6 Seed SDs and multiplicity of the decision analyses

**Table S33.6a** Seed SD of the anchored tracer's gain-rule shortfall on Junyi, by the inputs pooled

  ---------------------------------------------------------------------------------
  Judge    Pooled inputs                              Seed SD  df  95% χ² interval 
  -------  -----------------------------------------  -------  --  ----------------
  papfa_0  Table 6 (all five inputs)                  0.0198   31  [0.0159, 0.0264]

  papfa_0  ten-seed inputs (empty, map, rewired map)  0.0190   27  [0.0150, 0.0259]

  papfa_0  empty and map (regularisation comparison)  0.0222   18  [0.0168, 0.0328]

  papfa_1  Table 6 (all five inputs)                  0.0218   31  [0.0175, 0.0290]

  papfa_1  ten-seed inputs (empty, map, rewired map)  0.0209   27  [0.0165, 0.0284]

  papfa_1  empty and map (regularisation comparison)  0.0243   18  [0.0184, 0.0359]
  ---------------------------------------------------------------------------------

Table S29.5 of earlier versions (0.0241 / 0.0264) pooled the 15 anchored models of release 14.0.0 (three seeds per input) and gave learner-bootstrap intervals of the seed SD; it is superseded by the chi-square intervals here. S31.3 (0.0222 / 0.0243) pooled empty and map, ten seeds each, from the regularisation run set.

**Table S33.6b** Resolved cells and Benjamini--Hochberg adjustment within each decision analysis (normal-approximation p from each interval in seed SDs)

  ---------------------------------------------------------------------------------------------------------
  Analysis                           Effects  Resolved (unadjusted)  Expected by chance  Surviving BH at 5%
  ---------------------------------  -------  ---------------------  ------------------  ------------------
  Table 6 (Junyi)                    200      62                     10.0                53

  Table 7 (simulated worlds)         288      103                    14.4                72

  Table 8 (DBE-KT22)                 64       23                     3.2                 8

  Junyi subsample 0 (release 19)     216      94                     10.8                59

  Junyi subsample 1 (release 19)     192      50                     9.6                 0

  DBE-KT22 (release 19)              360      97                     18.0                47

  DBE-KT22 subsample 1 (release 19)  360      100                    18.0                36
  ---------------------------------------------------------------------------------------------------------

# S33.7 GKT: re-implementation against the GKT of pyKT

GKT here is a re-implementation (`models.GKT`, release 3; Section S32.1). `r33_pykt_gkt.py` trains the GKT of pyKT (pykt-toolkit 0.0.38, installed from PyPI; module `pykt/models/gkt.py` loaded on its own because the package initialiser needs a GUI toolkit; two-layer MLPs with batch norm, erase-add gate, GRU cell; hidden and embedding size 32, dropout 0.2) with the same data, subsample, batch size (64), learning rate, update budget, early stopping and evaluation as every tracer here, and the same three graphs (no edges, the oriented instructor relations, their rewiring with seed 1000), three seeds each. pyKT pads with −1 and predicts the KC at step *t* + 1 from the state after step *t*; the wrapper maps the padding and returns logits.

**Table S33.7** DBE-KT22, 50%, subsample 0: test AUC of the re-implemented GKT and of the GKT of pyKT

  ----------------------------------------------------------------------------------------------------------------------------------------------------
  Graph   Ours, first attempts (seeds)  pyKT, first attempts (seeds)  Ours, all             pyKT, all             pyKT steps (best)                   
  ------  ----------------------------  ----------------------------  --------------------  --------------------  ------------------------------------
  empty   0.7932 to 0.7966 (3)          0.7903 to 0.7917 (3)          0.7730 to 0.7761 (3)  0.7554 to 0.7609 (3)  1025 (825), 750 (550), 1450 (1250)

  auth    0.7963 to 0.7975 (3)          0.7989 to 0.8012 (3)          0.7748 to 0.7763 (3)  0.7685 to 0.7717 (3)  875 (675), 1000 (800), 775 (575)

  authdp  0.7817 to 0.7869 (3)          0.7927 to 0.7944 (3)          0.7649 to 0.7654 (3)  0.7632 to 0.7655 (3)  2000 (1875), 1000 (800), 1450 (1250)
  ----------------------------------------------------------------------------------------------------------------------------------------------------

The probe itself lost first-attempt AUC with the oriented relations (0.8134 to 0.8147 against 0.8163 to 0.8188 without a graph; undirected 0.8127 to 0.8173; Table S33.4b).

# S33.12 Runs of releases 19.0.0 and 20.0.0

judge: 11, dec_dbe: 30, dec_s1: 18, bkc: 10, sim0: 15, repro: 2, pykt: 9 training runs in `runs_r33/` (95 in all; `jobs_r33*.txt`).

