# S29.2 Corpus-matched controls at every strength, with totals (headroom)

`r28_analyse.py`, `results_r28/controls_r28.json`. Junyi at 10%, DBE-KT22 at 50% of the training learners; t intervals over subsamples.

**Table S29.2a** Edge terms and total gains

  ---------------------------------------------------------------------------------------------------------------------------------------------------------
  Corpus              n  Edge term, pooled           Edge term, within KC        True graph − ∅              DP(true) − ∅                Control AUC, first
  ------------------  -  --------------------------  --------------------------  --------------------------  --------------------------  ------------------
  junyi_c2t_a0        4  +0.0014 [−0.0070, +0.0098]  −0.0012 [−0.0040, +0.0015]  +0.0114 [+0.0039, +0.0189]  +0.0100 [+0.0084, +0.0116]  0.7142

  junyi_c2t_a0p64     4  −0.0005 [−0.0081, +0.0072]  +0.0003 [−0.0154, +0.0161]  +0.0120 [+0.0081, +0.0160]  +0.0125 [+0.0038, +0.0212]  0.7192

  junyi_c2t_a2p13     4  +0.0001 [−0.0036, +0.0038]  −0.0025 [−0.0074, +0.0024]  +0.0143 [+0.0053, +0.0233]  +0.0142 [+0.0062, +0.0222]  0.7270

  dbe_kt22_c2t_a0     4  +0.0010 [−0.0000, +0.0021]  −0.0021 [−0.0066, +0.0023]  +0.0010 [−0.0020, +0.0039]  −0.0001 [−0.0021, +0.0020]  0.7729

  dbe_kt22_c2t_a0p3   4  +0.0013 [−0.0020, +0.0045]  +0.0014 [−0.0046, +0.0073]  +0.0027 [−0.0023, +0.0076]  +0.0014 [−0.0009, +0.0036]  0.7784

  dbe_kt22_c2t_a7p44  4  +0.0003 [−0.0031, +0.0037]  +0.0030 [−0.0167, +0.0228]  +0.0004 [−0.0036, +0.0043]  +0.0001 [−0.0016, +0.0018]  0.8022

  dbe_kt22_bkt_free   4  −0.0007 [−0.0028, +0.0015]  −0.0026 [−0.0097, +0.0045]  −0.0017 [−0.0087, +0.0054]  −0.0010 [−0.0061, +0.0040]  0.6945

  dbe_kt22_bkt_gated  4  +0.0021 [+0.0007, +0.0036]  +0.0020 [−0.0026, +0.0066]  +0.0020 [+0.0006, +0.0033]  −0.0002 [−0.0015, +0.0012]  0.7434
  ---------------------------------------------------------------------------------------------------------------------------------------------------------

**Table S29.2b** Paired changes of the edge term

  ----------------------------------------------------------------------------------------------
  Paired comparison                    n  Pooled                      Within KC                 
  -----------------------------------  -  --------------------------  --------------------------
  Junyi calibrated, match - 0          4  −0.0019 [−0.0028, −0.0009]  +0.0016 [−0.0138, +0.0169]

  Junyi calibrated, strong - 0         4  −0.0013 [−0.0091, +0.0065]  −0.0013 [−0.0065, +0.0039]

  DBE calibrated, match - 0            4  +0.0003 [−0.0022, +0.0027]  +0.0035 [−0.0019, +0.0089]

  DBE calibrated, strong - 0           4  −0.0007 [−0.0032, +0.0017]  +0.0052 [−0.0151, +0.0254]

  DBE learning-mediated, gated - free  4  +0.0028 [−0.0007, +0.0063]  +0.0046 [−0.0014, +0.0106]
  ----------------------------------------------------------------------------------------------

# S29.3 Learning-mediated generator on real DBE-KT22 sequences

`r28_bktgen.py` (the prerequisite-gated learner of sim-DBE along the real KC sequences; `gated`: learning slowed by unmastered prerequisites and initial mastery consistent with the graph; `free`: neither). Not calibrated to the corpus. Edge terms: Table S29.2a.

**Table S29.3** Statistics of the real and generated corpora

  -------------------------------------------------------------------------------------------------------------------
  Corpus              Correct  Correct, first  Learner SD  Share out of order  Correct, unmet  Correct, met  Contrast
  ------------------  -------  --------------  ----------  ------------------  --------------  ------------  --------
  real                0.768    0.750           0.110       0.721               0.714           0.888         0.174

  dbe_kt22_bkt_free   0.759    0.665           0.067       0.723               0.658           0.726         0.068

  dbe_kt22_bkt_gated  0.679    0.560           0.114       0.747               0.469           0.729         0.259
  -------------------------------------------------------------------------------------------------------------------

# S29.4 Exactness of the anchored one-step rollout

The anchored tracer's predicted success and one-step outcomes used by the gain rule were compared with re-running the anchored model on the explicitly extended history for three KCs and two learners: largest absolute difference 7.9e−08.

# S29.5 AUC translations of one seed SD with intervals

`r28_decision.py junyi`. Slopes of mean quality on first-attempt AUC across the 15 decision models of a family and across its five input means; learner-bootstrap 95% intervals (2,000 draws; the noise slope with 1,000 draws of the regret part). δ = seed SD / |slope|; an interval of the slope that includes zero makes δ unbounded above. A positive slope means higher AUC with worse decisions.

**Table S29.5** AUC translations on Junyi

  -------------------------------------------------------------------------------------------------------------------------------------------------
  α  Rule    Family        Seed SD [95%]            Slope, 15 models         δ, 15 models             Slope, input means    δ, input means         
  -  ------  ------------  -----------------------  -----------------------  -----------------------  --------------------  -----------------------
  0  gain    probe         0.0060 [0.0055, 0.0066]  -1.75 [-1.89, -1.61]     0.0034 [0.0031, 0.0039]  -2.14 [-2.31, -1.95]  0.0028 [0.0025, 0.0032]

  0  gain    anchored      0.0241 [0.0234, 0.0249]  +10.93 [+9.93, +11.90]   0.0022 [0.0020, 0.0024]  +1.78 [+0.74, +2.86]  0.0136 [0.0085, 0.0332]

  0  target  probe         0.0063 [0.0051, 0.0087]  -1.20 [-1.69, -0.65]     0.0052 [0.0041, 0.0098]  -0.40 [-1.06, +0.26]  0.0156 [0.0061, 0.3322]

  0  target  anchored      0.0033 [0.0026, 0.0053]  -0.92 [-2.78, +1.14]     0.0036 [0.0014, 0.0659]  +0.04 [-2.62, +2.89]  0.0790 [0.0012, 0.0825]

  0  target  probe, noise                           -0.18 [-0.32, -0.04]     0.0346 [0.0196, 0.1402]

  1  gain    probe         0.0052 [0.0047, 0.0058]  -1.41 [-1.54, -1.27]     0.0037 [0.0033, 0.0043]  -1.69 [-1.87, -1.51]  0.0031 [0.0027, 0.0037]

  1  gain    anchored      0.0264 [0.0257, 0.0273]  +11.77 [+10.65, +12.85]  0.0022 [0.0021, 0.0025]  +1.87 [+0.57, +3.15]  0.0142 [0.0084, 0.0454]

  1  target  probe         0.0063 [0.0050, 0.0086]  -1.20 [-1.70, -0.65]     0.0052 [0.0041, 0.0097]  -0.41 [-1.07, +0.24]  0.0151 [0.0059, 0.3042]

  1  target  anchored      0.0033 [0.0026, 0.0052]  -0.94 [-2.81, +1.15]     0.0035 [0.0013, 0.0777]  -0.03 [-2.70, +2.83]  0.0998 [0.0012, 0.0833]

  1  target  probe, noise                           -0.18 [-0.32, -0.04]     0.0345 [0.0197, 0.1397]

  6  gain    probe         0.0067 [0.0058, 0.0081]  +0.32 [+0.04, +0.62]     0.0209 [0.0108, 0.1564]  +0.56 [+0.20, +0.92]  0.0120 [0.0073, 0.0352]

  6  gain    anchored      0.0386 [0.0370, 0.0403]  +15.74 [+13.66, +17.73]  0.0025 [0.0022, 0.0028]  +2.43 [-0.42, +5.17]  0.0159 [0.0073, 0.1628]

  6  target  probe         0.0062 [0.0049, 0.0086]  -1.22 [-1.73, -0.69]     0.0051 [0.0039, 0.0093]  -0.47 [-1.13, +0.19]  0.0132 [0.0056, 0.2481]

  6  target  anchored      0.0031 [0.0025, 0.0051]  -0.96 [-2.84, +1.15]     0.0033 [0.0013, 0.0745]  +0.03 [-2.62, +2.91]  0.0942 [0.0011, 0.0984]

  6  target  probe, noise                           -0.19 [-0.33, -0.06]     0.0323 [0.0188, 0.1103]
  -------------------------------------------------------------------------------------------------------------------------------------------------

# S29.6 Decision ladder on Junyi: every effect and mean loss

`r28_decision.py junyi`, `results_r28/decision_junyi.json`. 1190 decision points of 400 test learners (by position: 10: 400; 25: 303; 50: 219; 100: 151; 150: 117). Roots of the gate graph: 75 KCs (10.9%).

*α = 0.* The passed gate on the graph opens 11.3% of the candidates on average (fallback at 0.0% of decision points); 95.4% of the open candidates are roots (roots are 10.7% of all candidates). Roots vs other KCs: judge probability 0.593 vs 0.574; mean distance from 0.65 0.126 vs 0.154; share within 0.05 of 0.65 0.304 vs 0.209; control's mean absolute error against the judge 0.185 vs 0.171.

Anchors (gain rule, α = 0): oracle 0; random choice 0.1606; KC-rate rule 0.1967; PFA reference by gate: none 0.0788, map 0.1253, dp 0.1299, rand 0.1036, easy 0.0049, roots 0.1311, mid 0.1224.

**Table S29.6-0-gain-probe** gain rule, α = 0, probe decision models; control's mean loss 0.1401, seed SD 0.0060

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0127 [−0.0230, −0.0028]  −9%       −2.1 [−3.9, −0.5]

  input dp_emb - empty                         −0.0049 [−0.0137, +0.0025]  −4%       −0.8 [−2.3, +0.4]

  input map_emb - empty                        −0.0096 [−0.0156, −0.0045]  −7%       −1.6 [−2.6, −0.8]

  input map_dp_emb - empty                     −0.0024 [−0.0082, +0.0027]  −2%       −0.4 [−1.4, +0.5]

  edges support_emb - dp_emb                   −0.0078 [−0.0190, +0.0029]  −6%       −1.3 [−3.1, +0.5]

  edges map_emb - map_dp_emb                   −0.0072 [−0.0109, −0.0036]  −5%       −1.2 [−1.8, −0.6]

  gate map - none (control)                    +0.0220 [+0.0131, +0.0313]  +16%      +3.7 [+2.1, +5.3]

  gate dp - none (control)                     +0.0220 [+0.0129, +0.0303]  +16%      +3.7 [+2.2, +5.1]

  gate rand - none (control)                   +0.0017 [−0.0046, +0.0078]  +1%       +0.3 [−0.8, +1.3]

  gate easy - none (control)                   +0.0062 [−0.0028, +0.0148]  +4%       +1.0 [−0.5, +2.5]

  gate roots - none (control)                  +0.0235 [+0.0141, +0.0331]  +17%      +3.9 [+2.3, +5.6]

  gate mid - none (control)                    +0.0012 [−0.0048, +0.0065]  +1%       +0.2 [−0.8, +1.1]

  gate map - dp (control)                      +0.0000 [−0.0101, +0.0103]  +0%       +0.0 [−1.7, +1.8]

  gate map - rand (control)                    +0.0202 [+0.0124, +0.0292]  +14%      +3.4 [+2.0, +4.9]

  gate map - easy (control)                    +0.0158 [+0.0057, +0.0268]  +11%      +2.6 [+0.9, +4.6]

  gate map - roots (control)                   −0.0015 [−0.0122, +0.0091]  −1%       −0.3 [−2.0, +1.5]

  gate map - mid (control)                     +0.0208 [+0.0134, +0.0291]  +15%      +3.5 [+2.2, +4.9]

  gate map (control) - input map               +0.0316 [+0.0243, +0.0405]  +23%      +5.3 [+3.9, +6.9]

  input map + gate easy - input map            −0.0269 [−0.0354, −0.0191]  −19%      −4.5 [−6.0, −3.2]

  input map + gate map - input map             +0.0303 [+0.0271, +0.0333]  +22%      +5.1 [+4.3, +5.8]

  input map + gate roots - input map           +0.0324 [+0.0290, +0.0354]  +23%      +5.4 [+4.6, +6.2]

  input map + gate mid - input map             +0.0093 [+0.0053, +0.0133]  +7%       +1.5 [+0.9, +2.2]

  input map + easy gate - control + easy gate  −0.0426 [−0.0536, −0.0321]  −30%      −7.1 [−9.1, −5.3]
  ----------------------------------------------------------------------------------------------------

**Table S29.6-0-gain-anchored** gain rule, α = 0, anchored decision models; control's mean loss 0.0927, seed SD 0.0241

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            −0.0005 [−0.0328, +0.0331]  −1%       −0.0 [−1.3, +1.4]

  input anc_dp_emb - anc_empty                 −0.0015 [−0.0329, +0.0299]  −2%       −0.1 [−1.4, +1.2]

  input anc_map_emb - anc_empty                −0.0049 [−0.0382, +0.0307]  −5%       −0.2 [−1.6, +1.3]

  input anc_map_dp_emb - anc_empty             −0.0144 [−0.0403, +0.0163]  −16%      −0.6 [−1.7, +0.7]

  edges anc_support_emb - anc_dp_emb           +0.0011 [−0.0302, +0.0326]  +1%       +0.0 [−1.2, +1.4]

  edges anc_map_emb - anc_map_dp_emb           +0.0095 [−0.0204, +0.0362]  +10%      +0.4 [−0.8, +1.5]

  gate map - none (control)                    +0.0241 [+0.0035, +0.0546]  +26%      +1.0 [+0.1, +2.3]

  gate dp - none (control)                     +0.0296 [+0.0092, +0.0596]  +32%      +1.2 [+0.4, +2.5]

  gate rand - none (control)                   +0.0112 [−0.0069, +0.0418]  +12%      +0.5 [−0.3, +1.7]

  gate easy - none (control)                   −0.0765 [−0.1021, −0.0449]  −82%      −3.2 [−4.2, −1.9]

  gate roots - none (control)                  +0.0262 [+0.0043, +0.0566]  +28%      +1.1 [+0.2, +2.3]

  gate mid - none (control)                    +0.0300 [+0.0120, +0.0610]  +32%      +1.2 [+0.5, +2.5]

  gate map - dp (control)                      −0.0055 [−0.0141, +0.0031]  −6%       −0.2 [−0.6, +0.1]

  gate map - rand (control)                    +0.0129 [+0.0073, +0.0197]  +14%      +0.5 [+0.3, +0.8]

  gate map - easy (control)                    +0.1006 [+0.0854, +0.1141]  +108%     +4.2 [+3.5, +4.7]

  gate map - roots (control)                   −0.0021 [−0.0123, +0.0078]  −2%       −0.1 [−0.5, +0.3]

  gate map - mid (control)                     −0.0059 [−0.0118, +0.0013]  −6%       −0.2 [−0.5, +0.1]

  gate map (control) - input map               +0.0290 [+0.0056, +0.0569]  +31%      +1.2 [+0.2, +2.3]

  input map + gate easy - input map            −0.0751 [−0.0978, −0.0482]  −81%      −3.1 [−4.0, −2.0]

  input map + gate map - input map             +0.0294 [+0.0066, +0.0569]  +32%      +1.2 [+0.3, +2.4]

  input map + gate roots - input map           +0.0314 [+0.0078, +0.0605]  +34%      +1.3 [+0.3, +2.5]

  input map + gate mid - input map             +0.0344 [+0.0117, +0.0633]  +37%      +1.4 [+0.5, +2.6]

  input map + easy gate - control + easy gate  −0.0034 [−0.0213, +0.0099]  −4%       −0.1 [−0.9, +0.4]
  ----------------------------------------------------------------------------------------------------

Anchors (target rule, α = 0): oracle 0; random choice 0.1506; KC-rate rule 0.0788; PFA reference by gate: none 0.0900, map 0.0838, dp 0.0950, rand 0.0863, easy 0.1271, roots 0.0858, mid 0.0904.

**Table S29.6-0-target-probe** target rule, α = 0, probe decision models; control's mean loss 0.1289, seed SD 0.0063

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0013 [−0.0092, +0.0068]  −1%       −0.2 [−1.4, +1.0]

  input dp_emb - empty                         +0.0014 [−0.0101, +0.0134]  +1%       +0.2 [−1.4, +2.0]

  input map_emb - empty                        −0.0016 [−0.0087, +0.0058]  −1%       −0.3 [−1.3, +0.8]

  input map_dp_emb - empty                     +0.0069 [−0.0031, +0.0178]  +5%       +1.1 [−0.4, +2.7]

  edges support_emb - dp_emb                   −0.0027 [−0.0146, +0.0086]  −2%       −0.4 [−2.1, +1.2]

  edges map_emb - map_dp_emb                   −0.0085 [−0.0192, +0.0006]  −7%       −1.4 [−2.8, +0.1]

  gate map - none (control)                    −0.0246 [−0.0337, −0.0143]  −19%      −3.9 [−5.5, −2.0]

  gate dp - none (control)                     −0.0202 [−0.0289, −0.0100]  −16%      −3.2 [−4.7, −1.4]

  gate rand - none (control)                   +0.0002 [−0.0074, +0.0076]  +0%       +0.0 [−1.1, +1.1]

  gate easy - none (control)                   −0.0093 [−0.0253, +0.0051]  −7%       −1.5 [−3.9, +0.7]

  gate roots - none (control)                  −0.0250 [−0.0333, −0.0151]  −19%      −4.0 [−5.4, −2.1]

  gate mid - none (control)                    −0.0058 [−0.0145, +0.0035]  −5%       −0.9 [−2.2, +0.5]

  gate map - dp (control)                      −0.0044 [−0.0143, +0.0059]  −3%       −0.7 [−2.1, +0.9]

  gate map - rand (control)                    −0.0248 [−0.0328, −0.0156]  −19%      −3.9 [−5.5, −2.2]

  gate map - easy (control)                    −0.0152 [−0.0310, −0.0000]  −12%      −2.4 [−4.9, −0.0]

  gate map - roots (control)                   +0.0004 [−0.0087, +0.0103]  +0%       +0.1 [−1.3, +1.5]

  gate map - mid (control)                     −0.0187 [−0.0278, −0.0089]  −15%      −3.0 [−4.5, −1.2]

  gate map (control) - input map               −0.0230 [−0.0313, −0.0139]  −18%      −3.7 [−5.1, −1.9]

  input map + gate easy - input map            −0.0161 [−0.0228, −0.0092]  −12%      −2.6 [−3.6, −1.3]

  input map + gate map - input map             −0.0185 [−0.0258, −0.0113]  −14%      −2.9 [−4.2, −1.6]

  input map + gate roots - input map           −0.0189 [−0.0262, −0.0116]  −15%      −3.0 [−4.3, −1.6]

  input map + gate mid - input map             −0.0060 [−0.0140, +0.0017]  −5%       −1.0 [−2.1, +0.2]

  input map + easy gate - control + easy gate  −0.0083 [−0.0237, +0.0065]  −6%       −1.3 [−3.6, +0.9]
  ----------------------------------------------------------------------------------------------------

**Table S29.6-0-target-anchored** target rule, α = 0, anchored decision models; control's mean loss 0.0920, seed SD 0.0033

  -------------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]      
  -------------------------------------------  --------------------------  --------  --------------------
  input anc_support_emb - anc_empty            +0.0009 [−0.0052, +0.0071]  +1%       +0.3 [−1.3, +1.8]

  input anc_dp_emb - anc_empty                 −0.0011 [−0.0069, +0.0050]  −1%       −0.3 [−1.8, +1.2]

  input anc_map_emb - anc_empty                +0.0000 [−0.0066, +0.0061]  +0%       +0.0 [−1.7, +1.6]

  input anc_map_dp_emb - anc_empty             +0.0017 [−0.0057, +0.0095]  +2%       +0.5 [−1.4, +2.3]

  edges anc_support_emb - anc_dp_emb           +0.0020 [−0.0033, +0.0073]  +2%       +0.6 [−0.8, +1.9]

  edges anc_map_emb - anc_map_dp_emb           −0.0017 [−0.0088, +0.0056]  −2%       −0.5 [−2.2, +1.4]

  gate map - none (control)                    −0.0204 [−0.0257, −0.0149]  −22%      −6.1 [−8.1, −3.2]

  gate dp - none (control)                     −0.0176 [−0.0231, −0.0118]  −19%      −5.3 [−7.2, −2.7]

  gate rand - none (control)                   −0.0006 [−0.0055, +0.0046]  −1%       −0.2 [−1.4, +1.1]

  gate easy - none (control)                   +0.0422 [+0.0362, +0.0483]  +46%      +12.6 [+7.6, +16.5]

  gate roots - none (control)                  −0.0202 [−0.0254, −0.0143]  −22%      −6.0 [−8.2, −3.2]

  gate mid - none (control)                    −0.0041 [−0.0100, +0.0021]  −4%       −1.2 [−2.8, +0.5]

  gate map - dp (control)                      −0.0029 [−0.0072, +0.0015]  −3%       −0.9 [−2.1, +0.4]

  gate map - rand (control)                    −0.0198 [−0.0234, −0.0161]  −22%      −5.9 [−7.7, −3.5]

  gate map - easy (control)                    −0.0626 [−0.0678, −0.0570]  −68%      −18.8 [−23.8, −11.6]

  gate map - roots (control)                   −0.0003 [−0.0043, +0.0036]  −0%       −0.1 [−1.2, +1.0]

  gate map - mid (control)                     −0.0163 [−0.0208, −0.0118]  −18%      −4.9 [−6.6, −2.7]

  gate map (control) - input map               −0.0205 [−0.0256, −0.0151]  −22%      −6.1 [−8.2, −3.3]

  input map + gate easy - input map            +0.0442 [+0.0387, +0.0493]  +48%      +13.2 [+8.2, +16.9]

  input map + gate map - input map             −0.0230 [−0.0308, −0.0159]  −25%      −6.9 [−9.6, −3.5]

  input map + gate roots - input map           −0.0230 [−0.0310, −0.0157]  −25%      −6.9 [−9.5, −3.6]

  input map + gate mid - input map             −0.0035 [−0.0091, +0.0023]  −4%       −1.0 [−2.6, +0.6]

  input map + easy gate - control + easy gate  +0.0020 [−0.0018, +0.0062]  +2%       +0.6 [−0.5, +1.7]
  -------------------------------------------------------------------------------------------------------

*α = 1.* The passed gate on the graph opens 11.3% of the candidates on average (fallback at 0.0% of decision points); 95.4% of the open candidates are roots (roots are 10.7% of all candidates). Roots vs other KCs: judge probability 0.593 vs 0.574; mean distance from 0.65 0.126 vs 0.154; share within 0.05 of 0.65 0.304 vs 0.209; control's mean absolute error against the judge 0.185 vs 0.171.

Anchors (gain rule, α = 1): oracle 0; random choice 0.1675; KC-rate rule 0.1959; PFA reference by gate: none 0.0867, map 0.1279, dp 0.1350, rand 0.1146, easy 0.0041, roots 0.1341, mid 0.1305.

**Table S29.6-1-gain-probe** gain rule, α = 1, probe decision models; control's mean loss 0.1510, seed SD 0.0052

  -----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]    
  -------------------------------------------  --------------------------  --------  ------------------
  input support_emb - empty                    −0.0086 [−0.0170, −0.0008]  −6%       −1.6 [−3.2, −0.2]

  input dp_emb - empty                         −0.0032 [−0.0113, +0.0032]  −2%       −0.6 [−2.2, +0.6]

  input map_emb - empty                        −0.0105 [−0.0157, −0.0055]  −7%       −2.0 [−3.0, −1.1]

  input map_dp_emb - empty                     −0.0012 [−0.0060, +0.0035]  −1%       −0.2 [−1.1, +0.7]

  edges support_emb - dp_emb                   −0.0054 [−0.0145, +0.0037]  −4%       −1.0 [−2.8, +0.7]

  edges map_emb - map_dp_emb                   −0.0093 [−0.0141, −0.0049]  −6%       −1.8 [−2.7, −0.9]

  gate map - none (control)                    +0.0127 [+0.0055, +0.0205]  +8%       +2.4 [+1.0, +3.9]

  gate dp - none (control)                     +0.0131 [+0.0055, +0.0201]  +9%       +2.5 [+1.0, +3.9]

  gate rand - none (control)                   −0.0005 [−0.0053, +0.0041]  −0%       −0.1 [−1.0, +0.8]

  gate easy - none (control)                   +0.0027 [−0.0052, +0.0103]  +2%       +0.5 [−1.0, +2.0]

  gate roots - none (control)                  +0.0140 [+0.0061, +0.0221]  +9%       +2.7 [+1.1, +4.3]

  gate mid - none (control)                    −0.0019 [−0.0063, +0.0017]  −1%       −0.4 [−1.2, +0.3]

  gate map - dp (control)                      −0.0004 [−0.0092, +0.0085]  −0%       −0.1 [−1.7, +1.6]

  gate map - rand (control)                    +0.0132 [+0.0068, +0.0208]  +9%       +2.5 [+1.3, +4.0]

  gate map - easy (control)                    +0.0100 [+0.0008, +0.0197]  +7%       +1.9 [+0.1, +3.8]

  gate map - roots (control)                   −0.0013 [−0.0104, +0.0078]  −1%       −0.2 [−2.0, +1.5]

  gate map - mid (control)                     +0.0146 [+0.0090, +0.0217]  +10%      +2.8 [+1.7, +4.1]

  gate map (control) - input map               +0.0232 [+0.0164, +0.0315]  +15%      +4.4 [+3.0, +6.0]

  input map + gate easy - input map            −0.0315 [−0.0413, −0.0227]  −21%      −6.0 [−8.0, −4.2]

  input map + gate map - input map             +0.0216 [+0.0176, +0.0253]  +14%      +4.1 [+3.2, +4.9]

  input map + gate roots - input map           +0.0232 [+0.0192, +0.0270]  +15%      +4.4 [+3.5, +5.3]

  input map + gate mid - input map             +0.0085 [+0.0035, +0.0131]  +6%       +1.6 [+0.7, +2.5]

  input map + easy gate - control + easy gate  −0.0447 [−0.0562, −0.0343]  −30%      −8.5 [−10.8, −6.3]
  -----------------------------------------------------------------------------------------------------

**Table S29.6-1-gain-probe-means** Mean loss by input, gate and seed

  ------------------------------------------
  Input        Gate   Seed 0  Seed 1  Seed 2
  -----------  -----  ------  ------  ------
  empty        none   0.1494  0.1555  0.1480

  empty        map    0.1586  0.1609  0.1714

  empty        dp     0.1582  0.1625  0.1714

  empty        rand   0.1495  0.1537  0.1481

  empty        easy   0.1455  0.1559  0.1595

  empty        roots  0.1591  0.1626  0.1730

  empty        mid    0.1485  0.1490  0.1496

  support_emb  none   0.1440  0.1340  0.1491

  support_emb  map    0.1725  0.1575  0.1778

  support_emb  dp     0.1729  0.1587  0.1763

  support_emb  rand   0.1525  0.1480  0.1499

  support_emb  easy   0.1482  0.1451  0.1576

  support_emb  roots  0.1733  0.1588  0.1827

  support_emb  mid    0.1485  0.1478  0.1584

  dp_emb       none   0.1506  0.1522  0.1404

  dp_emb       map    0.1793  0.1755  0.1814

  dp_emb       dp     0.1795  0.1757  0.1802

  dp_emb       rand   0.1515  0.1542  0.1497

  dp_emb       easy   0.1323  0.1541  0.1430

  dp_emb       roots  0.1803  0.1761  0.1836

  dp_emb       mid    0.1496  0.1566  0.1562

  map_emb      none   0.1371  0.1403  0.1439

  map_emb      map    0.1620  0.1627  0.1614

  map_emb      dp     0.1615  0.1640  0.1604

  map_emb      rand   0.1457  0.1450  0.1419

  map_emb      easy   0.1115  0.0984  0.1169

  map_emb      roots  0.1644  0.1639  0.1628

  map_emb      mid    0.1517  0.1451  0.1502

  map_dp_emb   none   0.1472  0.1490  0.1531

  map_dp_emb   map    0.1826  0.1676  0.1624

  map_dp_emb   dp     0.1844  0.1681  0.1626

  map_dp_emb   rand   0.1524  0.1533  0.1523

  map_dp_emb   easy   0.1449  0.1422  0.1624

  map_dp_emb   roots  0.1853  0.1692  0.1633

  map_dp_emb   mid    0.1432  0.1578  0.1641
  ------------------------------------------

**Table S29.6-1-gain-probe-positions** Effects by decision position (means over seeds)

  ----------------------------------------------------------------------------------------
  Effect                                       pos 10   pos 25   pos 50   pos 100  pos 150
  -------------------------------------------  -------  -------  -------  -------  -------
  input support_emb - empty                    −0.0089  −0.0099  −0.0073  −0.0085  −0.0067

  input dp_emb - empty                         −0.0004  −0.0044  −0.0040  −0.0057  −0.0049

  input map_emb - empty                        −0.0130  −0.0119  −0.0087  −0.0087  −0.0038

  input map_dp_emb - empty                     −0.0031  −0.0027  −0.0009  +0.0018  +0.0049

  edges support_emb - dp_emb                   −0.0084  −0.0055  −0.0033  −0.0028  −0.0018

  edges map_emb - map_dp_emb                   −0.0100  −0.0092  −0.0078  −0.0105  −0.0087

  gate map - none (control)                    +0.0121  +0.0119  +0.0158  +0.0123  +0.0115

  input map + gate easy - input map            −0.0362  −0.0331  −0.0290  −0.0267  −0.0223

  input map + gate map - input map             +0.0275  +0.0216  +0.0178  +0.0173  +0.0138

  input map + gate roots - input map           +0.0292  +0.0228  +0.0189  +0.0193  +0.0173

  input map + gate mid - input map             +0.0107  +0.0083  +0.0079  +0.0063  +0.0060

  input map + easy gate - control + easy gate  −0.0545  −0.0494  −0.0399  −0.0328  −0.0235
  ----------------------------------------------------------------------------------------

**Table S29.6-1-gain-anchored** gain rule, α = 1, anchored decision models; control's mean loss 0.1024, seed SD 0.0264

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            −0.0008 [−0.0359, +0.0368]  −1%       −0.0 [−1.4, +1.4]

  input anc_dp_emb - anc_empty                 −0.0015 [−0.0375, +0.0344]  −1%       −0.1 [−1.4, +1.3]

  input anc_map_emb - anc_empty                −0.0060 [−0.0426, +0.0332]  −6%       −0.2 [−1.6, +1.3]

  input anc_map_dp_emb - anc_empty             −0.0171 [−0.0459, +0.0168]  −17%      −0.6 [−1.7, +0.6]

  edges anc_support_emb - anc_dp_emb           +0.0007 [−0.0345, +0.0362]  +1%       +0.0 [−1.3, +1.4]

  edges anc_map_emb - anc_map_dp_emb           +0.0111 [−0.0204, +0.0399]  +11%      +0.4 [−0.8, +1.5]

  gate map - none (control)                    +0.0173 [−0.0058, +0.0511]  +17%      +0.7 [−0.2, +1.9]

  gate dp - none (control)                     +0.0249 [+0.0019, +0.0582]  +24%      +0.9 [+0.1, +2.2]

  gate rand - none (control)                   +0.0122 [−0.0086, +0.0460]  +12%      +0.5 [−0.3, +1.7]

  gate easy - none (control)                   −0.0867 [−0.1147, −0.0520]  −85%      −3.3 [−4.3, −2.0]

  gate roots - none (control)                  +0.0194 [−0.0049, +0.0531]  +19%      +0.7 [−0.2, +2.0]

  gate mid - none (control)                    +0.0284 [+0.0075, +0.0627]  +28%      +1.1 [+0.3, +2.4]

  gate map - dp (control)                      −0.0077 [−0.0167, +0.0011]  −7%       −0.3 [−0.6, +0.0]

  gate map - rand (control)                    +0.0050 [−0.0006, +0.0122]  +5%       +0.2 [−0.0, +0.5]

  gate map - easy (control)                    +0.1039 [+0.0884, +0.1177]  +102%     +3.9 [+3.3, +4.5]

  gate map - roots (control)                   −0.0022 [−0.0128, +0.0081]  −2%       −0.1 [−0.5, +0.3]

  gate map - mid (control)                     −0.0111 [−0.0171, −0.0034]  −11%      −0.4 [−0.6, −0.1]

  gate map (control) - input map               +0.0233 [−0.0019, +0.0527]  +23%      +0.9 [−0.1, +2.0]

  input map + gate easy - input map            −0.0842 [−0.1087, −0.0558]  −82%      −3.2 [−4.1, −2.1]

  input map + gate map - input map             +0.0234 [−0.0013, +0.0525]  +23%      +0.9 [−0.0, +2.0]

  input map + gate roots - input map           +0.0256 [−0.0001, +0.0563]  +25%      +1.0 [−0.0, +2.1]

  input map + gate mid - input map             +0.0340 [+0.0086, +0.0644]  +33%      +1.3 [+0.3, +2.4]

  input map + easy gate - control + easy gate  −0.0035 [−0.0217, +0.0101]  −3%       −0.1 [−0.8, +0.4]
  ----------------------------------------------------------------------------------------------------

**Table S29.6-1-gain-anchored-means** Mean loss by input, gate and seed

  ----------------------------------------------
  Input            Gate   Seed 0  Seed 1  Seed 2
  ---------------  -----  ------  ------  ------
  anc_empty        none   0.1240  0.1153  0.0679

  anc_empty        map    0.1145  0.1280  0.1165

  anc_empty        dp     0.1226  0.1347  0.1246

  anc_empty        rand   0.1146  0.1157  0.1135

  anc_empty        easy   0.0066  0.0334  0.0071

  anc_empty        roots  0.1151  0.1325  0.1178

  anc_empty        mid    0.1302  0.1318  0.1303

  anc_support_emb  none   0.1310  0.0760  0.0979

  anc_support_emb  map    0.1217  0.1283  0.1319

  anc_support_emb  dp     0.1286  0.1341  0.1385

  anc_support_emb  rand   0.1208  0.1120  0.1167

  anc_support_emb  easy   0.0633  0.0140  0.0165

  anc_support_emb  roots  0.1225  0.1340  0.1362

  anc_support_emb  mid    0.1302  0.1305  0.1337

  anc_dp_emb       none   0.1229  0.1088  0.0710

  anc_dp_emb       map    0.1156  0.1229  0.1146

  anc_dp_emb       dp     0.1236  0.1302  0.1230

  anc_dp_emb       rand   0.1134  0.1136  0.1135

  anc_dp_emb       easy   0.0050  0.0450  0.0130

  anc_dp_emb       roots  0.1167  0.1244  0.1153

  anc_dp_emb       mid    0.1303  0.1315  0.1305

  anc_map_emb      none   0.1220  0.1017  0.0654

  anc_map_emb      map    0.1152  0.1280  0.1161

  anc_map_emb      dp     0.1251  0.1353  0.1242

  anc_map_emb      rand   0.1189  0.1134  0.1132

  anc_map_emb      easy   0.0191  0.0056  0.0119

  anc_map_emb      roots  0.1155  0.1343  0.1161

  anc_map_emb      mid    0.1303  0.1305  0.1303

  anc_map_dp_emb   none   0.0762  0.0750  0.1046

  anc_map_dp_emb   map    0.1194  0.1312  0.1206

  anc_map_dp_emb   dp     0.1272  0.1366  0.1304

  anc_map_dp_emb   rand   0.1152  0.1119  0.1183

  anc_map_dp_emb   easy   0.0110  0.0137  0.0330

  anc_map_dp_emb   roots  0.1224  0.1369  0.1220

  anc_map_dp_emb   mid    0.1302  0.1304  0.1306
  ----------------------------------------------

Anchors (target rule, α = 1): oracle 0; random choice 0.1507; KC-rate rule 0.0794; PFA reference by gate: none 0.0900, map 0.0830, dp 0.0951, rand 0.0863, easy 0.1270, roots 0.0858, mid 0.0904.

**Table S29.6-1-target-probe** target rule, α = 1, probe decision models; control's mean loss 0.1290, seed SD 0.0063

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0013 [−0.0092, +0.0067]  −1%       −0.2 [−1.4, +1.0]

  input dp_emb - empty                         +0.0014 [−0.0101, +0.0135]  +1%       +0.2 [−1.4, +2.0]

  input map_emb - empty                        −0.0018 [−0.0090, +0.0055]  −1%       −0.3 [−1.3, +0.8]

  input map_dp_emb - empty                     +0.0069 [−0.0031, +0.0177]  +5%       +1.1 [−0.4, +2.6]

  edges support_emb - dp_emb                   −0.0027 [−0.0146, +0.0085]  −2%       −0.4 [−2.2, +1.2]

  edges map_emb - map_dp_emb                   −0.0087 [−0.0192, +0.0004]  −7%       −1.4 [−2.9, +0.0]

  gate map - none (control)                    −0.0244 [−0.0336, −0.0140]  −19%      −3.9 [−5.5, −2.0]

  gate dp - none (control)                     −0.0202 [−0.0289, −0.0101]  −16%      −3.2 [−4.7, −1.4]

  gate rand - none (control)                   +0.0002 [−0.0073, +0.0075]  +0%       +0.0 [−1.1, +1.1]

  gate easy - none (control)                   −0.0093 [−0.0254, +0.0052]  −7%       −1.5 [−3.9, +0.7]

  gate roots - none (control)                  −0.0250 [−0.0332, −0.0153]  −19%      −4.0 [−5.5, −2.1]

  gate mid - none (control)                    −0.0059 [−0.0145, +0.0031]  −5%       −0.9 [−2.2, +0.5]

  gate map - dp (control)                      −0.0042 [−0.0141, +0.0062]  −3%       −0.7 [−2.1, +0.9]

  gate map - rand (control)                    −0.0246 [−0.0327, −0.0150]  −19%      −3.9 [−5.5, −2.2]

  gate map - easy (control)                    −0.0150 [−0.0307, +0.0003]  −12%      −2.4 [−4.9, +0.0]

  gate map - roots (control)                   +0.0006 [−0.0084, +0.0105]  +0%       +0.1 [−1.3, +1.6]

  gate map - mid (control)                     −0.0185 [−0.0276, −0.0085]  −14%      −3.0 [−4.4, −1.2]

  gate map (control) - input map               −0.0226 [−0.0309, −0.0134]  −18%      −3.6 [−5.0, −1.9]

  input map + gate easy - input map            −0.0159 [−0.0226, −0.0090]  −12%      −2.5 [−3.6, −1.3]

  input map + gate map - input map             −0.0188 [−0.0261, −0.0116]  −15%      −3.0 [−4.3, −1.6]

  input map + gate roots - input map           −0.0188 [−0.0260, −0.0115]  −15%      −3.0 [−4.3, −1.6]

  input map + gate mid - input map             −0.0058 [−0.0138, +0.0018]  −5%       −0.9 [−2.1, +0.2]

  input map + easy gate - control + easy gate  −0.0083 [−0.0236, +0.0065]  −6%       −1.3 [−3.6, +0.9]
  ----------------------------------------------------------------------------------------------------

**Table S29.6-1-target-probe-means** Mean loss by input, gate and seed

  ------------------------------------------
  Input        Gate   Seed 0  Seed 1  Seed 2
  -----------  -----  ------  ------  ------
  empty        none   0.1315  0.1233  0.1321

  empty        map    0.1127  0.0984  0.1026

  empty        dp     0.1157  0.1025  0.1081

  empty        rand   0.1327  0.1242  0.1306

  empty        easy   0.1349  0.1054  0.1186

  empty        roots  0.1104  0.0989  0.1026

  empty        mid    0.1182  0.1283  0.1227

  support_emb  none   0.1319  0.1252  0.1259

  support_emb  map    0.1157  0.1006  0.0952

  support_emb  dp     0.1205  0.1024  0.0982

  support_emb  rand   0.1329  0.1227  0.1248

  support_emb  easy   0.1203  0.1148  0.1210

  support_emb  roots  0.1155  0.1004  0.0953

  support_emb  mid    0.1185  0.1183  0.1211

  dp_emb       none   0.1415  0.1261  0.1235

  dp_emb       map    0.1103  0.1093  0.1057

  dp_emb       dp     0.1143  0.1130  0.1081

  dp_emb       rand   0.1360  0.1295  0.1234

  dp_emb       easy   0.1212  0.1116  0.1217

  dp_emb       roots  0.1112  0.1081  0.1056

  dp_emb       mid    0.1261  0.1306  0.1158

  map_emb      none   0.1275  0.1287  0.1253

  map_emb      map    0.1131  0.1035  0.1084

  map_emb      dp     0.1189  0.1078  0.1125

  map_emb      rand   0.1320  0.1302  0.1224

  map_emb      easy   0.1119  0.1087  0.1133

  map_emb      roots  0.1135  0.1034  0.1082

  map_emb      mid    0.1229  0.1257  0.1154

  map_dp_emb   none   0.1449  0.1314  0.1314

  map_dp_emb   map    0.1191  0.1032  0.1125

  map_dp_emb   dp     0.1214  0.1048  0.1130

  map_dp_emb   rand   0.1385  0.1284  0.1298

  map_dp_emb   easy   0.1173  0.1066  0.1215

  map_dp_emb   roots  0.1197  0.1034  0.1114

  map_dp_emb   mid    0.1301  0.1257  0.1209
  ------------------------------------------

**Table S29.6-1-target-probe-positions** Effects by decision position (means over seeds)

  ----------------------------------------------------------------------------------------
  Effect                                       pos 10   pos 25   pos 50   pos 100  pos 150
  -------------------------------------------  -------  -------  -------  -------  -------
  input support_emb - empty                    −0.0037  +0.0036  −0.0025  −0.0014  −0.0033

  input dp_emb - empty                         −0.0035  +0.0077  +0.0029  +0.0024  −0.0021

  input map_emb - empty                        −0.0026  +0.0049  −0.0091  −0.0069  +0.0039

  input map_dp_emb - empty                     +0.0088  +0.0050  +0.0088  +0.0097  −0.0013

  edges support_emb - dp_emb                   −0.0002  −0.0041  −0.0054  −0.0038  −0.0012

  edges map_emb - map_dp_emb                   −0.0114  −0.0001  −0.0179  −0.0166  +0.0053

  gate map - none (control)                    −0.0272  −0.0200  −0.0241  −0.0227  −0.0287

  input map + gate easy - input map            −0.0113  −0.0104  −0.0126  −0.0201  −0.0464

  input map + gate map - input map             −0.0238  −0.0229  −0.0149  −0.0083  −0.0122

  input map + gate roots - input map           −0.0232  −0.0217  −0.0154  −0.0098  −0.0139

  input map + gate mid - input map             −0.0106  −0.0109  +0.0016  +0.0035  −0.0025

  input map + easy gate - control + easy gate  −0.0145  −0.0046  −0.0090  −0.0019  −0.0035
  ----------------------------------------------------------------------------------------

**Table S29.6-1-target-anchored** target rule, α = 1, anchored decision models; control's mean loss 0.0921, seed SD 0.0033

  -------------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]      
  -------------------------------------------  --------------------------  --------  --------------------
  input anc_support_emb - anc_empty            +0.0008 [−0.0052, +0.0071]  +1%       +0.2 [−1.3, +1.8]

  input anc_dp_emb - anc_empty                 −0.0011 [−0.0069, +0.0050]  −1%       −0.3 [−1.8, +1.2]

  input anc_map_emb - anc_empty                −0.0001 [−0.0067, +0.0060]  −0%       −0.0 [−1.7, +1.6]

  input anc_map_dp_emb - anc_empty             +0.0017 [−0.0057, +0.0095]  +2%       +0.5 [−1.4, +2.3]

  edges anc_support_emb - anc_dp_emb           +0.0019 [−0.0033, +0.0072]  +2%       +0.6 [−0.8, +1.9]

  edges anc_map_emb - anc_map_dp_emb           −0.0018 [−0.0089, +0.0054]  −2%       −0.5 [−2.2, +1.3]

  gate map - none (control)                    −0.0205 [−0.0257, −0.0150]  −22%      −6.2 [−8.2, −3.2]

  gate dp - none (control)                     −0.0177 [−0.0232, −0.0119]  −19%      −5.3 [−7.3, −2.7]

  gate rand - none (control)                   −0.0006 [−0.0055, +0.0046]  −1%       −0.2 [−1.5, +1.1]

  gate easy - none (control)                   +0.0421 [+0.0361, +0.0483]  +46%      +12.7 [+7.6, +16.7]

  gate roots - none (control)                  −0.0202 [−0.0255, −0.0143]  −22%      −6.1 [−8.3, −3.2]

  gate mid - none (control)                    −0.0041 [−0.0099, +0.0021]  −4%       −1.2 [−2.8, +0.5]

  gate map - dp (control)                      −0.0028 [−0.0072, +0.0014]  −3%       −0.9 [−2.1, +0.4]

  gate map - rand (control)                    −0.0199 [−0.0235, −0.0161]  −22%      −6.0 [−7.8, −3.6]

  gate map - easy (control)                    −0.0626 [−0.0678, −0.0572]  −68%      −18.9 [−24.0, −11.7]

  gate map - roots (control)                   −0.0003 [−0.0042, +0.0037]  −0%       −0.1 [−1.2, +1.0]

  gate map - mid (control)                     −0.0165 [−0.0210, −0.0119]  −18%      −5.0 [−6.7, −2.7]

  gate map (control) - input map               −0.0205 [−0.0255, −0.0152]  −22%      −6.2 [−8.2, −3.3]

  input map + gate easy - input map            +0.0441 [+0.0387, +0.0492]  +48%      +13.3 [+8.2, +17.1]

  input map + gate map - input map             −0.0230 [−0.0307, −0.0161]  −25%      −7.0 [−9.8, −3.6]

  input map + gate roots - input map           −0.0229 [−0.0310, −0.0156]  −25%      −6.9 [−9.6, −3.6]

  input map + gate mid - input map             −0.0035 [−0.0091, +0.0023]  −4%       −1.0 [−2.6, +0.6]

  input map + easy gate - control + easy gate  +0.0019 [−0.0020, +0.0061]  +2%       +0.6 [−0.5, +1.7]
  -------------------------------------------------------------------------------------------------------

**Table S29.6-1-target-anchored-means** Mean loss by input, gate and seed

  ----------------------------------------------
  Input            Gate   Seed 0  Seed 1  Seed 2
  ---------------  -----  ------  ------  ------
  anc_empty        none   0.0878  0.0951  0.0934

  anc_empty        map    0.0739  0.0702  0.0707

  anc_empty        dp     0.0776  0.0740  0.0716

  anc_empty        rand   0.0893  0.0929  0.0922

  anc_empty        easy   0.1367  0.1346  0.1311

  anc_empty        roots  0.0747  0.0701  0.0708

  anc_empty        mid    0.0875  0.0897  0.0869

  anc_support_emb  none   0.0928  0.0913  0.0946

  anc_support_emb  map    0.0729  0.0613  0.0724

  anc_support_emb  dp     0.0758  0.0656  0.0745

  anc_support_emb  rand   0.0907  0.0902  0.0967

  anc_support_emb  easy   0.1283  0.1336  0.0991

  anc_support_emb  roots  0.0731  0.0609  0.0725

  anc_support_emb  mid    0.0908  0.0858  0.0926

  anc_dp_emb       none   0.0884  0.0928  0.0917

  anc_dp_emb       map    0.0748  0.0693  0.0738

  anc_dp_emb       dp     0.0765  0.0723  0.0784

  anc_dp_emb       rand   0.0899  0.0923  0.0922

  anc_dp_emb       easy   0.1313  0.1234  0.1339

  anc_dp_emb       roots  0.0758  0.0692  0.0757

  anc_dp_emb       mid    0.0872  0.0912  0.0908

  anc_map_emb      none   0.0935  0.0888  0.0938

  anc_map_emb      map    0.0723  0.0620  0.0728

  anc_map_emb      dp     0.0747  0.0669  0.0763

  anc_map_emb      rand   0.0942  0.0873  0.0924

  anc_map_emb      easy   0.1381  0.1342  0.1360

  anc_map_emb      roots  0.0719  0.0617  0.0736

  anc_map_emb      mid    0.0918  0.0858  0.0881

  anc_map_dp_emb   none   0.0938  0.0889  0.0988

  anc_map_dp_emb   map    0.0770  0.0583  0.0733

  anc_map_dp_emb   dp     0.0830  0.0608  0.0759

  anc_map_dp_emb   rand   0.0969  0.0872  0.0962

  anc_map_dp_emb   easy   0.1351  0.1314  0.1030

  anc_map_dp_emb   roots  0.0783  0.0577  0.0726

  anc_map_dp_emb   mid    0.0874  0.0848  0.0962
  ----------------------------------------------

*α = 6.* The passed gate on the graph opens 11.3% of the candidates on average (fallback at 0.0% of decision points); 95.4% of the open candidates are roots (roots are 10.7% of all candidates). Roots vs other KCs: judge probability 0.593 vs 0.575; mean distance from 0.65 0.126 vs 0.155; share within 0.05 of 0.65 0.304 vs 0.208; control's mean absolute error against the judge 0.185 vs 0.172.

Anchors (gain rule, α = 6): oracle 0; random choice 0.2032; KC-rate rule 0.1925; PFA reference by gate: none 0.1277, map 0.1482, dp 0.1617, rand 0.1711, easy 0.0018, roots 0.1505, mid 0.1703.

**Table S29.6-6-gain-probe** gain rule, α = 6, probe decision models; control's mean loss 0.2085, seed SD 0.0067

  -----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]    
  -------------------------------------------  --------------------------  --------  ------------------
  input support_emb - empty                    +0.0129 [+0.0064, +0.0186]  +6%       +1.9 [+1.0, +2.8]

  input dp_emb - empty                         +0.0057 [−0.0027, +0.0131]  +3%       +0.8 [−0.4, +1.9]

  input map_emb - empty                        −0.0157 [−0.0271, −0.0063]  −8%       −2.3 [−4.0, −0.9]

  input map_dp_emb - empty                     +0.0055 [−0.0009, +0.0128]  +3%       +0.8 [−0.1, +1.9]

  edges support_emb - dp_emb                   +0.0072 [−0.0012, +0.0166]  +3%       +1.1 [−0.2, +2.3]

  edges map_emb - map_dp_emb                   −0.0211 [−0.0339, −0.0107]  −10%      −3.2 [−5.0, −1.5]

  gate map - none (control)                    −0.0347 [−0.0386, −0.0306]  −17%      −5.2 [−6.1, −4.2]

  gate dp - none (control)                     −0.0334 [−0.0377, −0.0290]  −16%      −5.0 [−5.9, −4.0]

  gate rand - none (control)                   −0.0132 [−0.0193, −0.0061]  −6%       −2.0 [−2.9, −0.9]

  gate easy - none (control)                   −0.0159 [−0.0306, +0.0013]  −8%       −2.4 [−4.5, +0.2]

  gate roots - none (control)                  −0.0357 [−0.0398, −0.0317]  −17%      −5.3 [−6.3, −4.3]

  gate mid - none (control)                    −0.0193 [−0.0356, −0.0023]  −9%       −2.9 [−5.2, −0.3]

  gate map - dp (control)                      −0.0013 [−0.0041, +0.0012]  −1%       −0.2 [−0.6, +0.2]

  gate map - rand (control)                    −0.0215 [−0.0274, −0.0167]  −10%      −3.2 [−4.2, −2.3]

  gate map - easy (control)                    −0.0188 [−0.0350, −0.0048]  −9%       −2.8 [−5.1, −0.7]

  gate map - roots (control)                   +0.0010 [−0.0010, +0.0032]  +0%       +0.2 [−0.1, +0.5]

  gate map - mid (control)                     −0.0154 [−0.0338, +0.0013]  −7%       −2.3 [−5.0, +0.2]

  gate map (control) - input map               −0.0190 [−0.0276, −0.0074]  −9%       −2.8 [−4.1, −1.0]

  input map + gate easy - input map            −0.0553 [−0.0722, −0.0386]  −27%      −8.2 [−11.0, −5.4]

  input map + gate map - input map             −0.0219 [−0.0314, −0.0103]  −10%      −3.3 [−4.7, −1.5]

  input map + gate roots - input map           −0.0241 [−0.0339, −0.0133]  −12%      −3.6 [−5.1, −1.8]

  input map + gate mid - input map             +0.0036 [−0.0134, +0.0222]  +2%       +0.5 [−2.0, +3.3]

  input map + easy gate - control + easy gate  −0.0551 [−0.0764, −0.0354]  −26%      −8.2 [−11.6, −5.0]
  -----------------------------------------------------------------------------------------------------

**Table S29.6-6-gain-anchored** gain rule, α = 6, anchored decision models; control's mean loss 0.1520, seed SD 0.0386

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            −0.0019 [−0.0546, +0.0543]  −1%       −0.0 [−1.4, +1.4]

  input anc_dp_emb - anc_empty                 −0.0005 [−0.0592, +0.0577]  −0%       −0.0 [−1.5, +1.5]

  input anc_map_emb - anc_empty                −0.0117 [−0.0635, +0.0459]  −8%       −0.3 [−1.6, +1.2]

  input anc_map_dp_emb - anc_empty             −0.0306 [−0.0742, +0.0171]  −20%      −0.8 [−1.9, +0.4]

  edges anc_support_emb - anc_dp_emb           −0.0014 [−0.0575, +0.0517]  −1%       −0.0 [−1.5, +1.3]

  edges anc_map_emb - anc_map_dp_emb           +0.0189 [−0.0209, +0.0591]  +12%      +0.5 [−0.5, +1.5]

  gate map - none (control)                    −0.0113 [−0.0490, +0.0383]  −7%       −0.3 [−1.3, +1.0]

  gate dp - none (control)                     +0.0014 [−0.0349, +0.0501]  +1%       +0.0 [−0.9, +1.3]

  gate rand - none (control)                   +0.0176 [−0.0169, +0.0668]  +12%      +0.5 [−0.4, +1.7]

  gate easy - none (control)                   −0.1376 [−0.1770, −0.0880]  −91%      −3.6 [−4.6, −2.3]

  gate roots - none (control)                  −0.0145 [−0.0527, +0.0345]  −10%      −0.4 [−1.4, +0.9]

  gate mid - none (control)                    +0.0181 [−0.0174, +0.0684]  +12%      +0.5 [−0.4, +1.8]

  gate map - dp (control)                      −0.0127 [−0.0243, −0.0015]  −8%       −0.3 [−0.6, −0.0]

  gate map - rand (control)                    −0.0288 [−0.0354, −0.0201]  −19%      −0.7 [−0.9, −0.5]

  gate map - easy (control)                    +0.1263 [+0.1093, +0.1414]  +83%      +3.3 [+2.8, +3.7]

  gate map - roots (control)                   +0.0033 [−0.0094, +0.0156]  +2%       +0.1 [−0.2, +0.4]

  gate map - mid (control)                     −0.0293 [−0.0360, −0.0201]  −19%      −0.8 [−0.9, −0.5]

  gate map (control) - input map               +0.0005 [−0.0366, +0.0361]  +0%       +0.0 [−0.9, +0.9]

  input map + gate easy - input map            −0.1299 [−0.1659, −0.0937]  −85%      −3.4 [−4.3, −2.4]

  input map + gate map - input map             −0.0000 [−0.0361, +0.0360]  −0%       −0.0 [−0.9, +0.9]

  input map + gate roots - input map           −0.0035 [−0.0406, +0.0343]  −2%       −0.1 [−1.0, +0.9]

  input map + gate mid - input map             +0.0293 [−0.0085, +0.0668]  +19%      +0.8 [−0.2, +1.7]

  input map + easy gate - control + easy gate  −0.0041 [−0.0233, +0.0105]  −3%       −0.1 [−0.6, +0.3]
  ----------------------------------------------------------------------------------------------------

Anchors (target rule, α = 6): oracle 0; random choice 0.1513; KC-rate rule 0.0816; PFA reference by gate: none 0.0908, map 0.0922, dp 0.0951, rand 0.0874, easy 0.1272, roots 0.0858, mid 0.0910.

**Table S29.6-6-target-probe** target rule, α = 6, probe decision models; control's mean loss 0.1299, seed SD 0.0062

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0016 [−0.0095, +0.0061]  −1%       −0.3 [−1.4, +0.9]

  input dp_emb - empty                         +0.0008 [−0.0106, +0.0127]  +1%       +0.1 [−1.5, +1.9]

  input map_emb - empty                        −0.0024 [−0.0095, +0.0049]  −2%       −0.4 [−1.4, +0.7]

  input map_dp_emb - empty                     +0.0067 [−0.0031, +0.0173]  +5%       +1.1 [−0.4, +2.6]

  edges support_emb - dp_emb                   −0.0024 [−0.0143, +0.0089]  −2%       −0.4 [−2.1, +1.2]

  edges map_emb - map_dp_emb                   −0.0090 [−0.0196, +0.0002]  −7%       −1.5 [−3.0, +0.0]

  gate map - none (control)                    −0.0207 [−0.0299, −0.0108]  −16%      −3.3 [−4.9, −1.5]

  gate dp - none (control)                     −0.0211 [−0.0297, −0.0111]  −16%      −3.4 [−4.9, −1.6]

  gate rand - none (control)                   −0.0001 [−0.0076, +0.0069]  −0%       −0.0 [−1.1, +1.0]

  gate easy - none (control)                   −0.0099 [−0.0257, +0.0045]  −8%       −1.6 [−4.0, +0.7]

  gate roots - none (control)                  −0.0259 [−0.0341, −0.0165]  −20%      −4.2 [−5.7, −2.3]

  gate mid - none (control)                    −0.0064 [−0.0150, +0.0028]  −5%       −1.0 [−2.3, +0.4]

  gate map - dp (control)                      +0.0004 [−0.0097, +0.0109]  +0%       +0.1 [−1.4, +1.6]

  gate map - rand (control)                    −0.0206 [−0.0287, −0.0114]  −16%      −3.3 [−4.8, −1.7]

  gate map - easy (control)                    −0.0108 [−0.0264, +0.0045]  −8%       −1.7 [−4.2, +0.7]

  gate map - roots (control)                   +0.0052 [−0.0039, +0.0154]  +4%       +0.8 [−0.6, +2.3]

  gate map - mid (control)                     −0.0143 [−0.0235, −0.0043]  −11%      −2.3 [−3.8, −0.6]

  gate map (control) - input map               −0.0183 [−0.0268, −0.0094]  −14%      −3.0 [−4.3, −1.3]

  input map + gate easy - input map            −0.0159 [−0.0227, −0.0090]  −12%      −2.6 [−3.7, −1.3]

  input map + gate map - input map             −0.0172 [−0.0247, −0.0096]  −13%      −2.8 [−4.1, −1.3]

  input map + gate roots - input map           −0.0191 [−0.0263, −0.0119]  −15%      −3.1 [−4.4, −1.7]

  input map + gate mid - input map             −0.0056 [−0.0135, +0.0018]  −4%       −0.9 [−2.0, +0.3]

  input map + easy gate - control + easy gate  −0.0084 [−0.0236, +0.0063]  −6%       −1.4 [−3.6, +0.9]
  ----------------------------------------------------------------------------------------------------

**Table S29.6-6-target-anchored** target rule, α = 6, anchored decision models; control's mean loss 0.0929, seed SD 0.0031

  -------------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]      
  -------------------------------------------  --------------------------  --------  --------------------
  input anc_support_emb - anc_empty            +0.0008 [−0.0050, +0.0073]  +1%       +0.3 [−1.4, +1.9]

  input anc_dp_emb - anc_empty                 −0.0013 [−0.0072, +0.0048]  −1%       −0.4 [−2.0, +1.2]

  input anc_map_emb - anc_empty                −0.0001 [−0.0069, +0.0062]  −0%       −0.0 [−1.8, +1.7]

  input anc_map_dp_emb - anc_empty             +0.0015 [−0.0057, +0.0090]  +2%       +0.5 [−1.5, +2.3]

  edges anc_support_emb - anc_dp_emb           +0.0021 [−0.0030, +0.0074]  +2%       +0.7 [−0.8, +2.1]

  edges anc_map_emb - anc_map_dp_emb           −0.0016 [−0.0082, +0.0053]  −2%       −0.5 [−2.1, +1.3]

  gate map - none (control)                    −0.0148 [−0.0204, −0.0087]  −16%      −4.7 [−6.6, −2.0]

  gate dp - none (control)                     −0.0185 [−0.0241, −0.0125]  −20%      −5.9 [−7.9, −3.0]

  gate rand - none (control)                   −0.0007 [−0.0058, +0.0047]  −1%       −0.2 [−1.6, +1.2]

  gate easy - none (control)                   +0.0414 [+0.0353, +0.0479]  +45%      +13.2 [+7.6, +17.3]

  gate roots - none (control)                  −0.0210 [−0.0264, −0.0150]  −23%      −6.7 [−8.9, −3.4]

  gate mid - none (control)                    −0.0041 [−0.0099, +0.0020]  −4%       −1.3 [−2.9, +0.5]

  gate map - dp (control)                      +0.0037 [−0.0012, +0.0090]  +4%       +1.2 [−0.3, +2.6]

  gate map - rand (control)                    −0.0141 [−0.0182, −0.0097]  −15%      −4.5 [−6.2, −2.3]

  gate map - easy (control)                    −0.0562 [−0.0621, −0.0501]  −61%      −17.9 [−22.9, −10.8]

  gate map - roots (control)                   +0.0063 [+0.0018, +0.0108]  +7%       +2.0 [+0.5, +3.4]

  gate map - mid (control)                     −0.0107 [−0.0158, −0.0058]  −12%      −3.4 [−4.8, −1.4]

  gate map (control) - input map               −0.0147 [−0.0202, −0.0086]  −16%      −4.7 [−6.5, −2.1]

  input map + gate easy - input map            +0.0433 [+0.0378, +0.0484]  +47%      +13.8 [+8.3, +17.7]

  input map + gate map - input map             −0.0170 [−0.0249, −0.0097]  −18%      −5.4 [−8.1, −2.3]

  input map + gate roots - input map           −0.0237 [−0.0316, −0.0164]  −25%      −7.5 [−10.4, −3.9]

  input map + gate mid - input map             −0.0035 [−0.0092, +0.0021]  −4%       −1.1 [−2.7, +0.5]

  input map + easy gate - control + easy gate  +0.0017 [−0.0022, +0.0059]  +2%       +0.6 [−0.6, +1.7]
  -------------------------------------------------------------------------------------------------------

# S29.9 Decision ladder on DBE-KT22: every effect and mean loss

`r28_decision.py dbe_kt22`, `results_r28/decision_dbe_kt22.json`. 942 decision points of 227 test learners (by position: 10: 227; 25: 214; 50: 199; 100: 167; 150: 135). Roots of the gate graph: 15 KCs (25.4%).

*α = 0.* The passed gate on the graph opens 28.3% of the candidates on average (fallback at 0.0% of decision points); 89.7% of the open candidates are roots (roots are 25.1% of all candidates). Roots vs other KCs: judge probability 0.748 vs 0.748; mean distance from 0.65 0.194 vs 0.181; share within 0.05 of 0.65 0.116 vs 0.120; control's mean absolute error against the judge 0.099 vs 0.111.

Anchors (gain rule, α = 0): oracle 0; random choice 0.4643; KC-rate rule 0.4322.

**Table S29.9-0-gain-probe** gain rule, α = 0, probe decision models; control's mean loss 0.3282, seed SD 0.0431

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input expert_emb - empty                     +0.0252 [−0.0433, +0.0982]  +8%       +0.6 [−1.0, +2.3]

  input expert_dp_emb - empty                  +0.0480 [−0.0213, +0.1221]  +15%      +1.1 [−0.5, +2.8]

  edges expert_emb - expert_dp_emb             −0.0228 [−0.0373, −0.0078]  −7%       −0.5 [−0.9, −0.2]

  gate map - none (control)                    +0.0573 [−0.0157, +0.1291]  +17%      +1.3 [−0.4, +3.0]

  gate dp - none (control)                     +0.0858 [+0.0134, +0.1556]  +26%      +2.0 [+0.3, +3.6]

  gate rand - none (control)                   +0.0546 [−0.0120, +0.1285]  +17%      +1.3 [−0.3, +3.0]

  gate easy - none (control)                   +0.1264 [+0.0590, +0.1965]  +39%      +2.9 [+1.4, +4.6]

  gate roots - none (control)                  +0.0583 [−0.0125, +0.1300]  +18%      +1.4 [−0.3, +3.0]

  gate mid - none (control)                    +0.0856 [+0.0107, +0.1602]  +26%      +2.0 [+0.2, +3.7]

  gate map - dp (control)                      −0.0286 [−0.0662, +0.0105]  −9%       −0.7 [−1.6, +0.2]

  gate map - rand (control)                    +0.0027 [−0.0333, +0.0370]  +1%       +0.1 [−0.8, +0.9]

  gate map - easy (control)                    −0.0691 [−0.1031, −0.0388]  −21%      −1.6 [−2.4, −0.9]

  gate map - roots (control)                   −0.0010 [−0.0397, +0.0364]  −0%       −0.0 [−0.9, +0.9]

  gate map - mid (control)                     −0.0283 [−0.0705, +0.0165]  −9%       −0.7 [−1.7, +0.4]

  gate map (control) - input map               +0.0320 [−0.0003, +0.0571]  +10%      +0.7 [−0.0, +1.3]

  input map + gate easy - input map            +0.0874 [+0.0713, +0.1037]  +27%      +2.0 [+1.6, +2.4]

  input map + gate map - input map             −0.0115 [−0.0557, +0.0262]  −3%       −0.3 [−1.3, +0.6]

  input map + gate roots - input map           −0.0104 [−0.0608, +0.0263]  −3%       −0.2 [−1.4, +0.6]

  input map + gate mid - input map             +0.0623 [+0.0470, +0.0769]  +19%      +1.4 [+1.1, +1.8]

  input map + easy gate - control + easy gate  −0.0138 [−0.0326, +0.0057]  −4%       −0.3 [−0.8, +0.1]
  ----------------------------------------------------------------------------------------------------

Anchors (target rule, α = 0): oracle 0; random choice 0.1705; KC-rate rule 0.1271.

**Table S29.9-0-target-probe** target rule, α = 0, probe decision models; control's mean loss 0.1199, seed SD 0.0116

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input expert_emb - empty                     +0.0153 [−0.0029, +0.0358]  +13%      +1.3 [−0.2, +3.0]

  input expert_dp_emb - empty                  +0.0088 [−0.0052, +0.0257]  +7%       +0.8 [−0.4, +2.2]

  edges expert_emb - expert_dp_emb             +0.0064 [−0.0052, +0.0197]  +5%       +0.6 [−0.4, +1.7]

  gate map - none (control)                    +0.0096 [−0.0135, +0.0320]  +8%       +0.8 [−1.1, +2.7]

  gate dp - none (control)                     +0.0102 [−0.0110, +0.0326]  +8%       +0.9 [−0.9, +2.7]

  gate rand - none (control)                   +0.0047 [−0.0095, +0.0220]  +4%       +0.4 [−0.8, +1.9]

  gate easy - none (control)                   +0.0742 [+0.0580, +0.0929]  +62%      +6.4 [+4.5, +8.2]

  gate roots - none (control)                  +0.0068 [−0.0146, +0.0301]  +6%       +0.6 [−1.2, +2.5]

  gate mid - none (control)                    +0.0016 [−0.0176, +0.0226]  +1%       +0.1 [−1.5, +1.8]

  gate map - dp (control)                      −0.0006 [−0.0239, +0.0211]  −0%       −0.1 [−2.1, +1.8]

  gate map - rand (control)                    +0.0049 [−0.0133, +0.0199]  +4%       +0.4 [−1.1, +1.7]

  gate map - easy (control)                    −0.0646 [−0.0843, −0.0475]  −54%      −5.5 [−7.5, −3.8]

  gate map - roots (control)                   +0.0028 [−0.0202, +0.0255]  +2%       +0.2 [−1.6, +2.2]

  gate map - mid (control)                     +0.0079 [−0.0129, +0.0273]  +7%       +0.7 [−1.1, +2.4]

  gate map (control) - input map               −0.0057 [−0.0262, +0.0133]  −5%       −0.5 [−2.2, +1.1]

  input map + gate easy - input map            +0.0594 [+0.0459, +0.0713]  +50%      +5.1 [+3.6, +6.6]

  input map + gate map - input map             −0.0039 [−0.0214, +0.0130]  −3%       −0.3 [−1.8, +1.1]

  input map + gate roots - input map           −0.0104 [−0.0261, +0.0047]  −9%       −0.9 [−2.2, +0.4]

  input map + gate mid - input map             −0.0071 [−0.0236, +0.0092]  −6%       −0.6 [−2.0, +0.7]

  input map + easy gate - control + easy gate  +0.0004 [−0.0077, +0.0093]  +0%       +0.0 [−0.7, +0.8]
  ----------------------------------------------------------------------------------------------------

*α = 1.* The passed gate on the graph opens 28.3% of the candidates on average (fallback at 0.0% of decision points); 89.7% of the open candidates are roots (roots are 25.1% of all candidates). Roots vs other KCs: judge probability 0.748 vs 0.751; mean distance from 0.65 0.194 vs 0.182; share within 0.05 of 0.65 0.116 vs 0.121; control's mean absolute error against the judge 0.099 vs 0.110.

Anchors (gain rule, α = 1): oracle 0; random choice 0.5290; KC-rate rule 0.4855.

**Table S29.9-1-gain-probe** gain rule, α = 1, probe decision models; control's mean loss 0.4026, seed SD 0.0424

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input expert_emb - empty                     +0.0230 [−0.0454, +0.0944]  +6%       +0.5 [−1.1, +2.2]

  input expert_dp_emb - empty                  +0.0486 [−0.0204, +0.1212]  +12%      +1.1 [−0.5, +2.8]

  edges expert_emb - expert_dp_emb             −0.0256 [−0.0395, −0.0098]  −6%       −0.6 [−0.9, −0.2]

  gate map - none (control)                    +0.0486 [−0.0243, +0.1193]  +12%      +1.1 [−0.6, +2.8]

  gate dp - none (control)                     +0.0816 [+0.0092, +0.1512]  +20%      +1.9 [+0.2, +3.6]

  gate rand - none (control)                   +0.0514 [−0.0143, +0.1235]  +13%      +1.2 [−0.3, +2.9]

  gate easy - none (control)                   +0.1187 [+0.0513, +0.1869]  +29%      +2.8 [+1.2, +4.4]

  gate roots - none (control)                  +0.0491 [−0.0220, +0.1212]  +12%      +1.2 [−0.5, +2.8]

  gate mid - none (control)                    +0.0860 [+0.0106, +0.1601]  +21%      +2.0 [+0.2, +3.7]

  gate map - dp (control)                      −0.0330 [−0.0734, +0.0088]  −8%       −0.8 [−1.7, +0.2]

  gate map - rand (control)                    −0.0028 [−0.0406, +0.0323]  −1%       −0.1 [−1.0, +0.8]

  gate map - easy (control)                    −0.0701 [−0.1069, −0.0348]  −17%      −1.7 [−2.5, −0.8]

  gate map - roots (control)                   −0.0005 [−0.0417, +0.0393]  −0%       −0.0 [−1.0, +0.9]

  gate map - mid (control)                     −0.0374 [−0.0828, +0.0093]  −9%       −0.9 [−2.0, +0.2]

  gate map (control) - input map               +0.0256 [−0.0085, +0.0526]  +6%       +0.6 [−0.2, +1.2]

  input map + gate easy - input map            +0.0802 [+0.0682, +0.0924]  +20%      +1.9 [+1.6, +2.2]

  input map + gate map - input map             −0.0251 [−0.0723, +0.0146]  −6%       −0.6 [−1.7, +0.3]

  input map + gate roots - input map           −0.0244 [−0.0791, +0.0143]  −6%       −0.6 [−1.9, +0.3]

  input map + gate mid - input map             +0.0647 [+0.0473, +0.0811]  +16%      +1.5 [+1.1, +1.9]

  input map + easy gate - control + easy gate  −0.0155 [−0.0341, +0.0055]  −4%       −0.4 [−0.8, +0.1]
  ----------------------------------------------------------------------------------------------------

**Table S29.9-1-gain-probe-means** Mean loss by input, gate and seed

  --------------------------------------------
  Input          Gate   Seed 0  Seed 1  Seed 2
  -------------  -----  ------  ------  ------
  empty          none   0.4736  0.3294  0.4048

  empty          map    0.4688  0.4710  0.4138

  empty          dp     0.5033  0.5007  0.4485

  empty          rand   0.4788  0.4363  0.4469

  empty          easy   0.5245  0.5399  0.4994

  empty          roots  0.4702  0.4704  0.4145

  empty          mid    0.5037  0.5178  0.4442

  expert_emb     none   0.4166  0.4321  0.4279

  expert_emb     map    0.3445  0.4175  0.4393

  expert_emb     dp     0.3640  0.4426  0.4630

  expert_emb     rand   0.4519  0.4055  0.4361

  expert_emb     easy   0.5019  0.5045  0.5109

  expert_emb     roots  0.3449  0.4189  0.4396

  expert_emb     mid    0.4760  0.5032  0.4914

  expert_dp_emb  none   0.4622  0.4523  0.4390

  expert_dp_emb  map    0.4471  0.4639  0.4419

  expert_dp_emb  dp     0.4780  0.5010  0.4525

  expert_dp_emb  rand   0.4520  0.4530  0.4588

  expert_dp_emb  easy   0.5008  0.5561  0.4936

  expert_dp_emb  roots  0.4464  0.4642  0.4416

  expert_dp_emb  mid    0.4909  0.5046  0.4629
  --------------------------------------------

**Table S29.9-1-gain-probe-positions** Effects by decision position (means over seeds)

  ----------------------------------------------------------------------------------------
  Effect                                       pos 10   pos 25   pos 50   pos 100  pos 150
  -------------------------------------------  -------  -------  -------  -------  -------
  input expert_emb - empty                     +0.0963  +0.0701  −0.0467  −0.0019  −0.0417

  input expert_dp_emb - empty                  +0.1319  +0.0274  +0.0192  +0.0466  −0.0123

  edges expert_emb - expert_dp_emb             −0.0355  +0.0427  −0.0660  −0.0486  −0.0294

  gate map - none (control)                    +0.0785  +0.0918  +0.0226  +0.0618  −0.0482

  input map + gate easy - input map            +0.0405  +0.0309  +0.0513  +0.1150  +0.2248

  input map + gate map - input map             −0.0672  +0.0005  +0.0304  +0.0182  −0.1304

  input map + gate roots - input map           −0.0650  −0.0009  +0.0325  +0.0167  −0.1281

  input map + gate mid - input map             +0.0316  +0.0264  +0.0823  +0.0815  +0.1341

  input map + easy gate - control + easy gate  +0.0157  −0.0398  −0.0435  −0.0095  +0.0043
  ----------------------------------------------------------------------------------------

Anchors (target rule, α = 1): oracle 0; random choice 0.1717; KC-rate rule 0.1276.

**Table S29.9-1-target-probe** target rule, α = 1, probe decision models; control's mean loss 0.1199, seed SD 0.0117

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input expert_emb - empty                     +0.0149 [−0.0032, +0.0357]  +12%      +1.3 [−0.3, +3.0]

  input expert_dp_emb - empty                  +0.0090 [−0.0052, +0.0263]  +7%       +0.8 [−0.4, +2.2]

  edges expert_emb - expert_dp_emb             +0.0060 [−0.0054, +0.0191]  +5%       +0.5 [−0.5, +1.6]

  gate map - none (control)                    +0.0110 [−0.0125, +0.0337]  +9%       +0.9 [−1.0, +2.8]

  gate dp - none (control)                     +0.0106 [−0.0110, +0.0332]  +9%       +0.9 [−0.9, +2.8]

  gate rand - none (control)                   +0.0051 [−0.0093, +0.0229]  +4%       +0.4 [−0.7, +1.9]

  gate easy - none (control)                   +0.0761 [+0.0599, +0.0948]  +63%      +6.5 [+4.6, +8.3]

  gate roots - none (control)                  +0.0073 [−0.0142, +0.0308]  +6%       +0.6 [−1.1, +2.6]

  gate mid - none (control)                    +0.0015 [−0.0180, +0.0227]  +1%       +0.1 [−1.5, +1.8]

  gate map - dp (control)                      +0.0004 [−0.0234, +0.0225]  +0%       +0.0 [−2.0, +1.9]

  gate map - rand (control)                    +0.0059 [−0.0128, +0.0212]  +5%       +0.5 [−1.1, +1.8]

  gate map - easy (control)                    −0.0651 [−0.0850, −0.0479]  −54%      −5.6 [−7.5, −3.8]

  gate map - roots (control)                   +0.0037 [−0.0196, +0.0264]  +3%       +0.3 [−1.6, +2.3]

  gate map - mid (control)                     +0.0095 [−0.0120, +0.0292]  +8%       +0.8 [−1.0, +2.5]

  gate map (control) - input map               −0.0039 [−0.0249, +0.0154]  −3%       −0.3 [−2.1, +1.3]

  input map + gate easy - input map            +0.0617 [+0.0485, +0.0738]  +51%      +5.3 [+3.8, +6.8]

  input map + gate map - input map             −0.0020 [−0.0201, +0.0155]  −2%       −0.2 [−1.7, +1.3]

  input map + gate roots - input map           −0.0096 [−0.0252, +0.0053]  −8%       −0.8 [−2.2, +0.4]

  input map + gate mid - input map             −0.0070 [−0.0236, +0.0094]  −6%       −0.6 [−2.0, +0.8]

  input map + easy gate - control + easy gate  +0.0005 [−0.0077, +0.0095]  +0%       +0.0 [−0.6, +0.8]
  ----------------------------------------------------------------------------------------------------

**Table S29.9-1-target-probe-means** Mean loss by input, gate and seed

  --------------------------------------------
  Input          Gate   Seed 0  Seed 1  Seed 2
  -------------  -----  ------  ------  ------
  empty          none   0.1008  0.1271  0.1319

  empty          map    0.1105  0.1441  0.1382

  empty          dp     0.1116  0.1418  0.1383

  empty          rand   0.1204  0.1242  0.1305

  empty          easy   0.1870  0.1995  0.2017

  empty          roots  0.1091  0.1416  0.1309

  empty          mid    0.1215  0.1344  0.1083

  expert_emb     none   0.1255  0.1314  0.1477

  expert_emb     map    0.1176  0.1343  0.1466

  expert_emb     dp     0.1165  0.1378  0.1343

  expert_emb     rand   0.1238  0.1271  0.1404

  expert_emb     easy   0.1956  0.1930  0.2011

  expert_emb     roots  0.1144  0.1341  0.1273

  expert_emb     mid    0.1172  0.1398  0.1265

  expert_dp_emb  none   0.1283  0.1287  0.1297

  expert_dp_emb  map    0.1183  0.1465  0.1504

  expert_dp_emb  dp     0.1231  0.1282  0.1392

  expert_dp_emb  rand   0.1269  0.1315  0.1364

  expert_dp_emb  easy   0.1882  0.1796  0.2044

  expert_dp_emb  roots  0.1152  0.1450  0.1379

  expert_dp_emb  mid    0.1141  0.1371  0.1146
  --------------------------------------------

**Table S29.9-1-target-probe-positions** Effects by decision position (means over seeds)

  ----------------------------------------------------------------------------------------
  Effect                                       pos 10   pos 25   pos 50   pos 100  pos 150
  -------------------------------------------  -------  -------  -------  -------  -------
  input expert_emb - empty                     +0.0462  −0.0031  +0.0117  +0.0083  +0.0040

  input expert_dp_emb - empty                  +0.0059  +0.0050  +0.0288  +0.0065  −0.0055

  edges expert_emb - expert_dp_emb             +0.0403  −0.0081  −0.0170  +0.0018  +0.0095

  gate map - none (control)                    +0.0299  +0.0023  +0.0127  −0.0051  +0.0103

  input map + gate easy - input map            +0.0615  +0.0906  +0.0769  +0.0216  +0.0432

  input map + gate map - input map             +0.0082  −0.0104  −0.0008  −0.0032  −0.0064

  input map + gate roots - input map           −0.0163  −0.0122  −0.0031  −0.0070  −0.0070

  input map + gate mid - input map             −0.0034  −0.0051  −0.0010  −0.0096  −0.0221

  input map + easy gate - control + easy gate  −0.0009  +0.0081  +0.0065  −0.0088  −0.0068
  ----------------------------------------------------------------------------------------

*α = 6.* The passed gate on the graph opens 28.3% of the candidates on average (fallback at 0.0% of decision points); 89.7% of the open candidates are roots (roots are 25.1% of all candidates). Roots vs other KCs: judge probability 0.748 vs 0.759; mean distance from 0.65 0.194 vs 0.185; share within 0.05 of 0.65 0.116 vs 0.120; control's mean absolute error against the judge 0.099 vs 0.112.

Anchors (gain rule, α = 6): oracle 0; random choice 0.8255; KC-rate rule 0.7335.

**Table S29.9-6-gain-probe** gain rule, α = 6, probe decision models; control's mean loss 0.7432, seed SD 0.0410

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input expert_emb - empty                     +0.0133 [−0.0521, +0.0783]  +2%       +0.3 [−1.3, +1.9]

  input expert_dp_emb - empty                  +0.0501 [−0.0155, +0.1144]  +7%       +1.2 [−0.4, +2.8]

  edges expert_emb - expert_dp_emb             −0.0368 [−0.0593, −0.0103]  −5%       −0.9 [−1.4, −0.2]

  gate map - none (control)                    +0.0109 [−0.0647, +0.0792]  +1%       +0.3 [−1.6, +1.9]

  gate dp - none (control)                     +0.0608 [−0.0120, +0.1286]  +8%       +1.5 [−0.3, +3.1]

  gate rand - none (control)                   +0.0366 [−0.0245, +0.1004]  +5%       +0.9 [−0.6, +2.5]

  gate easy - none (control)                   +0.0838 [+0.0104, +0.1560]  +11%      +2.0 [+0.2, +3.8]

  gate roots - none (control)                  +0.0074 [−0.0648, +0.0811]  +1%       +0.2 [−1.6, +1.9]

  gate mid - none (control)                    +0.0852 [+0.0062, +0.1547]  +11%      +2.1 [+0.2, +3.8]

  gate map - dp (control)                      −0.0499 [−0.1033, +0.0035]  −7%       −1.2 [−2.5, +0.1]

  gate map - rand (control)                    −0.0256 [−0.0714, +0.0128]  −3%       −0.6 [−1.7, +0.3]

  gate map - easy (control)                    −0.0729 [−0.1283, −0.0147]  −10%      −1.8 [−3.1, −0.4]

  gate map - roots (control)                   +0.0036 [−0.0499, +0.0534]  +0%       +0.1 [−1.2, +1.3]

  gate map - mid (control)                     −0.0743 [−0.1326, −0.0163]  −10%      −1.8 [−3.2, −0.4]

  gate map (control) - input map               −0.0023 [−0.0480, +0.0383]  −0%       −0.1 [−1.2, +0.9]

  input map + gate easy - input map            +0.0487 [+0.0095, +0.0848]  +7%       +1.2 [+0.2, +2.1]

  input map + gate map - input map             −0.0841 [−0.1465, −0.0285]  −11%      −2.1 [−3.5, −0.7]

  input map + gate roots - input map           −0.0874 [−0.1546, −0.0341]  −12%      −2.1 [−3.7, −0.8]

  input map + gate mid - input map             +0.0721 [+0.0363, +0.1041]  +10%      +1.8 [+0.9, +2.6]

  input map + easy gate - control + easy gate  −0.0218 [−0.0697, +0.0315]  −3%       −0.5 [−1.7, +0.8]
  ----------------------------------------------------------------------------------------------------

Anchors (target rule, α = 6): oracle 0; random choice 0.1739; KC-rate rule 0.1274.

**Table S29.9-6-target-probe** target rule, α = 6, probe decision models; control's mean loss 0.1219, seed SD 0.0125

  ----------------------------------------------------------------------------------------------------
  Effect                                       Absolute [95%]              Relative  Seed SDs [95%]   
  -------------------------------------------  --------------------------  --------  -----------------
  input expert_emb - empty                     +0.0149 [−0.0040, +0.0364]  +12%      +1.2 [−0.3, +2.9]

  input expert_dp_emb - empty                  +0.0086 [−0.0066, +0.0271]  +7%       +0.7 [−0.5, +2.2]

  edges expert_emb - expert_dp_emb             +0.0063 [−0.0060, +0.0198]  +5%       +0.5 [−0.5, +1.5]

  gate map - none (control)                    +0.0136 [−0.0096, +0.0369]  +11%      +1.1 [−0.8, +2.9]

  gate dp - none (control)                     +0.0090 [−0.0134, +0.0326]  +7%       +0.7 [−1.0, +2.6]

  gate rand - none (control)                   +0.0057 [−0.0095, +0.0244]  +5%       +0.5 [−0.7, +1.9]

  gate easy - none (control)                   +0.0783 [+0.0613, +0.0977]  +64%      +6.3 [+4.4, +8.1]

  gate roots - none (control)                  +0.0047 [−0.0177, +0.0290]  +4%       +0.4 [−1.3, +2.2]

  gate mid - none (control)                    +0.0002 [−0.0202, +0.0229]  +0%       +0.0 [−1.6, +1.7]

  gate map - dp (control)                      +0.0046 [−0.0190, +0.0266]  +4%       +0.4 [−1.5, +2.1]

  gate map - rand (control)                    +0.0079 [−0.0105, +0.0235]  +7%       +0.6 [−0.8, +1.9]

  gate map - easy (control)                    −0.0647 [−0.0842, −0.0476]  −53%      −5.2 [−7.0, −3.6]

  gate map - roots (control)                   +0.0090 [−0.0144, +0.0316]  +7%       +0.7 [−1.1, +2.5]

  gate map - mid (control)                     +0.0135 [−0.0080, +0.0335]  +11%      +1.1 [−0.6, +2.7]

  gate map (control) - input map               −0.0013 [−0.0223, +0.0185]  −1%       −0.1 [−1.7, +1.4]

  input map + gate easy - input map            +0.0638 [+0.0503, +0.0765]  +52%      +5.1 [+3.7, +6.6]

  input map + gate map - input map             +0.0011 [−0.0172, +0.0201]  +1%       +0.1 [−1.4, +1.6]

  input map + gate roots - input map           −0.0122 [−0.0279, +0.0030]  −10%      −1.0 [−2.3, +0.2]

  input map + gate mid - input map             −0.0072 [−0.0239, +0.0100]  −6%       −0.6 [−1.9, +0.8]

  input map + easy gate - control + easy gate  +0.0004 [−0.0080, +0.0098]  +0%       +0.0 [−0.6, +0.8]
  ----------------------------------------------------------------------------------------------------

# S29.7 Independent recomputation of the easy-gate cell

`r28_check_cell.py`: training proportions correct, passed states, the map gate's open sets and the easy sets recomputed from the parquet file, with only the PA-PFA judge shared with `r27_decision.py`. Largest absolute difference from the decision analysis over every input, seed, gate (none, easy) and α: 0.0e+00. Overlap of each input's top gain-rule candidates with the easy set (seed 0): empty 0.139, support_emb 0.147, dp_emb 0.152, map_emb 0.146, map_dp_emb 0.135.

**Table S29.7** Gain-rule shortfall, α = 1, recomputed

  ---------------------------------
  Input | seed   No gate  Easy gate
  -------------  -------  ---------
  empty|0        0.1494   0.1455

  empty|1        0.1555   0.1559

  empty|2        0.1480   0.1595

  support_emb|0  0.1440   0.1482

  support_emb|1  0.1340   0.1451

  support_emb|2  0.1491   0.1576

  dp_emb|0       0.1506   0.1323

  dp_emb|1       0.1522   0.1541

  dp_emb|2       0.1404   0.1430

  map_emb|0      0.1371   0.1115

  map_emb|1      0.1403   0.0984

  map_emb|2      0.1439   0.1169

  map_dp_emb|0   0.1472   0.1449

  map_dp_emb|1   0.1490   0.1422

  map_dp_emb|2   0.1531   0.1624
  ---------------------------------

# S29.10 Runs of this version

73 run files (72 new training runs and 1 reproduction of an archived run, matching its test AUC to the last digit), listed in `results_r28/run_list_r28.csv`.

