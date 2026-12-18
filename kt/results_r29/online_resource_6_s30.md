# S30.0 Index of the claims supported by Section S30

| Claim (article) | Table | Script | Result file |
|---|---|---|---|
| Anchored decision models split into seed regimes (Section 6.4, Fig. 5a) | S30.1 | `r29_decision.py` | `results_r29/decision_junyi_r29.json` (anchored_diagnostics) |
| Decision ladder under four judges, learner-independent policies, share of V_J explained by KC (Table 6) | S30.2 | `r29_decision.py` | `results_r29/decision_junyi_r29.json` |
| Calibrated learning-level control: statistics (Section 4.4, Table 5) | S30.3 | `r29_bktcal.py` | `results_r29/bktcal.json` |
| Calibrated learning-level control: edge terms and paired changes (Table 5, Fig. 3) | S30.4 | `r29_analyse.py` | `results_r29/controls_r29.json` |
| Neural judge trained on learners disjoint from the decision models (Section 4.5) | S30.5 | `r29_judge_train.py` | `runs_r29/judge/` |

# S30.1 Seed regimes of the anchored decision models

`r29_decision.py`. For each of the 36 anchored decision models on Junyi (25%, subsample 0): first-attempt AUC; mean absolute residual logit relative to the PFA reference's mean absolute logit at the candidates; share of the 1,190 decision points at which its gain-rule choice equals the reference's; gain-rule shortfall under PA-PFA (α = 1) and under the neural judge. Spearman correlation over the 36 models between agreement and shortfall at α = 1: −0.88; between residual ratio and shortfall: +0.54.

**Table S30.1** Anchored decision models

  ----------------------------------------------------------------------------------------------------------------
  Input            Seed  AUC, first  Residual ratio  Agreement with reference  Shortfall, α = 1  Shortfall, neural
  ---------------  ----  ----------  --------------  ------------------------  ----------------  -----------------
  anc_empty        0     0.8027      0.202           0.445                     0.1240            0.3065

  anc_empty        1     0.8025      0.342           0.132                     0.1153            0.2688

  anc_empty        2     0.8029      0.191           0.697                     0.0679            0.2125

  anc_empty        3     0.8030      0.301           0.268                     0.1361            0.2450

  anc_empty        4     0.8027      0.344           0.689                     0.0895            0.2330

  anc_empty        5     0.8040      0.379           0.480                     0.0896            0.1569

  anc_empty        6     0.8051      0.331           0.229                     0.1333            0.2086

  anc_empty        7     0.8024      0.201           0.687                     0.0888            0.2318

  anc_empty        8     0.8040      0.262           0.731                     0.0911            0.2371

  anc_empty        9     0.8031      0.220           0.743                     0.0836            0.2247

  anc_support_emb  0     0.8042      0.310           0.290                     0.1310            0.2758

  anc_support_emb  1     0.8039      0.205           0.736                     0.0760            0.2236

  anc_support_emb  2     0.8033      0.342           0.343                     0.0979            0.2339

  anc_dp_emb       0     0.8036      0.218           0.430                     0.1229            0.3042

  anc_dp_emb       1     0.8033      0.382           0.224                     0.1088            0.2018

  anc_dp_emb       2     0.8029      0.185           0.713                     0.0710            0.2083

  anc_map_emb      0     0.8046      0.310           0.399                     0.1220            0.2593

  anc_map_emb      1     0.8035      0.198           0.550                     0.1017            0.2685

  anc_map_emb      2     0.8031      0.199           0.703                     0.0654            0.2069

  anc_map_emb      3     0.8038      0.398           0.377                     0.1140            0.2281

  anc_map_emb      4     0.8035      0.426           0.262                     0.1242            0.2231

  anc_map_emb      5     0.8030      0.446           0.173                     0.1327            0.1216

  anc_map_emb      6     0.8044      0.441           0.063                     0.1479            0.2132

  anc_map_emb      7     0.8035      0.235           0.660                     0.0752            0.1972

  anc_map_emb      8     0.8045      0.314           0.508                     0.1034            0.2534

  anc_map_emb      9     0.8036      0.263           0.592                     0.0996            0.2498

  anc_map_dp_emb   0     0.8030      0.289           0.671                     0.0762            0.2158

  anc_map_dp_emb   1     0.8034      0.178           0.705                     0.0750            0.2156

  anc_map_dp_emb   2     0.8028      0.362           0.371                     0.1046            0.2507

  anc_map_dp_emb   3     0.8022      0.390           0.466                     0.0925            0.2130

  anc_map_dp_emb   4     0.8026      0.401           0.630                     0.0894            0.2238

  anc_map_dp_emb   5     0.8036      0.424           0.433                     0.0978            0.1526

  anc_map_dp_emb   6     0.8045      0.397           0.529                     0.0936            0.2162

  anc_map_dp_emb   7     0.8021      0.220           0.674                     0.0796            0.2056

  anc_map_dp_emb   8     0.8039      0.307           0.502                     0.0989            0.2315

  anc_map_dp_emb   9     0.8036      0.227           0.744                     0.0733            0.2036
  ----------------------------------------------------------------------------------------------------------------

Regimes under PA-PFA α = 0 (gain rule; threshold = median shortfall 0.0865): models below the threshold by input {'anc_empty': 6, 'anc_support_emb': 2, 'anc_dp_emb': 1, 'anc_map_emb': 2, 'anc_map_dp_emb': 7}.

Regimes under PA-PFA α = 1 (gain rule; threshold = median shortfall 0.0979): models below the threshold by input {'anc_empty': 6, 'anc_support_emb': 1, 'anc_dp_emb': 1, 'anc_map_emb': 2, 'anc_map_dp_emb': 8}.

Regimes under PA-PFA α = 6 (gain rule; threshold = median shortfall 0.1396): models below the threshold by input {'anc_empty': 6, 'anc_support_emb': 1, 'anc_dp_emb': 1, 'anc_map_emb': 3, 'anc_map_dp_emb': 7}.

Regimes under neural judge (gain rule; threshold = median shortfall 0.2237): models below the threshold by input {'anc_empty': 3, 'anc_support_emb': 1, 'anc_dp_emb': 2, 'anc_map_emb': 5, 'anc_map_dp_emb': 7}.

# S30.2 Decision ladder on Junyi under four judges: every effect, anchors and seed SDs

`r29_decision.py`. 1,190 decision points of 400 test learners; all unattempted KCs as candidates. Effects: mean [95% interval], relative to the control, in seed SDs [95% interval with the seed SD drawn from its χ² distribution].

## PA-PFA α = 0

Share of the variance of V_J over learner–candidate pairs explained by KC fixed effects: 0.958.

*gain rule, anchors:* random 0.1606; KC-rate rule 0.1967; KC-rate rule within the roots gate 0.1332; easiest KC 0.1317; largest γ 0.1427; PFA reference: none 0.0788, easy 0.0049, roots 0.1311, map 0.1253.

*probe:* control loss 0.1401; seed SD 0.0060 [0.0042, 0.0105], 10 df; slope of loss on first-attempt AUC across models -1.75, across input means -2.14.

**Table S30.2-papfa_0-gain-probe**

  -----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs          
  -------------------------------------------  --------------------------  --------  ------------------
  input support_emb - empty                    −0.0127 [−0.0235, −0.0029]  -9%       −2.1 [−4.3, −0.5]

  input dp_emb - empty                         −0.0049 [−0.0132, +0.0025]  -4%       −0.8 [−2.3, +0.4]

  input map_emb - empty                        −0.0096 [−0.0154, −0.0043]  -7%       −1.6 [−2.9, −0.6]

  input map_dp_emb - empty                     −0.0024 [−0.0082, +0.0026]  -2%       −0.4 [−1.4, +0.4]

  edges support_emb - dp_emb                   −0.0078 [−0.0184, +0.0035]  -6%       −1.3 [−3.2, +0.5]

  edges map_emb - map_dp_emb                   −0.0072 [−0.0107, −0.0035]  -5%       −1.2 [−2.1, −0.5]

  gate map - none (control)                    +0.0220 [+0.0129, +0.0310]  +16%      +3.7 [+1.7, +6.0]

  gate dp - none (control)                     +0.0220 [+0.0136, +0.0313]  +16%      +3.7 [+1.7, +6.0]

  gate rand - none (control)                   +0.0016 [−0.0045, +0.0075]  +1%       +0.3 [−0.8, +1.3]

  gate easy - none (control)                   +0.0062 [−0.0038, +0.0147]  +4%       +1.0 [−0.6, +2.6]

  gate roots - none (control)                  +0.0235 [+0.0143, +0.0329]  +17%      +3.9 [+1.9, +6.2]

  gate mid - none (control)                    +0.0012 [−0.0049, +0.0064]  +1%       +0.2 [−0.8, +1.2]

  gate map - roots (control)                   −0.0015 [−0.0125, +0.0095]  -1%       −0.3 [−2.2, +1.6]

  input map + easy gate - control + easy gate  −0.0426 [−0.0537, −0.0318]  -30%      −7.1 [−10.8, −3.8]
  -----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.0928; seed SD 0.0198 [0.0159, 0.0264], 31 df; slope of loss on first-attempt AUC across models +9.45, across input means +15.19.

**Table S30.2-papfa_0-gain-anchored**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            −0.0006 [−0.0254, +0.0248]  -1%       −0.0 [−1.3, +1.3]

  input anc_dp_emb - anc_empty                 −0.0016 [−0.0271, +0.0211]  -2%       −0.1 [−1.4, +1.1]

  input anc_map_emb - anc_empty                +0.0070 [−0.0114, +0.0263]  +8%       +0.4 [−0.6, +1.3]

  input anc_map_dp_emb - anc_empty             −0.0125 [−0.0257, +0.0005]  -13%      −0.6 [−1.4, +0.0]

  edges anc_support_emb - anc_dp_emb           +0.0011 [−0.0299, +0.0329]  +1%       +0.1 [−1.5, +1.7]

  edges anc_map_emb - anc_map_dp_emb           +0.0195 [+0.0033, +0.0345]  +21%      +1.0 [+0.2, +1.8]

  gate map - none (control)                    +0.0290 [+0.0165, +0.0417]  +31%      +1.5 [+0.8, +2.3]

  gate easy - none (control)                   −0.0565 [−0.0757, −0.0351]  -61%      −2.9 [−4.1, −1.7]

  gate roots - none (control)                  +0.0324 [+0.0192, +0.0451]  +35%      +1.6 [+0.9, +2.5]

  gate map - roots (control)                   −0.0034 [−0.0091, +0.0023]  -4%       −0.2 [−0.5, +0.1]

  input map + easy gate - control + easy gate  +0.0144 [−0.0122, +0.0412]  +16%      +0.7 [−0.6, +2.2]
  ----------------------------------------------------------------------------------------------------

*target rule, anchors:* random 0.1506; KC-rate rule 0.0788; KC-rate rule within the roots gate 0.2212; easiest KC 0.0808; largest γ 0.4435; PFA reference: none 0.0900, easy 0.1271, roots 0.0858, map 0.0838.

*probe:* control loss 0.1289; seed SD 0.0063 [0.0044, 0.0110], 10 df; slope of loss on first-attempt AUC across models -1.20, across input means -0.40.

**Table S30.2-papfa_0-target-probe**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0013 [−0.0090, +0.0075]  -1%       −0.2 [−1.5, +1.2]

  input dp_emb - empty                         +0.0014 [−0.0106, +0.0136]  +1%       +0.2 [−1.7, +2.1]

  input map_emb - empty                        −0.0016 [−0.0088, +0.0058]  -1%       −0.3 [−1.5, +0.9]

  input map_dp_emb - empty                     +0.0069 [−0.0032, +0.0176]  +5%       +1.1 [−0.5, +3.0]

  edges support_emb - dp_emb                   −0.0027 [−0.0146, +0.0084]  -2%       −0.4 [−2.4, +1.3]

  edges map_emb - map_dp_emb                   −0.0085 [−0.0191, +0.0004]  -7%       −1.4 [−3.2, +0.1]

  gate map - none (control)                    −0.0246 [−0.0337, −0.0146]  -19%      −3.9 [−6.4, −1.8]

  gate dp - none (control)                     −0.0202 [−0.0297, −0.0101]  -16%      −3.2 [−5.4, −1.4]

  gate rand - none (control)                   −0.0014 [−0.0085, +0.0060]  -1%       −0.2 [−1.4, +0.9]

  gate easy - none (control)                   −0.0093 [−0.0248, +0.0066]  -7%       −1.5 [−4.1, +1.1]

  gate roots - none (control)                  −0.0250 [−0.0336, −0.0157]  -19%      −4.0 [−6.3, −2.0]

  gate mid - none (control)                    −0.0058 [−0.0146, +0.0027]  -5%       −0.9 [−2.5, +0.4]

  gate map - roots (control)                   +0.0004 [−0.0091, +0.0095]  +0%       +0.1 [−1.5, +1.5]

  input map + easy gate - control + easy gate  −0.0083 [−0.0229, +0.0057]  -6%       −1.3 [−3.9, +0.9]
  ----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.0933; seed SD 0.0037 [0.0030, 0.0049], 31 df; slope of loss on first-attempt AUC across models +0.06, across input means +0.45.

**Table S30.2-papfa_0-target-anchored**

  -----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs          
  -------------------------------------------  --------------------------  --------  ------------------
  input anc_support_emb - anc_empty            −0.0004 [−0.0046, +0.0044]  -0%       −0.1 [−1.2, +1.3]

  input anc_dp_emb - anc_empty                 −0.0023 [−0.0071, +0.0026]  -3%       −0.6 [−1.9, +0.7]

  input anc_map_emb - anc_empty                −0.0009 [−0.0052, +0.0034]  -1%       −0.2 [−1.4, +0.9]

  input anc_map_dp_emb - anc_empty             −0.0006 [−0.0045, +0.0033]  -1%       −0.2 [−1.2, +0.9]

  edges anc_support_emb - anc_dp_emb           +0.0020 [−0.0032, +0.0073]  +2%       +0.5 [−0.9, +2.1]

  edges anc_map_emb - anc_map_dp_emb           −0.0003 [−0.0045, +0.0040]  -0%       −0.1 [−1.3, +1.1]

  gate map - none (control)                    −0.0239 [−0.0291, −0.0191]  -26%      −6.5 [−8.8, −4.4]

  gate easy - none (control)                   +0.0325 [+0.0237, +0.0403]  +35%      +8.8 [+5.9, +12.0]

  gate roots - none (control)                  −0.0240 [−0.0292, −0.0192]  -26%      −6.5 [−8.8, −4.5]

  gate map - roots (control)                   +0.0001 [−0.0058, +0.0059]  +0%       +0.0 [−1.5, +1.6]

  input map + easy gate - control + easy gate  −0.0004 [−0.0122, +0.0115]  -0%       −0.1 [−3.3, +3.0]
  -----------------------------------------------------------------------------------------------------

## PA-PFA α = 1

Share of the variance of V_J over learner–candidate pairs explained by KC fixed effects: 0.957.

*gain rule, anchors:* random 0.1675; KC-rate rule 0.1959; KC-rate rule within the roots gate 0.1331; easiest KC 0.1327; largest γ 0.1508; PFA reference: none 0.0867, easy 0.0041, roots 0.1341, map 0.1279.

*probe:* control loss 0.1510; seed SD 0.0052 [0.0037, 0.0092], 10 df; slope of loss on first-attempt AUC across models -1.41, across input means -1.69.

**Table S30.2-papfa_1-gain-probe**

  -----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs          
  -------------------------------------------  --------------------------  --------  ------------------
  input support_emb - empty                    −0.0086 [−0.0174, −0.0009]  -6%       −1.6 [−3.6, −0.2]

  input dp_emb - empty                         −0.0032 [−0.0108, +0.0033]  -2%       −0.6 [−2.1, +0.6]

  input map_emb - empty                        −0.0105 [−0.0159, −0.0053]  -7%       −2.0 [−3.3, −0.8]

  input map_dp_emb - empty                     −0.0012 [−0.0061, +0.0034]  -1%       −0.2 [−1.2, +0.6]

  edges support_emb - dp_emb                   −0.0054 [−0.0143, +0.0043]  -4%       −1.0 [−2.9, +0.8]

  edges map_emb - map_dp_emb                   −0.0093 [−0.0139, −0.0048]  -6%       −1.8 [−3.1, −0.7]

  gate map - none (control)                    +0.0127 [+0.0053, +0.0203]  +8%       +2.4 [+0.9, +4.4]

  gate dp - none (control)                     +0.0131 [+0.0060, +0.0210]  +9%       +2.5 [+1.0, +4.4]

  gate rand - none (control)                   −0.0008 [−0.0053, +0.0036]  -1%       −0.1 [−1.0, +0.7]

  gate easy - none (control)                   +0.0027 [−0.0058, +0.0102]  +2%       +0.5 [−1.1, +2.1]

  gate roots - none (control)                  +0.0140 [+0.0065, +0.0219]  +9%       +2.7 [+1.0, +4.6]

  gate mid - none (control)                    −0.0019 [−0.0064, +0.0019]  -1%       −0.4 [−1.3, +0.4]

  gate map - roots (control)                   −0.0013 [−0.0107, +0.0081]  -1%       −0.2 [−2.1, +1.6]

  input map + easy gate - control + easy gate  −0.0447 [−0.0561, −0.0339]  -30%      −8.5 [−12.8, −4.6]
  -----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.1019; seed SD 0.0218 [0.0175, 0.0290], 31 df; slope of loss on first-attempt AUC across models +10.38, across input means +15.94.

**Table S30.2-papfa_1-gain-anchored**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            −0.0003 [−0.0280, +0.0275]  -0%       −0.0 [−1.3, +1.3]

  input anc_dp_emb - anc_empty                 −0.0010 [−0.0297, +0.0248]  -1%       −0.0 [−1.4, +1.2]

  input anc_map_emb - anc_empty                +0.0067 [−0.0134, +0.0278]  +7%       +0.3 [−0.6, +1.3]

  input anc_map_dp_emb - anc_empty             −0.0138 [−0.0289, +0.0008]  -14%      −0.6 [−1.4, +0.0]

  edges anc_support_emb - anc_dp_emb           +0.0007 [−0.0340, +0.0367]  +1%       +0.0 [−1.6, +1.7]

  edges anc_map_emb - anc_map_dp_emb           +0.0205 [+0.0031, +0.0364]  +20%      +0.9 [+0.1, +1.8]

  gate map - none (control)                    +0.0225 [+0.0082, +0.0369]  +22%      +1.0 [+0.3, +1.8]

  gate easy - none (control)                   −0.0660 [−0.0865, −0.0442]  -65%      −3.0 [−4.3, −1.9]

  gate roots - none (control)                  +0.0261 [+0.0109, +0.0403]  +26%      +1.2 [+0.5, +2.0]

  gate map - roots (control)                   −0.0036 [−0.0092, +0.0021]  -4%       −0.2 [−0.4, +0.1]

  input map + easy gate - control + easy gate  +0.0153 [−0.0121, +0.0429]  +15%      +0.7 [−0.6, +2.0]
  ----------------------------------------------------------------------------------------------------

*target rule, anchors:* random 0.1507; KC-rate rule 0.0794; KC-rate rule within the roots gate 0.2212; easiest KC 0.0808; largest γ 0.4433; PFA reference: none 0.0900, easy 0.1270, roots 0.0858, map 0.0830.

*probe:* control loss 0.1290; seed SD 0.0063 [0.0044, 0.0110], 10 df; slope of loss on first-attempt AUC across models -1.20, across input means -0.41.

**Table S30.2-papfa_1-target-probe**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0013 [−0.0089, +0.0074]  -1%       −0.2 [−1.5, +1.2]

  input dp_emb - empty                         +0.0014 [−0.0105, +0.0136]  +1%       +0.2 [−1.7, +2.1]

  input map_emb - empty                        −0.0018 [−0.0089, +0.0054]  -1%       −0.3 [−1.5, +0.9]

  input map_dp_emb - empty                     +0.0069 [−0.0030, +0.0175]  +5%       +1.1 [−0.4, +3.0]

  edges support_emb - dp_emb                   −0.0027 [−0.0146, +0.0084]  -2%       −0.4 [−2.4, +1.4]

  edges map_emb - map_dp_emb                   −0.0087 [−0.0192, +0.0002]  -7%       −1.4 [−3.3, +0.0]

  gate map - none (control)                    −0.0244 [−0.0336, −0.0145]  -19%      −3.9 [−6.4, −1.8]

  gate dp - none (control)                     −0.0202 [−0.0297, −0.0103]  -16%      −3.2 [−5.4, −1.4]

  gate rand - none (control)                   −0.0013 [−0.0085, +0.0059]  -1%       −0.2 [−1.4, +0.9]

  gate easy - none (control)                   −0.0093 [−0.0247, +0.0066]  -7%       −1.5 [−4.1, +1.1]

  gate roots - none (control)                  −0.0250 [−0.0336, −0.0158]  -19%      −4.0 [−6.3, −2.0]

  gate mid - none (control)                    −0.0059 [−0.0146, +0.0026]  -5%       −0.9 [−2.5, +0.4]

  gate map - roots (control)                   +0.0006 [−0.0089, +0.0098]  +0%       +0.1 [−1.5, +1.6]

  input map + easy gate - control + easy gate  −0.0083 [−0.0229, +0.0057]  -6%       −1.3 [−3.9, +0.9]
  ----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.0933; seed SD 0.0037 [0.0030, 0.0049], 31 df; slope of loss on first-attempt AUC across models +0.04, across input means +0.36.

**Table S30.2-papfa_1-target-anchored**

  -----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs          
  -------------------------------------------  --------------------------  --------  ------------------
  input anc_support_emb - anc_empty            −0.0004 [−0.0046, +0.0044]  -0%       −0.1 [−1.3, +1.2]

  input anc_dp_emb - anc_empty                 −0.0023 [−0.0070, +0.0025]  -2%       −0.6 [−1.9, +0.7]

  input anc_map_emb - anc_empty                −0.0010 [−0.0053, +0.0033]  -1%       −0.3 [−1.5, +0.9]

  input anc_map_dp_emb - anc_empty             −0.0006 [−0.0045, +0.0033]  -1%       −0.2 [−1.2, +0.9]

  edges anc_support_emb - anc_dp_emb           +0.0019 [−0.0032, +0.0072]  +2%       +0.5 [−0.9, +2.0]

  edges anc_map_emb - anc_map_dp_emb           −0.0003 [−0.0046, +0.0039]  -0%       −0.1 [−1.3, +1.1]

  gate map - none (control)                    −0.0239 [−0.0290, −0.0191]  -26%      −6.5 [−8.8, −4.5]

  gate easy - none (control)                   +0.0324 [+0.0236, +0.0402]  +35%      +8.8 [+5.8, +12.0]

  gate roots - none (control)                  −0.0240 [−0.0292, −0.0192]  -26%      −6.5 [−8.8, −4.5]

  gate map - roots (control)                   +0.0002 [−0.0056, +0.0059]  +0%       +0.1 [−1.5, +1.6]

  input map + easy gate - control + easy gate  −0.0004 [−0.0122, +0.0115]  -0%       −0.1 [−3.3, +3.0]
  -----------------------------------------------------------------------------------------------------

## PA-PFA α = 6

Share of the variance of V_J over learner–candidate pairs explained by KC fixed effects: 0.980.

*gain rule, anchors:* random 0.2032; KC-rate rule 0.1925; KC-rate rule within the roots gate 0.1337; easiest KC 0.1392; largest γ 0.1936; PFA reference: none 0.1277, easy 0.0018, roots 0.1505, map 0.1482.

*probe:* control loss 0.2085; seed SD 0.0067 [0.0047, 0.0118], 10 df; slope of loss on first-attempt AUC across models +0.32, across input means +0.56.

**Table S30.2-papfa_6-gain-probe**

  -----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs          
  -------------------------------------------  --------------------------  --------  ------------------
  input support_emb - empty                    +0.0129 [+0.0061, +0.0188]  +6%       +1.9 [+0.7, +3.4]

  input dp_emb - empty                         +0.0057 [−0.0030, +0.0128]  +3%       +0.8 [−0.4, +2.1]

  input map_emb - empty                        −0.0157 [−0.0265, −0.0064]  -8%       −2.3 [−4.4, −0.8]

  input map_dp_emb - empty                     +0.0055 [−0.0011, +0.0126]  +3%       +0.8 [−0.1, +2.0]

  edges support_emb - dp_emb                   +0.0072 [−0.0011, +0.0162]  +3%       +1.1 [−0.2, +2.5]

  edges map_emb - map_dp_emb                   −0.0211 [−0.0332, −0.0106]  -10%      −3.2 [−5.7, −1.3]

  gate map - none (control)                    −0.0347 [−0.0387, −0.0302]  -17%      −5.2 [−7.5, −2.9]

  gate dp - none (control)                     −0.0334 [−0.0376, −0.0291]  -16%      −5.0 [−7.2, −2.8]

  gate rand - none (control)                   −0.0140 [−0.0198, −0.0076]  -7%       −2.1 [−3.4, −0.9]

  gate easy - none (control)                   −0.0159 [−0.0312, +0.0008]  -8%       −2.4 [−5.1, +0.1]

  gate roots - none (control)                  −0.0357 [−0.0396, −0.0317]  -17%      −5.3 [−7.7, −2.9]

  gate mid - none (control)                    −0.0193 [−0.0360, −0.0021]  -9%       −2.9 [−5.9, −0.3]

  gate map - roots (control)                   +0.0010 [−0.0012, +0.0031]  +0%       +0.2 [−0.2, +0.5]

  input map + easy gate - control + easy gate  −0.0551 [−0.0768, −0.0343]  -26%      −8.2 [−13.3, −4.0]
  -----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.1490; seed SD 0.0332 [0.0266, 0.0442], 31 df; slope of loss on first-attempt AUC across models +14.80, across input means +19.25.

**Table S30.2-papfa_6-gain-anchored**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            +0.0012 [−0.0422, +0.0416]  +1%       +0.0 [−1.3, +1.3]

  input anc_dp_emb - anc_empty                 +0.0026 [−0.0417, +0.0470]  +2%       +0.1 [−1.3, +1.4]

  input anc_map_emb - anc_empty                +0.0054 [−0.0251, +0.0358]  +4%       +0.2 [−0.8, +1.1]

  input anc_map_dp_emb - anc_empty             −0.0200 [−0.0467, +0.0046]  -13%      −0.6 [−1.4, +0.1]

  edges anc_support_emb - anc_dp_emb           −0.0014 [−0.0575, +0.0528]  -1%       −0.0 [−1.7, +1.6]

  edges anc_map_emb - anc_map_dp_emb           +0.0253 [+0.0018, +0.0482]  +17%      +0.8 [+0.1, +1.5]

  gate map - none (control)                    −0.0043 [−0.0286, +0.0181]  -3%       −0.1 [−0.9, +0.6]

  gate easy - none (control)                   −0.1138 [−0.1423, −0.0867]  -76%      −3.4 [−4.7, −2.3]

  gate roots - none (control)                  −0.0053 [−0.0309, +0.0172]  -4%       −0.2 [−0.9, +0.5]

  gate map - roots (control)                   +0.0010 [−0.0055, +0.0074]  +1%       +0.0 [−0.2, +0.2]

  input map + easy gate - control + easy gate  +0.0197 [−0.0106, +0.0522]  +13%      +0.6 [−0.3, +1.6]
  ----------------------------------------------------------------------------------------------------

*target rule, anchors:* random 0.1513; KC-rate rule 0.0816; KC-rate rule within the roots gate 0.2212; easiest KC 0.0812; largest γ 0.4419; PFA reference: none 0.0908, easy 0.1272, roots 0.0858, map 0.0922.

*probe:* control loss 0.1299; seed SD 0.0062 [0.0043, 0.0109], 10 df; slope of loss on first-attempt AUC across models -1.22, across input means -0.47.

**Table S30.2-papfa_6-target-probe**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0016 [−0.0091, +0.0069]  -1%       −0.3 [−1.5, +1.1]

  input dp_emb - empty                         +0.0008 [−0.0109, +0.0131]  +1%       +0.1 [−1.8, +2.0]

  input map_emb - empty                        −0.0024 [−0.0095, +0.0049]  -2%       −0.4 [−1.6, +0.8]

  input map_dp_emb - empty                     +0.0067 [−0.0031, +0.0171]  +5%       +1.1 [−0.5, +3.0]

  edges support_emb - dp_emb                   −0.0024 [−0.0142, +0.0088]  -2%       −0.4 [−2.3, +1.4]

  edges map_emb - map_dp_emb                   −0.0090 [−0.0194, −0.0001]  -7%       −1.5 [−3.4, −0.0]

  gate map - none (control)                    −0.0207 [−0.0299, −0.0108]  -16%      −3.3 [−5.7, −1.4]

  gate dp - none (control)                     −0.0211 [−0.0305, −0.0115]  -16%      −3.4 [−5.6, −1.5]

  gate rand - none (control)                   −0.0015 [−0.0085, +0.0055]  -1%       −0.2 [−1.4, +0.9]

  gate easy - none (control)                   −0.0099 [−0.0251, +0.0061]  -8%       −1.6 [−4.2, +1.0]

  gate roots - none (control)                  −0.0259 [−0.0344, −0.0169]  -20%      −4.2 [−6.5, −2.1]

  gate mid - none (control)                    −0.0064 [−0.0151, +0.0021]  -5%       −1.0 [−2.6, +0.3]

  gate map - roots (control)                   +0.0052 [−0.0042, +0.0145]  +4%       +0.8 [−0.7, +2.4]

  input map + easy gate - control + easy gate  −0.0084 [−0.0230, +0.0058]  -6%       −1.4 [−3.9, +0.9]
  ----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.0939; seed SD 0.0037 [0.0029, 0.0049], 31 df; slope of loss on first-attempt AUC across models +0.03, across input means +0.55.

**Table S30.2-papfa_6-target-anchored**

  -----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs          
  -------------------------------------------  --------------------------  --------  ------------------
  input anc_support_emb - anc_empty            −0.0003 [−0.0045, +0.0044]  -0%       −0.1 [−1.2, +1.2]

  input anc_dp_emb - anc_empty                 −0.0024 [−0.0069, +0.0024]  -3%       −0.6 [−1.9, +0.6]

  input anc_map_emb - anc_empty                −0.0009 [−0.0054, +0.0035]  -1%       −0.2 [−1.5, +1.0]

  input anc_map_dp_emb - anc_empty             −0.0006 [−0.0045, +0.0034]  -1%       −0.2 [−1.2, +0.9]

  edges anc_support_emb - anc_dp_emb           +0.0021 [−0.0029, +0.0075]  +2%       +0.6 [−0.8, +2.1]

  edges anc_map_emb - anc_map_dp_emb           −0.0003 [−0.0046, +0.0040]  -0%       −0.1 [−1.3, +1.1]

  gate map - none (control)                    −0.0189 [−0.0239, −0.0141]  -20%      −5.1 [−7.2, −3.4]

  gate easy - none (control)                   +0.0320 [+0.0232, +0.0396]  +34%      +8.7 [+5.8, +11.9]

  gate roots - none (control)                  −0.0247 [−0.0298, −0.0199]  -26%      −6.7 [−9.1, −4.6]

  gate map - roots (control)                   +0.0058 [+0.0001, +0.0115]  +6%       +1.6 [+0.0, +3.2]

  input map + easy gate - control + easy gate  −0.0004 [−0.0121, +0.0113]  -0%       −0.1 [−3.4, +3.0]
  -----------------------------------------------------------------------------------------------------

## neural judge

Share of the variance of V_J over learner–candidate pairs explained by KC fixed effects: 0.591.

*gain rule, anchors:* random 0.3101; KC-rate rule 0.3711; KC-rate rule within the roots gate 0.3169; easiest KC 0.3407; largest γ 0.2883; PFA reference: none 0.2308, easy 0.2524, roots 0.2476, map 0.2533.

*probe:* control loss 0.1874; seed SD 0.0414 [0.0289, 0.0727], 10 df; slope of loss on first-attempt AUC across models -0.43, across input means -2.85.

**Table S30.2-neural-gain-probe**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0193 [−0.0633, +0.0246]  -10%      −0.5 [−1.6, +0.6]

  input dp_emb - empty                         −0.0152 [−0.0730, +0.0389]  -8%       −0.4 [−1.9, +0.9]

  input map_emb - empty                        −0.0161 [−0.0780, +0.0374]  -9%       −0.4 [−2.0, +0.9]

  input map_dp_emb - empty                     −0.0243 [−0.0500, +0.0027]  -13%      −0.6 [−1.3, +0.1]

  edges support_emb - dp_emb                   −0.0040 [−0.0660, +0.0582]  -2%       −0.1 [−1.6, +1.4]

  edges map_emb - map_dp_emb                   +0.0082 [−0.0526, +0.0489]  +4%       +0.2 [−1.1, +1.3]

  gate map - none (control)                    +0.1108 [+0.0827, +0.1385]  +59%      +2.7 [+1.4, +4.1]

  gate dp - none (control)                     +0.1144 [+0.0872, +0.1444]  +61%      +2.8 [+1.5, +4.2]

  gate rand - none (control)                   +0.0737 [+0.0485, +0.0998]  +39%      +1.8 [+0.9, +2.9]

  gate easy - none (control)                   +0.1008 [+0.0629, +0.1360]  +54%      +2.4 [+1.2, +3.9]

  gate roots - none (control)                  +0.1134 [+0.0847, +0.1422]  +61%      +2.7 [+1.4, +4.2]

  gate mid - none (control)                    +0.0901 [+0.0612, +0.1195]  +48%      +2.2 [+1.1, +3.4]

  gate map - roots (control)                   −0.0026 [−0.0209, +0.0160]  -1%       −0.1 [−0.5, +0.4]

  input map + easy gate - control + easy gate  −0.0130 [−0.0357, +0.0156]  -7%       −0.3 [−1.0, +0.4]
  ----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.2325; seed SD 0.0376 [0.0302, 0.0500], 31 df; slope of loss on first-attempt AUC across models +0.96, across input means +15.34.

**Table S30.2-neural-gain-anchored**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input anc_support_emb - anc_empty            +0.0119 [−0.0211, +0.0459]  +5%       +0.3 [−0.6, +1.2]

  input anc_dp_emb - anc_empty                 +0.0056 [−0.0427, +0.0624]  +2%       +0.1 [−1.2, +1.7]

  input anc_map_emb - anc_empty                −0.0104 [−0.0449, +0.0242]  -4%       −0.3 [−1.2, +0.6]

  input anc_map_dp_emb - anc_empty             −0.0197 [−0.0460, +0.0066]  -8%       −0.5 [−1.3, +0.2]

  edges anc_support_emb - anc_dp_emb           +0.0063 [−0.0564, +0.0581]  +3%       +0.2 [−1.5, +1.6]

  edges anc_map_emb - anc_map_dp_emb           +0.0093 [−0.0221, +0.0359]  +4%       +0.2 [−0.6, +1.0]

  gate map - none (control)                    +0.0244 [−0.0008, +0.0497]  +10%      +0.6 [−0.0, +1.4]

  gate easy - none (control)                   +0.0121 [−0.0108, +0.0356]  +5%       +0.3 [−0.3, +1.0]

  gate roots - none (control)                  +0.0214 [−0.0018, +0.0457]  +9%       +0.6 [−0.0, +1.2]

  gate map - roots (control)                   +0.0029 [−0.0083, +0.0137]  +1%       +0.1 [−0.2, +0.4]

  input map + easy gate - control + easy gate  +0.0023 [−0.0042, +0.0086]  +1%       +0.1 [−0.1, +0.2]
  ----------------------------------------------------------------------------------------------------

*target rule, anchors:* random 0.2193; KC-rate rule 0.1071; KC-rate rule within the roots gate 0.2570; easiest KC 0.1364; largest γ 0.4712; PFA reference: none 0.1858, easy 0.1674, roots 0.1680, map 0.1667.

*probe:* control loss 0.1885; seed SD 0.0074 [0.0052, 0.0130], 10 df; slope of loss on first-attempt AUC across models -0.19, across input means -0.67.

**Table S30.2-neural-target-probe**

  ----------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs         
  -------------------------------------------  --------------------------  --------  -----------------
  input support_emb - empty                    −0.0042 [−0.0196, +0.0118]  -2%       −0.6 [−2.7, +1.5]

  input dp_emb - empty                         −0.0005 [−0.0160, +0.0149]  -0%       −0.1 [−2.2, +2.0]

  input map_emb - empty                        −0.0006 [−0.0153, +0.0149]  -0%       −0.1 [−2.1, +2.1]

  input map_dp_emb - empty                     +0.0064 [−0.0093, +0.0225]  +3%       +0.9 [−1.1, +3.2]

  edges support_emb - dp_emb                   −0.0037 [−0.0139, +0.0074]  -2%       −0.5 [−2.0, +0.9]

  edges map_emb - map_dp_emb                   −0.0070 [−0.0178, +0.0039]  -4%       −0.9 [−2.6, +0.5]

  gate map - none (control)                    −0.0124 [−0.0487, +0.0199]  -7%       −1.7 [−6.7, +2.6]

  gate dp - none (control)                     −0.0065 [−0.0450, +0.0277]  -3%       −0.9 [−6.3, +3.5]

  gate rand - none (control)                   −0.0006 [−0.0215, +0.0186]  -0%       −0.1 [−3.0, +2.6]

  gate easy - none (control)                   −0.0151 [−0.0333, +0.0052]  -8%       −2.0 [−4.8, +0.7]

  gate roots - none (control)                  −0.0096 [−0.0474, +0.0222]  -5%       −1.3 [−6.8, +2.9]

  gate mid - none (control)                    −0.0029 [−0.0228, +0.0166]  -2%       −0.4 [−3.1, +2.2]

  gate map - roots (control)                   −0.0028 [−0.0481, +0.0431]  -1%       −0.4 [−6.5, +6.1]

  input map + easy gate - control + easy gate  −0.0049 [−0.0204, +0.0098]  -3%       −0.7 [−2.8, +1.2]
  ----------------------------------------------------------------------------------------------------

*anchored:* control loss 0.1914; seed SD 0.0054 [0.0043, 0.0072], 31 df; slope of loss on first-attempt AUC across models -2.04, across input means -3.43.

**Table S30.2-neural-target-anchored**

  ------------------------------------------------------------------------------------------------------
  Comparison                                   Effect                      Relative  Seed SDs           
  -------------------------------------------  --------------------------  --------  -------------------
  input anc_support_emb - anc_empty            −0.0037 [−0.0123, +0.0050]  -2%       −0.7 [−2.3, +0.9]

  input anc_dp_emb - anc_empty                 −0.0027 [−0.0116, +0.0067]  -1%       −0.5 [−2.3, +1.2]

  input anc_map_emb - anc_empty                −0.0050 [−0.0115, +0.0018]  -3%       −0.9 [−2.2, +0.3]

  input anc_map_dp_emb - anc_empty             −0.0040 [−0.0110, +0.0036]  -2%       −0.7 [−2.1, +0.7]

  edges anc_support_emb - anc_dp_emb           −0.0010 [−0.0112, +0.0095]  -1%       −0.2 [−2.1, +1.8]

  edges anc_map_emb - anc_map_dp_emb           −0.0011 [−0.0071, +0.0046]  -1%       −0.2 [−1.3, +0.9]

  gate map - none (control)                    −0.0189 [−0.0267, −0.0114]  -10%      −3.5 [−5.3, −2.0]

  gate easy - none (control)                   +0.0525 [+0.0068, +0.0985]  +27%      +9.7 [+1.3, +18.8]

  gate roots - none (control)                  −0.0175 [−0.0252, −0.0098]  -9%       −3.2 [−5.0, −1.8]

  gate map - roots (control)                   −0.0014 [−0.0070, +0.0043]  -1%       −0.3 [−1.4, +0.8]

  input map + easy gate - control + easy gate  +0.0061 [−0.0589, +0.0708]  +3%       +1.1 [−11.1, +13.4]
  ------------------------------------------------------------------------------------------------------

# S30.3 Calibrated learning-level control on DBE-KT22

`r29_bktcal.py`. The prerequisite-gated learner of sim-DBE drawn along the real KC sequences in three forms with common random numbers (free: no role for prerequisites; learnonly: learning slowed by unmastered prerequisites, initial mastery independent of the graph; gated: slowed learning and graph-consistent initial mastery); P(correct) = σ(logit p_BKT + b0 + c_first·first + θ_u), θ_u ~ N(0, λ²), calibrated to the overall and first-attempt proportions correct and the learner SD.

**Table S30.3** Statistics of the real and generated corpora

  -----------------------------------------------------------------------------------------------------------------------------
  Corpus                  Correct  Correct, first  Learner SD  Share out of order  Correct, unmet  Correct, met  Contrast  λ   
  ----------------------  -------  --------------  ----------  ------------------  --------------  ------------  --------  ----
  real                    0.768    0.750           0.110       0.721               0.714           0.888         0.174     ---

  dbe_kt22_bkc_free       0.773    0.747           0.110       0.710               0.732           0.812         0.080     0.81

  dbe_kt22_bkc_learnonly  0.773    0.747           0.111       0.709               0.731           0.813         0.082     0.81

  dbe_kt22_bkc_gated      0.773    0.747           0.110       0.703               0.685           0.841         0.156     0.60
  -----------------------------------------------------------------------------------------------------------------------------

# S30.4 Calibrated learning-level control: edge terms

`r29_analyse.py`, `results_r29/controls_r29.json`. 50% of the training learners, five subsamples; t intervals over subsamples.

**Table S30.4a** Edge terms and total gains

  ------------------------------------------------------------------------------------------------------------------------------------------------
  Form       n  Edge term, pooled           Edge term, within KC        True graph − ∅              DP(true) − ∅                Control AUC, first
  ---------  -  --------------------------  --------------------------  --------------------------  --------------------------  ------------------
  free       5  +0.0021 [+0.0004, +0.0039]  +0.0028 [+0.0000, +0.0056]  +0.0012 [−0.0001, +0.0026]  −0.0009 [−0.0033, +0.0015]  0.7061

  learnonly  5  +0.0022 [−0.0001, +0.0044]  +0.0022 [−0.0000, +0.0045]  +0.0010 [−0.0012, +0.0032]  −0.0012 [−0.0029, +0.0005]  0.7055

  gated      5  +0.0032 [−0.0013, +0.0076]  +0.0029 [−0.0009, +0.0066]  +0.0044 [+0.0018, +0.0070]  +0.0012 [−0.0009, +0.0033]  0.7110
  ------------------------------------------------------------------------------------------------------------------------------------------------

**Table S30.4b** Paired changes of the edge term

  ----------------------------------------------------------------------------
  Paired comparison  n  Pooled                      Within KC                 
  -----------------  -  --------------------------  --------------------------
  learnonly - free   5  +0.0000 [−0.0014, +0.0015]  −0.0006 [−0.0015, +0.0003]

  gated - free       5  +0.0010 [−0.0044, +0.0065]  +0.0000 [−0.0057, +0.0057]

  gated - learnonly  5  +0.0010 [−0.0041, +0.0061]  +0.0006 [−0.0043, +0.0056]
  ----------------------------------------------------------------------------

# S30.5 The neural judge

`r29_judge_train.py`: the empty-graph probe trained on the Junyi training learners that are not in subsample 0 of the 25% design (the decision models' training learners), same budget and settings as every probe. Test AUC on first attempts 0.8104, on all predictions 0.8120. P_J: its predicted success; V_J(k): expected one-step increase of its predicted success on k after an attempt at k (exact rollout). Scores cached in `results_r29/judge_scores.npz`.

# S30.6 Runs of this version

67 training runs in `runs_r29/` (`jobs_r29.txt`, `jobs_r29_b.txt`): one neural judge, 21 anchored decision models (seeds 3 to 9 for ∅, the map and its rewiring), 45 runs of the calibrated learning-level control.

