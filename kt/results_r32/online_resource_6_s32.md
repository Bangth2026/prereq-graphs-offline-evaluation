# S32.1 GKT: implementation and prediction

`r32_gkt.py`. GKT (Nakagawa et al. 2019) with a hidden state of 32 per KC, a self-message and a neighbour message (one linear layer with ReLU on the practised KC's state and answer embedding, concatenated with the neighbour's state plus its KC embedding; separate for out- and in-neighbours), a GRU cell for the update, dropout 0.2 and the success prediction σ(out(h_k + e_k)) for KC k (`models.GKT`, re-implemented in release 3). Without edges only the self-message updates a state; every parameter is kept (empty-graph control). The exact one-step own-KC gain replays the self-message update with outcome y = 0 and 1. Batch 64, Adam with learning rate 0.002, the step budget and early stopping of the other tracers, three seeds per input. Inputs: no edges, the authored relations (DBE-KT22: the oriented instructor relations; simulated worlds: the true graph G*), their degree-preserving rewiring (seed 1000).

**Table S32.1a** DBE-KT22, 50%, subsample 0: first-attempt AUC of the decision models

  --------------------------------------
  Model          Seed  First-attempt AUC
  -------------  ----  -----------------
  empty          0     0.8166

  empty          1     0.8163

  empty          2     0.8188

  expert_emb     0     0.8147

  expert_emb     1     0.8139

  expert_emb     2     0.8134

  expert_dp_emb  0     0.8170

  expert_dp_emb  1     0.8166

  expert_dp_emb  2     0.8136

  gkt_empty      0     0.7940

  gkt_empty      1     0.7966

  gkt_empty      2     0.7932

  gkt_auth       0     0.7963

  gkt_auth       1     0.7970

  gkt_auth       2     0.7975

  gkt_authdp     0     0.7826

  gkt_authdp     1     0.7869

  gkt_authdp     2     0.7817
  --------------------------------------

**Table S32.1b** Every GKT run of release 18.0.0

  -------------------------------------------------------------------
  Run                                     Test AUC  First-attempt AUC
  --------------------------------------  --------  -----------------
  dbe_kt22__f50__s0__gkt_auth__rep1       0.7752    0.7970

  dbe_kt22__f50__s0__gkt_auth__rep2       0.7763    0.7975

  dbe_kt22__f50__s0__gkt_auth             0.7748    0.7963

  dbe_kt22__f50__s0__gkt_authdp__rep1     0.7649    0.7869

  dbe_kt22__f50__s0__gkt_authdp__rep2     0.7651    0.7817

  dbe_kt22__f50__s0__gkt_authdp           0.7654    0.7826

  dbe_kt22__f50__s0__gkt_empty__rep1      0.7761    0.7966

  dbe_kt22__f50__s0__gkt_empty__rep2      0.7738    0.7932

  dbe_kt22__f50__s0__gkt_empty            0.7730    0.7940

  sim_pfa_mix__f25__s0__gkt_auth__rep1    0.7930    0.7362

  sim_pfa_mix__f25__s0__gkt_auth__rep2    0.7936    0.7359

  sim_pfa_mix__f25__s0__gkt_auth          0.7926    0.7316

  sim_pfa_mix__f25__s0__gkt_authdp__rep1  0.7775    0.7023

  sim_pfa_mix__f25__s0__gkt_authdp__rep2  0.7777    0.7050

  sim_pfa_mix__f25__s0__gkt_authdp        0.7770    0.6995

  sim_pfa_mix__f25__s0__gkt_empty__rep1   0.7796    0.7158

  sim_pfa_mix__f25__s0__gkt_empty__rep2   0.7796    0.7161

  sim_pfa_mix__f25__s0__gkt_empty         0.7791    0.7164
  -------------------------------------------------------------------

# S32.2 DBE-KT22: decision ladder with GKT and the probe under four judges

`r32_dbe.py`, `results_r32/dbe_ladder.json`. 942 decision points of 227 test learners. Judges: PA-PFA with the oriented relations at α = 0, 1, 6; a neural judge, the empty-graph probe trained on the 50% of the training learners outside subsample 0 (`r32_judge_train.py --frac 0.51`; `runs_r32/judge`). The probe's decision models are those of release 15.0.0 (`results_r28/dec_scores`).

Share of the judge's value explained by KC: papfa_0|V 0.974, papfa_0|P 0.776, papfa_1|V 0.970, papfa_1|P 0.778, papfa_6|V 0.940, papfa_6|P 0.767, neural|V 0.518, neural|P 0.397.

## papfa_0, gain rule

Anchors: random 0.4643, kc_rate_rule 0.4322, easiest 0.4796, largest_gamma 0.0008, reference 0.0319.

*probe:* control loss 0.3282; seed SD 0.0431.

**Table S32.2-papfa_0-gain-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0252 [−0.0434, +0.0951]  +0.6 [-0.9, +2.4]

  input auth - rewired         −0.0228 [−0.0383, −0.0083]  -0.5 [-1.0, -0.1]

  gate auth - none (control)   +0.0573 [−0.0131, +0.1290]  +1.3 [-0.3, +3.5]

  gate auth - roots (control)  −0.0010 [−0.0393, +0.0366]  -0.0 [-1.0, +1.0]
  --------------------------------------------------------------------------

*gkt:* control loss 0.0031; seed SD 0.0690.

**Table S32.2-papfa_0-gain-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.2486 [+0.1587, +0.3416]  +3.6 [+1.4, +6.0]

  input auth - rewired         +0.0578 [−0.0486, +0.1683]  +0.8 [-0.7, +2.6]

  gate auth - none (control)   +0.0089 [+0.0056, +0.0124]  +0.1 [+0.1, +0.2]

  gate auth - roots (control)  −0.0017 [−0.0035, −0.0002]  -0.0 [-0.1, -0.0]
  --------------------------------------------------------------------------

**Table S32.2-papfa_0-gain-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.0040

  gkt_empty|auth|0     0.0121

  gkt_empty|roots|0    0.0138

  gkt_empty|none|1     0.0030

  gkt_empty|auth|1     0.0117

  gkt_empty|roots|1    0.0135

  gkt_empty|none|2     0.0024

  gkt_empty|auth|2     0.0122

  gkt_empty|roots|2    0.0139

  gkt_auth|none|0      0.2517

  gkt_auth|auth|0      0.4351

  gkt_auth|roots|0     0.4385

  gkt_auth|none|1      0.3449

  gkt_auth|auth|1      0.3546

  gkt_auth|roots|1     0.3565

  gkt_auth|none|2      0.1586

  gkt_auth|auth|2      0.4314

  gkt_auth|roots|2     0.4345

  gkt_authdp|none|0    0.2379

  gkt_authdp|auth|0    0.2859

  gkt_authdp|roots|0   0.2883

  gkt_authdp|none|1    0.1075

  gkt_authdp|auth|1    0.0454

  gkt_authdp|roots|1   0.0466

  gkt_authdp|none|2    0.2362

  gkt_authdp|auth|2    0.2836

  gkt_authdp|roots|2   0.2841
  ------------------------------

## papfa_0, target rule

Anchors: random 0.1705, kc_rate_rule 0.1271, easiest 0.2679, largest_gamma 0.2822, reference 0.0354.

*probe:* control loss 0.1199; seed SD 0.0116.

**Table S32.2-papfa_0-target-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0153 [−0.0031, +0.0354]  +1.3 [-0.3, +3.5]

  input auth - rewired         +0.0064 [−0.0050, +0.0196]  +0.6 [-0.4, +1.8]

  gate auth - none (control)   +0.0096 [−0.0142, +0.0321]  +0.8 [-1.2, +3.0]

  gate auth - roots (control)  +0.0028 [−0.0206, +0.0260]  +0.2 [-1.9, +2.4]
  --------------------------------------------------------------------------

*gkt:* control loss 0.0843; seed SD 0.0314.

**Table S32.2-papfa_0-target-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0530 [+0.0159, +0.1096]  +1.7 [+0.4, +3.8]

  input auth - rewired         +0.0368 [−0.0016, +0.0954]  +1.2 [-0.1, +3.1]

  gate auth - none (control)   +0.0268 [+0.0227, +0.0311]  +0.9 [+0.4, +1.3]

  gate auth - roots (control)  −0.0013 [−0.0023, −0.0004]  -0.0 [-0.1, -0.0]
  --------------------------------------------------------------------------

**Table S32.2-papfa_0-target-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.0849

  gkt_empty|auth|0     0.1111

  gkt_empty|roots|0    0.1122

  gkt_empty|none|1     0.0850

  gkt_empty|auth|1     0.1111

  gkt_empty|roots|1    0.1123

  gkt_empty|none|2     0.0832

  gkt_empty|auth|2     0.1112

  gkt_empty|roots|2    0.1127

  gkt_auth|none|0      0.1994

  gkt_auth|auth|0      0.1110

  gkt_auth|roots|0     0.1127

  gkt_auth|none|1      0.1128

  gkt_auth|auth|1      0.1116

  gkt_auth|roots|1     0.1125

  gkt_auth|none|2      0.0999

  gkt_auth|auth|2      0.1113

  gkt_auth|roots|2     0.1129

  gkt_authdp|none|0    0.1068

  gkt_authdp|auth|0    0.1181

  gkt_authdp|roots|0   0.1189

  gkt_authdp|none|1    0.0996

  gkt_authdp|auth|1    0.1084

  gkt_authdp|roots|1   0.1092

  gkt_authdp|none|2    0.0954

  gkt_authdp|auth|2    0.1149

  gkt_authdp|roots|2   0.1154
  ------------------------------

## papfa_1, gain rule

Anchors: random 0.5290, kc_rate_rule 0.4855, easiest 0.5234, largest_gamma 0.0007, reference 0.0674.

*probe:* control loss 0.4026; seed SD 0.0424.

**Table S32.2-papfa_1-gain-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0230 [−0.0457, +0.0916]  +0.5 [-1.0, +2.3]

  input auth - rewired         −0.0256 [−0.0410, −0.0104]  -0.6 [-1.2, -0.2]

  gate auth - none (control)   +0.0486 [−0.0223, +0.1205]  +1.1 [-0.5, +3.3]

  gate auth - roots (control)  −0.0005 [−0.0419, +0.0394]  -0.0 [-1.0, +1.0]
  --------------------------------------------------------------------------

*gkt:* control loss 0.0037; seed SD 0.0743.

**Table S32.2-papfa_1-gain-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.3245 [+0.2353, +0.4164]  +4.4 [+1.8, +7.1]

  input auth - rewired         +0.0877 [−0.0278, +0.2063]  +1.2 [-0.3, +3.0]

  gate auth - none (control)   +0.0083 [+0.0051, +0.0117]  +0.1 [+0.0, +0.2]

  gate auth - roots (control)  −0.0015 [−0.0032, −0.0001]  -0.0 [-0.0, -0.0]
  --------------------------------------------------------------------------

**Table S32.2-papfa_1-gain-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.0047

  gkt_empty|auth|0     0.0120

  gkt_empty|roots|0    0.0134

  gkt_empty|none|1     0.0036

  gkt_empty|auth|1     0.0122

  gkt_empty|roots|1    0.0137

  gkt_empty|none|2     0.0029

  gkt_empty|auth|2     0.0121

  gkt_empty|roots|2    0.0135

  gkt_auth|none|0      0.3289

  gkt_auth|auth|0      0.5065

  gkt_auth|roots|0     0.5099

  gkt_auth|none|1      0.4202

  gkt_auth|auth|1      0.4186

  gkt_auth|roots|1     0.4202

  gkt_auth|none|2      0.2356

  gkt_auth|auth|2      0.4971

  gkt_auth|roots|2     0.4998

  gkt_authdp|none|0    0.2913

  gkt_authdp|auth|0    0.3313

  gkt_authdp|roots|0   0.3336

  gkt_authdp|none|1    0.1372

  gkt_authdp|auth|1    0.0491

  gkt_authdp|roots|1   0.0501

  gkt_authdp|none|2    0.2932

  gkt_authdp|auth|2    0.3311

  gkt_authdp|roots|2   0.3313
  ------------------------------

## papfa_1, target rule

Anchors: random 0.1717, kc_rate_rule 0.1276, easiest 0.2711, largest_gamma 0.2821, reference 0.0342.

*probe:* control loss 0.1199; seed SD 0.0117.

**Table S32.2-papfa_1-target-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0149 [−0.0036, +0.0353]  +1.3 [-0.3, +3.4]

  input auth - rewired         +0.0060 [−0.0053, +0.0191]  +0.5 [-0.5, +1.8]

  gate auth - none (control)   +0.0110 [−0.0133, +0.0340]  +0.9 [-1.2, +3.2]

  gate auth - roots (control)  +0.0037 [−0.0199, +0.0272]  +0.3 [-1.8, +2.5]
  --------------------------------------------------------------------------

*gkt:* control loss 0.0847; seed SD 0.0314.

**Table S32.2-papfa_1-target-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0532 [+0.0161, +0.1096]  +1.7 [+0.4, +3.8]

  input auth - rewired         +0.0372 [−0.0014, +0.0959]  +1.2 [-0.0, +3.1]

  gate auth - none (control)   +0.0265 [+0.0223, +0.0309]  +0.8 [+0.4, +1.3]

  gate auth - roots (control)  −0.0017 [−0.0028, −0.0006]  -0.1 [-0.1, -0.0]
  --------------------------------------------------------------------------

**Table S32.2-papfa_1-target-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.0853

  gkt_empty|auth|0     0.1113

  gkt_empty|roots|0    0.1128

  gkt_empty|none|1     0.0855

  gkt_empty|auth|1     0.1113

  gkt_empty|roots|1    0.1128

  gkt_empty|none|2     0.0834

  gkt_empty|auth|2     0.1112

  gkt_empty|roots|2    0.1133

  gkt_auth|none|0      0.1998

  gkt_auth|auth|0      0.1112

  gkt_auth|roots|0     0.1132

  gkt_auth|none|1      0.1135

  gkt_auth|auth|1      0.1114

  gkt_auth|roots|1     0.1130

  gkt_auth|none|2      0.1003

  gkt_auth|auth|2      0.1110

  gkt_auth|roots|2     0.1134

  gkt_authdp|none|0    0.1072

  gkt_authdp|auth|0    0.1183

  gkt_authdp|roots|0   0.1194

  gkt_authdp|none|1    0.0998

  gkt_authdp|auth|1    0.1085

  gkt_authdp|roots|1   0.1097

  gkt_authdp|none|2    0.0952

  gkt_authdp|auth|2    0.1154

  gkt_authdp|roots|2   0.1159
  ------------------------------

## papfa_6, gain rule

Anchors: random 0.8255, kc_rate_rule 0.7335, easiest 0.7401, largest_gamma 0.0157, reference 0.2412.

*probe:* control loss 0.7432; seed SD 0.0410.

**Table S32.2-papfa_6-gain-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0133 [−0.0526, +0.0758]  +0.3 [-1.3, +2.0]

  input auth - rewired         −0.0368 [−0.0614, −0.0115]  -0.9 [-1.7, -0.2]

  gate auth - none (control)   +0.0109 [−0.0599, +0.0826]  +0.3 [-1.6, +2.2]

  gate auth - roots (control)  +0.0036 [−0.0499, +0.0546]  +0.1 [-1.2, +1.5]
  --------------------------------------------------------------------------

*gkt:* control loss 0.0224; seed SD 0.1027.

**Table S32.2-papfa_6-gain-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.6591 [+0.5717, +0.7502]  +6.4 [+2.8, +9.9]

  input auth - rewired         +0.2212 [+0.0678, +0.3896]  +2.2 [+0.5, +4.3]

  gate auth - none (control)   +0.0054 [+0.0020, +0.0089]  +0.1 [+0.0, +0.1]

  gate auth - roots (control)  +0.0009 [−0.0018, +0.0037]  +0.0 [-0.0, +0.0]
  --------------------------------------------------------------------------

**Table S32.2-papfa_6-gain-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.0236

  gkt_empty|auth|0     0.0269

  gkt_empty|roots|0    0.0259

  gkt_empty|none|1     0.0224

  gkt_empty|auth|1     0.0294

  gkt_empty|roots|1    0.0289

  gkt_empty|none|2     0.0210

  gkt_empty|auth|2     0.0269

  gkt_empty|roots|2    0.0258

  gkt_auth|none|0      0.6830

  gkt_auth|auth|0      0.8342

  gkt_auth|roots|0     0.8343

  gkt_auth|none|1      0.7721

  gkt_auth|auth|1      0.7144

  gkt_auth|roots|1     0.7123

  gkt_auth|none|2      0.5894

  gkt_auth|auth|2      0.7990

  gkt_auth|roots|2     0.7975

  gkt_authdp|none|0    0.5393

  gkt_authdp|auth|0    0.5438

  gkt_authdp|roots|0   0.5443

  gkt_authdp|none|1    0.2842

  gkt_authdp|auth|1    0.0828

  gkt_authdp|roots|1   0.0804

  gkt_authdp|none|2    0.5572

  gkt_authdp|auth|2    0.5530

  gkt_authdp|roots|2   0.5503
  ------------------------------

## papfa_6, target rule

Anchors: random 0.1739, kc_rate_rule 0.1274, easiest 0.2769, largest_gamma 0.2782, reference 0.0391.

*probe:* control loss 0.1219; seed SD 0.0125.

**Table S32.2-papfa_6-target-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0149 [−0.0044, +0.0366]  +1.2 [-0.4, +3.3]

  input auth - rewired         +0.0063 [−0.0062, +0.0198]  +0.5 [-0.5, +1.7]

  gate auth - none (control)   +0.0136 [−0.0108, +0.0374]  +1.1 [-0.8, +3.3]

  gate auth - roots (control)  +0.0090 [−0.0149, +0.0319]  +0.7 [-1.2, +2.8]
  --------------------------------------------------------------------------

*gkt:* control loss 0.0859; seed SD 0.0312.

**Table S32.2-papfa_6-target-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0528 [+0.0140, +0.1078]  +1.7 [+0.3, +3.8]

  input auth - rewired         +0.0374 [−0.0025, +0.0944]  +1.2 [-0.1, +3.1]

  gate auth - none (control)   +0.0274 [+0.0231, +0.0316]  +0.9 [+0.4, +1.4]

  gate auth - roots (control)  +0.0009 [+0.0001, +0.0020]  +0.0 [+0.0, +0.1]
  --------------------------------------------------------------------------

**Table S32.2-papfa_6-target-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.0858

  gkt_empty|auth|0     0.1130

  gkt_empty|roots|0    0.1121

  gkt_empty|none|1     0.0862

  gkt_empty|auth|1     0.1130

  gkt_empty|roots|1    0.1121

  gkt_empty|none|2     0.0856

  gkt_empty|auth|2     0.1137

  gkt_empty|roots|2    0.1126

  gkt_auth|none|0      0.1998

  gkt_auth|auth|0      0.1135

  gkt_auth|roots|0     0.1125

  gkt_auth|none|1      0.1167

  gkt_auth|auth|1      0.1139

  gkt_auth|roots|1     0.1124

  gkt_auth|none|2      0.0996

  gkt_auth|auth|2      0.1140

  gkt_auth|roots|2     0.1127

  gkt_authdp|none|0    0.1084

  gkt_authdp|auth|0    0.1199

  gkt_authdp|roots|0   0.1188

  gkt_authdp|none|1    0.1004

  gkt_authdp|auth|1    0.1100

  gkt_authdp|roots|1   0.1090

  gkt_authdp|none|2    0.0950

  gkt_authdp|auth|2    0.1168

  gkt_authdp|roots|2   0.1153
  ------------------------------

## neural, gain rule

Anchors: random 0.2416, kc_rate_rule 0.2726, easiest 0.2192, largest_gamma 0.1778, reference 0.1932.

*probe:* control loss 0.1037; seed SD 0.0383.

**Table S32.2-neural-gain-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           −0.0254 [−0.0845, +0.0329]  -0.7 [-2.4, +0.9]

  input auth - rewired         −0.0058 [−0.0358, +0.0249]  -0.2 [-1.0, +0.6]

  gate auth - none (control)   −0.0445 [−0.0963, +0.0115]  -1.2 [-3.0, +0.3]

  gate auth - roots (control)  −0.0004 [−0.0199, +0.0189]  -0.0 [-0.6, +0.5]
  --------------------------------------------------------------------------

*gkt:* control loss 0.1757; seed SD 0.0567.

**Table S32.2-neural-gain-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0162 [−0.0849, +0.0897]  +0.3 [-1.4, +1.8]

  input auth - rewired         +0.0547 [−0.0443, +0.1384]  +1.0 [-0.6, +2.8]

  gate auth - none (control)   +0.0029 [+0.0010, +0.0051]  +0.1 [+0.0, +0.1]

  gate auth - roots (control)  −0.0002 [−0.0010, +0.0006]  -0.0 [-0.0, +0.0]
  --------------------------------------------------------------------------

**Table S32.2-neural-gain-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.1747

  gkt_empty|auth|0     0.1789

  gkt_empty|roots|0    0.1790

  gkt_empty|none|1     0.1756

  gkt_empty|auth|1     0.1784

  gkt_empty|roots|1    0.1786

  gkt_empty|none|2     0.1767

  gkt_empty|auth|2     0.1785

  gkt_empty|roots|2    0.1787

  gkt_auth|none|0      0.2700

  gkt_auth|auth|0      0.0406

  gkt_auth|roots|0     0.0403

  gkt_auth|none|1      0.0903

  gkt_auth|auth|1      0.0415

  gkt_auth|roots|1     0.0412

  gkt_auth|none|2      0.2153

  gkt_auth|auth|2      0.0409

  gkt_auth|roots|2     0.0405

  gkt_authdp|none|0    0.1138

  gkt_authdp|auth|0    0.0759

  gkt_authdp|roots|0   0.0766

  gkt_authdp|none|1    0.1766

  gkt_authdp|auth|1    0.1730

  gkt_authdp|roots|1   0.1740

  gkt_authdp|none|2    0.1210

  gkt_authdp|auth|2    0.0694

  gkt_authdp|roots|2   0.0695
  ------------------------------

## neural, target rule

Anchors: random 0.1552, kc_rate_rule 0.1625, easiest 0.2035, largest_gamma 0.2078, reference 0.1029.

*probe:* control loss 0.1092; seed SD 0.0229.

**Table S32.2-neural-target-probe**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           +0.0021 [−0.0310, +0.0392]  +0.1 [-1.6, +1.8]

  input auth - rewired         +0.0031 [−0.0178, +0.0213]  +0.1 [-0.7, +1.0]

  gate auth - none (control)   +0.0002 [−0.0354, +0.0374]  +0.0 [-1.8, +1.8]

  gate auth - roots (control)  +0.0021 [−0.0274, +0.0312]  +0.1 [-1.3, +1.6]
  --------------------------------------------------------------------------

*gkt:* control loss 0.1401; seed SD 0.0077.

**Table S32.2-neural-target-gkt**

  --------------------------------------------------------------------------
  Comparison                   Effect                      Seed SDs         
  ---------------------------  --------------------------  -----------------
  input auth - empty           −0.0098 [−0.0202, +0.0018]  -1.3 [-3.2, +0.2]

  input auth - rewired         −0.0082 [−0.0211, +0.0053]  -1.1 [-3.0, +0.6]

  gate auth - none (control)   −0.0041 [−0.0079, +0.0001]  -0.5 [-1.2, +0.0]

  gate auth - roots (control)  +0.0006 [+0.0000, +0.0014]  +0.1 [+0.0, +0.2]
  --------------------------------------------------------------------------

**Table S32.2-neural-target-gkt-all**

  ------------------------------
  Model | gate | seed  Mean loss
  -------------------  ---------
  gkt_empty|none|0     0.1407

  gkt_empty|auth|0     0.1361

  gkt_empty|roots|0    0.1355

  gkt_empty|none|1     0.1405

  gkt_empty|auth|1     0.1361

  gkt_empty|roots|1    0.1355

  gkt_empty|none|2     0.1392

  gkt_empty|auth|2     0.1360

  gkt_empty|roots|2    0.1354

  gkt_auth|none|0      0.1298

  gkt_auth|auth|0      0.1364

  gkt_auth|roots|0     0.1359

  gkt_auth|none|1      0.1409

  gkt_auth|auth|1      0.1360

  gkt_auth|roots|1     0.1359

  gkt_auth|none|2      0.1202

  gkt_auth|auth|2      0.1362

  gkt_auth|roots|2     0.1359

  gkt_authdp|none|0    0.1353

  gkt_authdp|auth|0    0.1362

  gkt_authdp|roots|0   0.1357

  gkt_authdp|none|1    0.1322

  gkt_authdp|auth|1    0.1367

  gkt_authdp|roots|1   0.1361

  gkt_authdp|none|2    0.1480

  gkt_authdp|auth|2    0.1468

  gkt_authdp|roots|2   0.1466
  ------------------------------

# S32.3 What GKT's scores vary with

`r32_extra.py`. D: own-KC one-step gain; P: success probability. SD over KCs of the mean over learners, and mean over KCs of the SD over learners, at the first decision position (step 10); share of variance explained by KC, mean over the decision positions; means over three seeds.

**Table S32.3** DBE-KT22

  -----------------------------------------------------------------------
  Model       Score  SD over KCs  SD over learners  Share explained by KC
  ----------  -----  -----------  ----------------  ---------------------
  gkt_empty   D      0.161        0.031             0.649

  gkt_empty   P      0.179        0.027             0.812

  gkt_auth    D      0.114        0.046             0.566

  gkt_auth    P      0.162        0.049             0.721

  gkt_authdp  D      0.138        0.058             0.601

  gkt_authdp  P      0.162        0.051             0.744
  -----------------------------------------------------------------------

# S32.4 GKT in the simulated worlds

`r32_simworld.py` runs the positive control of the decision ladder (r30_simdec.py, r31_simdec.py) unchanged, with GKT as a third family of decision models (25%, subsample 0, three seeds per input).

## sim_pfa_mix

2000 decision points of 400 test learners; τ = 0.7875.

Rank agreement with the truth over every configuration: papfa_0|true|gain ρ = +0.918, papfa_0|true|target ρ = +0.582, papfa_1|true|gain ρ = +0.924, papfa_1|true|target ρ = +0.657, neural|true|gain ρ = +0.949, neural|true|target ρ = -0.018, papfa_0|true_succ|gain ρ = +0.952, papfa_1|true_succ|gain ρ = +0.982, neural|true_succ|gain ρ = +0.983.

*true, gain, GKT:* control loss 0.0921; seed SD 0.0268. Anchors: random 0.1428, kc_rate_rule 0.1415, easiest 0.1371, largest_gamma 0.0898.

**Table S32.4-sim_pfa_mix-true-gain**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              +0.0213 [−0.0201, +0.0585]  +23%      +0.8 [-0.7, +2.6]

  input G* - DP(G*)             −0.0021 [−0.0248, +0.0224]  -2%       -0.1 [-1.0, +0.9]

  gate G* - none (control)      −0.0003 [−0.0488, +0.0484]  -0%       -0.0 [-2.0, +2.1]

  gate G* - DP(G*) (control)    −0.0027 [−0.0533, +0.0479]  -3%       -0.1 [-2.3, +1.9]

  gate G* - roots (control)     −0.0022 [−0.0520, +0.0466]  -2%       -0.1 [-2.1, +1.9]

  gate G* - random (control)    −0.0239 [−0.0589, +0.0187]  -26%      -0.9 [-2.5, +0.7]

  gate G* - easy (control)      −0.0416 [−0.0733, +0.0001]  -45%      -1.6 [-3.4, +0.0]

  gate oracle - none (control)  −0.0008 [−0.0489, +0.0480]  -1%       -0.0 [-2.0, +1.9]

  input G* + gate G* - control  +0.0211 [−0.0184, +0.0564]  +23%      +0.8 [-0.7, +2.4]
  -------------------------------------------------------------------------------------

*true, target, GKT:* control loss 0.0883; seed SD 0.0085. Anchors: random 0.2652, kc_rate_rule 0.1004, easiest 0.1001, largest_gamma 0.3218.

**Table S32.4-sim_pfa_mix-true-target**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              −0.0074 [−0.0233, +0.0101]  -8%       -0.9 [-3.1, +1.2]

  input G* - DP(G*)             −0.0222 [−0.0331, −0.0091]  -25%      -2.6 [-4.6, -0.8]

  gate G* - none (control)      −0.0146 [−0.0285, +0.0010]  -17%      -1.7 [-3.9, +0.1]

  gate G* - DP(G*) (control)    −0.0011 [−0.0088, +0.0069]  -1%       -0.1 [-1.1, +0.8]

  gate G* - roots (control)     +0.0071 [−0.0026, +0.0165]  +8%       +0.8 [-0.3, +2.1]

  gate G* - random (control)    −0.0120 [−0.0205, −0.0024]  -14%      -1.4 [-2.9, -0.2]

  gate G* - easy (control)      −0.0146 [−0.0286, +0.0004]  -17%      -1.7 [-3.9, +0.1]

  gate oracle - none (control)  −0.0143 [−0.0277, +0.0017]  -16%      -1.7 [-3.8, +0.2]

  input G* + gate G* - control  −0.0141 [−0.0321, +0.0044]  -16%      -1.6 [-4.4, +0.5]
  -------------------------------------------------------------------------------------

*true_succ, gain, GKT:* control loss 0.1861; seed SD 0.0304. Anchors: random 0.2304, kc_rate_rule 0.2273, easiest 0.2258, largest_gamma 0.1615.

**Table S32.4-sim_pfa_mix-true_succ-gain**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              +0.0002 [−0.0447, +0.0425]  +0%       +0.0 [-1.6, +1.5]

  input G* - DP(G*)             −0.0045 [−0.0362, +0.0301]  -2%       -0.1 [-1.2, +1.0]

  gate G* - none (control)      −0.0009 [−0.0489, +0.0469]  -1%       -0.0 [-1.8, +1.8]

  gate G* - DP(G*) (control)    −0.0024 [−0.0516, +0.0472]  -1%       -0.1 [-2.0, +1.7]

  gate G* - roots (control)     +0.0008 [−0.0447, +0.0465]  +0%       +0.0 [-1.6, +1.7]

  gate G* - random (control)    −0.0188 [−0.0529, +0.0224]  -10%      -0.6 [-2.0, +0.7]

  gate G* - easy (control)      −0.0415 [−0.0725, −0.0015]  -22%      -1.4 [-3.0, -0.0]

  gate oracle - none (control)  −0.0012 [−0.0493, +0.0471]  -1%       -0.0 [-1.7, +1.7]

  input G* + gate G* - control  −0.0002 [−0.0450, +0.0409]  -0%       -0.0 [-1.5, +1.4]
  -------------------------------------------------------------------------------------

*true_succ, target, GKT:* control loss 0.0883; seed SD 0.0085. Anchors: random 0.2652, kc_rate_rule 0.1004, easiest 0.1001, largest_gamma 0.3218.

**Table S32.4-sim_pfa_mix-true_succ-target**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              −0.0074 [−0.0233, +0.0101]  -8%       -0.9 [-3.1, +1.2]

  input G* - DP(G*)             −0.0222 [−0.0331, −0.0091]  -25%      -2.6 [-4.6, -0.8]

  gate G* - none (control)      −0.0146 [−0.0285, +0.0010]  -17%      -1.7 [-3.9, +0.1]

  gate G* - DP(G*) (control)    −0.0011 [−0.0088, +0.0069]  -1%       -0.1 [-1.1, +0.8]

  gate G* - roots (control)     +0.0071 [−0.0026, +0.0165]  +8%       +0.8 [-0.3, +2.1]

  gate G* - random (control)    −0.0120 [−0.0205, −0.0024]  -14%      -1.4 [-2.9, -0.2]

  gate G* - easy (control)      −0.0146 [−0.0286, +0.0004]  -17%      -1.7 [-3.9, +0.1]

  gate oracle - none (control)  −0.0143 [−0.0277, +0.0017]  -16%      -1.7 [-3.8, +0.2]

  input G* + gate G* - control  −0.0141 [−0.0321, +0.0044]  -16%      -1.6 [-4.4, +0.5]
  -------------------------------------------------------------------------------------

*papfa_0, gain, GKT:* control loss 0.0688; seed SD 0.0361. Anchors: random 0.1306, kc_rate_rule 0.1248, easiest 0.1376, largest_gamma 0.0581.

**Table S32.4-sim_pfa_mix-papfa_0-gain**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              +0.0428 [−0.0094, +0.0872]  +62%      +1.2 [-0.3, +3.0]

  input G* - DP(G*)             +0.0104 [−0.0208, +0.0442]  +15%      +0.3 [-0.5, +1.3]

  gate G* - none (control)      −0.0008 [−0.0595, +0.0576]  -1%       -0.0 [-1.9, +1.9]

  gate G* - DP(G*) (control)    +0.0015 [−0.0539, +0.0570]  +2%       +0.0 [-1.8, +1.9]

  gate G* - roots (control)     +0.0026 [−0.0511, +0.0578]  +4%       +0.1 [-1.6, +1.9]

  gate G* - random (control)    −0.0292 [−0.0717, +0.0258]  -42%      -0.8 [-2.3, +0.6]

  gate G* - easy (control)      −0.0594 [−0.0904, −0.0042]  -86%      -1.6 [-3.3, -0.1]

  gate oracle - none (control)  −0.0008 [−0.0596, +0.0576]  -1%       -0.0 [-1.9, +1.9]

  input G* + gate G* - control  +0.0432 [−0.0084, +0.0878]  +63%      +1.2 [-0.2, +2.9]
  -------------------------------------------------------------------------------------

*papfa_0, target, GKT:* control loss 0.0281; seed SD 0.0046. Anchors: random 0.2496, kc_rate_rule 0.0190, easiest 0.0335, largest_gamma 0.2573.

**Table S32.4-sim_pfa_mix-papfa_0-target**

  ---------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs           
  ----------------------------  --------------------------  --------  -------------------
  input G* - empty              +0.0590 [+0.0517, +0.0659]  +210%     +12.7 [+5.6, +20.3]

  input G* - DP(G*)             +0.0299 [+0.0226, +0.0373]  +106%     +6.4 [+2.7, +10.6]

  gate G* - none (control)      −0.0026 [−0.0089, +0.0046]  -9%       -0.6 [-2.1, +1.0]

  gate G* - DP(G*) (control)    +0.0001 [−0.0068, +0.0070]  +0%       +0.0 [-1.7, +1.7]

  gate G* - roots (control)     +0.0022 [−0.0043, +0.0088]  +8%       +0.5 [-1.0, +2.1]

  gate G* - random (control)    −0.0087 [−0.0163, −0.0009]  -31%      -1.9 [-4.2, -0.2]

  gate G* - easy (control)      −0.0026 [−0.0090, +0.0044]  -9%       -0.6 [-2.2, +0.9]

  gate oracle - none (control)  −0.0027 [−0.0089, +0.0040]  -10%      -0.6 [-2.1, +0.9]

  input G* + gate G* - control  +0.0556 [+0.0486, +0.0628]  +197%     +12.0 [+5.2, +19.0]
  ---------------------------------------------------------------------------------------

*papfa_1, gain, GKT:* control loss 0.1111; seed SD 0.0394. Anchors: random 0.1656, kc_rate_rule 0.1524, easiest 0.1762, largest_gamma 0.0796.

**Table S32.4-sim_pfa_mix-papfa_1-gain**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              +0.0198 [−0.0363, +0.0684]  +18%      +0.5 [-0.9, +2.0]

  input G* - DP(G*)             +0.0041 [−0.0355, +0.0472]  +4%       +0.1 [-0.9, +1.3]

  gate G* - none (control)      −0.0010 [−0.0580, +0.0556]  -1%       -0.0 [-1.7, +1.7]

  gate G* - DP(G*) (control)    +0.0012 [−0.0523, +0.0548]  +1%       +0.0 [-1.6, +1.6]

  gate G* - roots (control)     +0.0028 [−0.0484, +0.0557]  +3%       +0.1 [-1.4, +1.6]

  gate G* - random (control)    −0.0247 [−0.0662, +0.0280]  -22%      -0.6 [-1.9, +0.7]

  gate G* - easy (control)      −0.0589 [−0.0892, −0.0062]  -53%      -1.5 [-3.0, -0.1]

  gate oracle - none (control)  −0.0010 [−0.0581, +0.0557]  -1%       -0.0 [-1.7, +1.6]

  input G* + gate G* - control  +0.0198 [−0.0359, +0.0685]  +18%      +0.5 [-0.8, +1.9]
  -------------------------------------------------------------------------------------

*papfa_1, target, GKT:* control loss 0.0332; seed SD 0.0025. Anchors: random 0.2343, kc_rate_rule 0.0209, easiest 0.0391, largest_gamma 0.2433.

**Table S32.4-sim_pfa_mix-papfa_1-target**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              +0.0120 [+0.0083, +0.0157]  +36%      +4.9 [+2.0, +8.0]

  input G* - DP(G*)             −0.0078 [−0.0126, −0.0029]  -23%      -3.1 [-5.9, -0.9]

  gate G* - none (control)      −0.0026 [−0.0054, +0.0003]  -8%       -1.1 [-2.4, +0.1]

  gate G* - DP(G*) (control)    +0.0006 [−0.0022, +0.0033]  +2%       +0.2 [-0.9, +1.4]

  gate G* - roots (control)     +0.0055 [+0.0005, +0.0096]  +17%      +2.2 [+0.2, +4.7]

  gate G* - random (control)    −0.0036 [−0.0070, −0.0003]  -11%      -1.5 [-3.3, -0.1]

  gate G* - easy (control)      −0.0026 [−0.0053, +0.0003]  -8%       -1.1 [-2.5, +0.1]

  gate oracle - none (control)  −0.0027 [−0.0055, +0.0002]  -8%       -1.1 [-2.5, +0.1]

  input G* + gate G* - control  +0.0053 [+0.0019, +0.0090]  +16%      +2.1 [+0.6, +4.3]
  -------------------------------------------------------------------------------------

*neural, gain, GKT:* control loss 0.1317; seed SD 0.0510. Anchors: random 0.2042, kc_rate_rule 0.2046, easiest 0.2137, largest_gamma 0.1213.

**Table S32.4-sim_pfa_mix-neural-gain**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              +0.0419 [−0.0388, +0.1046]  +32%      +0.8 [-0.6, +2.5]

  input G* - DP(G*)             −0.0001 [−0.0401, +0.0431]  -0%       -0.0 [-0.8, +0.9]

  gate G* - none (control)      −0.0038 [−0.0882, +0.0791]  -3%       -0.1 [-2.0, +1.9]

  gate G* - DP(G*) (control)    +0.0030 [−0.0718, +0.0784]  +2%       +0.1 [-1.7, +1.8]

  gate G* - roots (control)     +0.0041 [−0.0689, +0.0791]  +3%       +0.1 [-1.5, +1.8]

  gate G* - random (control)    −0.0417 [−0.0989, +0.0340]  -32%      -0.8 [-2.3, +0.6]

  gate G* - easy (control)      −0.0742 [−0.1156, +0.0013]  -56%      -1.5 [-3.0, +0.0]

  gate oracle - none (control)  −0.0040 [−0.0893, +0.0783]  -3%       -0.1 [-2.0, +1.8]

  input G* + gate G* - control  +0.0423 [−0.0310, +0.1047]  +32%      +0.8 [-0.6, +2.4]
  -------------------------------------------------------------------------------------

*neural, target, GKT:* control loss 0.0713; seed SD 0.0052. Anchors: random 0.2251, kc_rate_rule 0.0662, easiest 0.0743, largest_gamma 0.1708.

**Table S32.4-sim_pfa_mix-neural-target**

  -------------------------------------------------------------------------------------
  Comparison                    Effect                      Relative  Seed SDs         
  ----------------------------  --------------------------  --------  -----------------
  input G* - empty              −0.0063 [−0.0121, +0.0001]  -9%       -1.2 [-2.7, +0.0]

  input G* - DP(G*)             −0.0157 [−0.0241, −0.0078]  -22%      -3.0 [-5.6, -1.0]

  gate G* - none (control)      −0.0066 [−0.0110, −0.0025]  -9%       -1.3 [-2.5, -0.3]

  gate G* - DP(G*) (control)    −0.0004 [−0.0027, +0.0017]  -1%       -0.1 [-0.5, +0.3]

  gate G* - roots (control)     +0.0032 [+0.0009, +0.0055]  +5%       +0.6 [+0.1, +1.2]

  gate G* - random (control)    −0.0056 [−0.0091, −0.0015]  -8%       -1.1 [-2.1, -0.2]

  gate G* - easy (control)      −0.0066 [−0.0110, −0.0026]  -9%       -1.3 [-2.6, -0.4]

  gate oracle - none (control)  −0.0067 [−0.0110, −0.0027]  -9%       -1.3 [-2.5, -0.3]

  input G* + gate G* - control  −0.0134 [−0.0201, −0.0074]  -19%      -2.6 [-4.8, -0.9]
  -------------------------------------------------------------------------------------

*sim_dbe_mix:* not run in this release.

# S32.5 Runs of release 18.0.0

19 training runs in `runs_r32/` (`jobs_r32.txt`, `jobs_r32_gkt.txt`): the DBE-KT22 neural judge and GKT decision models (three inputs × three seeds per corpus or world).

