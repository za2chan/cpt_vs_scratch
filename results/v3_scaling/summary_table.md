# final_retrain_v3 vs Public MOMENT (7 Downstream Tasks)

- Table 7 tasks (5: tep, sk_chemical, hydraulic_system, samyang, coal_fired_boiler): 5 head seeds (42–46), 95% t-CI over seeds.
- Turning Chatter (1): Q2 nested_cv (deterministic L2 LogisticRegression), 95% t-CI over 10 CV repeats.
- McMaster Battery SOC (1): deterministic closed-form Ridge LOCO over 3 cells (m1000, m448-N, m80); mean = cell_macro_mae, paired CI over 3 cells (note: n=3).

## MOMENT-1-large (`v3_large` vs `vanilla_large`)

| Task | Metric | Dir | n | Public MOMENT (mean ± SD) | v3 (mean ± SD) | Δ (v3 - Pub) [95% CI] | Rel Gain | 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| tep | macro_f1 | ↑ | 5 | 0.9979 ± 0.0009 | 0.9978 ± 0.0029 | -0.0000 [-0.0040, +0.0039] | -0.00% | **TIE/NS** |
| sk_chemical | macro_f1 | ↑ | 5 | 0.4300 ± 0.0227 | 0.4440 ± 0.0105 | +0.0140 [-0.0188, +0.0469] | +3.27% | **TIE/NS** |
| hydraulic_system | macro_f1 | ↑ | 5 | 0.9741 ± 0.0043 | 0.9819 ± 0.0040 | +0.0078 [-0.0010, +0.0166] | +0.80% | **TIE/NS** |
| turning_chatter | chunk_fw | ↑ | 10 | 0.6696 ± 0.0336 | 0.6754 ± 0.0346 | +0.0058 [-0.0158, +0.0273] | +0.86% | **TIE/NS** |
| samyang | mse | ↓ | 5 | 0.8861 ± 0.0236 | 0.7873 ± 0.0022 | -0.0987 [-0.1298, -0.0677] | +11.14% | **WIN** |
| coal_fired_boiler | mse | ↓ | 5 | 0.4678 ± 0.0195 | 0.4251 ± 0.0101 | -0.0427 [-0.0591, -0.0264] | +9.14% | **WIN** |
| mcmaster | cell_macro_mae | ↓ | 3 | 3.5408 ± 0.3908 | 3.2433 ± 0.2838 | -0.2975 [-0.7090, +0.1140] | +8.40% | **TIE/NS** |

- Raw point-estimate wins: **6/7** | 95% CI: **2 WIN / 5 TIE(NS) / 0 LOSS**

## MOMENT-1-base (`v3_base` vs `vanilla_base`)

| Task | Metric | Dir | n | Public MOMENT (mean ± SD) | v3 (mean ± SD) | Δ (v3 - Pub) [95% CI] | Rel Gain | 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| tep | macro_f1 | ↑ | 5 | 0.9980 ± 0.0007 | 0.9964 ± 0.0010 | -0.0016 [-0.0024, -0.0007] | -0.16% | **LOSS** |
| sk_chemical | macro_f1 | ↑ | 5 | 0.4771 ± 0.0328 | 0.4066 ± 0.0155 | -0.0705 [-0.1298, -0.0112] | -14.77% | **LOSS** |
| hydraulic_system | macro_f1 | ↑ | 5 | 0.9786 ± 0.0022 | 0.9813 ± 0.0011 | +0.0027 [-0.0001, +0.0054] | +0.27% | **TIE/NS** |
| turning_chatter | chunk_fw | ↑ | 10 | 0.6976 ± 0.0259 | 0.6784 ± 0.0286 | -0.0192 [-0.0312, -0.0072] | -2.75% | **LOSS** |
| samyang | mse | ↓ | 5 | 0.8256 ± 0.0227 | 0.8704 ± 0.0554 | +0.0448 [-0.0358, +0.1254] | -5.43% | **TIE/NS** |
| coal_fired_boiler | mse | ↓ | 5 | 0.4070 ± 0.0029 | 0.4084 ± 0.0012 | +0.0014 [-0.0011, +0.0039] | -0.34% | **TIE/NS** |
| mcmaster | cell_macro_mae | ↓ | 3 | 3.3596 ± 0.3186 | 3.3093 ± 0.2914 | -0.0503 [-0.2897, +0.1891] | +1.50% | **TIE/NS** |

- Raw point-estimate wins: **2/7** | 95% CI: **0 WIN / 4 TIE(NS) / 3 LOSS**

## MOMENT-1-small (`v3_small` vs `vanilla_small`)

| Task | Metric | Dir | n | Public MOMENT (mean ± SD) | v3 (mean ± SD) | Δ (v3 - Pub) [95% CI] | Rel Gain | 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| tep | macro_f1 | ↑ | 5 | 0.9976 ± 0.0011 | 0.9963 ± 0.0018 | -0.0013 [-0.0038, +0.0012] | -0.13% | **TIE/NS** |
| sk_chemical | macro_f1 | ↑ | 5 | 0.4702 ± 0.0076 | 0.4250 ± 0.0419 | -0.0451 [-0.1060, +0.0157] | -9.60% | **TIE/NS** |
| hydraulic_system | macro_f1 | ↑ | 5 | 0.9752 ± 0.0018 | 0.9757 ± 0.0031 | +0.0005 [-0.0055, +0.0065] | +0.05% | **TIE/NS** |
| turning_chatter | chunk_fw | ↑ | 10 | 0.6975 ± 0.0318 | 0.6850 ± 0.0204 | -0.0125 [-0.0305, +0.0055] | -1.80% | **TIE/NS** |
| samyang | mse | ↓ | 5 | 0.8579 ± 0.0116 | 0.8263 ± 0.0700 | -0.0315 [-0.1176, +0.0545] | +3.68% | **TIE/NS** |
| coal_fired_boiler | mse | ↓ | 5 | 0.4227 ± 0.0009 | 0.4151 ± 0.0049 | -0.0076 [-0.0131, -0.0021] | +1.80% | **WIN** |
| mcmaster | cell_macro_mae | ↓ | 3 | 3.4510 ± 0.2686 | 3.5085 ± 0.2654 | +0.0575 [-0.0048, +0.1197] | -1.67% | **TIE/NS** |

- Raw point-estimate wins: **3/7** | 95% CI: **1 WIN / 6 TIE(NS) / 0 LOSS**
