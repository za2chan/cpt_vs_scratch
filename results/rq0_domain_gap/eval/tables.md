## Table A. Linear probe vs simple baselines (test)

| Domain | Task | Metric | Dir | Naive / Strat. | Seasonal / Majority / Mean | Raw Linear | Best simple | vanilla_large (mean ± SD) | v3_large (mean ± SD) | vanilla vs best simple | v3 vs best simple | v3 vs vanilla [95% t-CI of Δ] |
|---|---|---|:-:|---|---|---|---|---|---|---|---|---|
| manufacturing | tep | macro_f1 | ↑ | 0.0554 | 0.0058 | 0.5792 | raw_linear | 0.9979 ± 0.0009 | 0.9978 ± 0.0029 | +72.3% | +72.3% | -0.0000 [-0.0040, +0.0039] TIE/NS |
| manufacturing | sk_chemical | macro_f1 | ↑ | 0.1420 | 0.1047 | 0.9929 | raw_linear | 0.4300 ± 0.0227 | 0.4440 ± 0.0105 | -56.7% | -55.3% | +0.0140 [-0.0188, +0.0469] TIE/NS |
| manufacturing | hydraulic_system | macro_f1 | ↑ | 0.3335 | 0.1675 | 0.9295 | raw_linear | 0.9741 ± 0.0043 | 0.9819 ± 0.0040 | +4.8% | +5.6% | +0.0078 [-0.0010, +0.0166] TIE/NS |
| manufacturing | turning_chatter | chunk_fw | ↑ | 0.3134 | 0.2240 | 0.3624 | raw_linear | 0.6696 ± 0.0336 | 0.6754 ± 0.0346 | +84.8% | +86.4% | +0.0058 [-0.0158, +0.0273] TIE/NS |
| manufacturing | samyang | mse | ↓ | 0.7780 | N/A (no clear period) | 0.6361 | raw_linear | 0.8861 ± 0.0236 | 0.7873 ± 0.0022 | -39.3% | -23.8% | -0.0987 [-0.1298, -0.0677] WIN |
| manufacturing | coal_fired_boiler | mse | ↓ | 0.6491 | N/A (no clear period) | 0.3495 | raw_linear | 0.4678 ± 0.0195 | 0.4251 ± 0.0101 | -33.8% | -21.6% | -0.0427 [-0.0591, -0.0264] WIN |
| manufacturing | mcmaster | cell_macro_mae | ↓ | — | 22.2520 | 5.2964 | raw_linear | 3.5408 ± 0.3908 | 3.2433 ± 0.2838 | +33.1% | +38.8% | -0.2975 [-0.7090, +0.1140] TIE/NS |
| general | ETTh1 | mse | ↓ | 1.2944 | 0.5122 | 0.3678 | raw_linear | 0.4023 ± 0.0068 | 0.3892 ± 0.0060 | -9.4% | -5.8% | -0.0131 [-0.0153, -0.0108] WIN |
| general | weather | mse | ↓ | 0.2591 | 0.3167 | 0.1714 | raw_linear | 0.1552 ± 0.0003 | 0.1546 ± 0.0001 | +9.4% | +9.8% | -0.0006 [-0.0011, -0.0002] WIN |
| general | exchange_rate | mse | ↓ | 0.0811 | 0.0845 | 0.0845 | naive | 0.1039 ± 0.0053 | 0.1026 ± 0.0045 | -28.1% | -26.5% | -0.0013 [-0.0073, +0.0047] TIE/NS |

## Table B. Zero-shot imputation (masked-point MSE, per-window normalized, ↓)

| Domain | Task | L | mask | n windows | Mean (0) | Linear interp | vanilla_large | v3_large | vanilla vs best simple | v3 vs best simple | Δ v3−vanilla [95% cluster-boot CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| manufacturing | tep | 512 | patch_mask: 18 of 64 patches | 50,000 | 0.9997 | 0.8482 | 0.6568 | 0.5816 | +22.6% | +31.4% | -0.0752 [-0.0764, -0.0740] |
| manufacturing | sk_chemical (L=16, 1/2 patch — excluded from averages) | 16 | 1 of 2 patches (50%) | 50,000 | 1.0022 | 2.0946 | 1.4292 | 1.5876 | -42.6% | -58.4% | +0.1584 [+0.1527, +0.1641] |
| manufacturing | hydraulic_system | 512 | patch_mask: 19 of 64 patches | 50,000 | 1.0021 | 0.9928 | 0.3759 | 0.2089 | +62.1% | +79.0% | -0.1669 [-0.1685, -0.1654] |
| manufacturing | samyang | 512 | patch_mask: 19 of 64 patches | 276 | 0.9858 | 0.5950 | 0.5913 | 0.5230 | +0.6% | +12.1% | -0.0683 [-0.0811, -0.0549] |
| manufacturing | coal_fired_boiler | 512 | patch_mask: 19 of 64 patches | 8,571 | 0.9984 | 0.0035 | 0.1128 | 0.0014 | -3106.7% | +59.8% | -0.1114 [-0.1140, -0.1090] |
| manufacturing | mcmaster | 512 | imputation_eval random30 masks (19 of 64) | 14,009 | 1.0004 | 0.6688 | 0.6570 | 0.5192 | +1.8% | +22.4% | -0.1378 [-0.1397, -0.1369] |
| manufacturing | turning_chatter | 512 | patch_mask: 19 of 64 patches | 16,992 | 1.0013 | 0.8496 | 0.4487 | 0.2617 | +47.2% | +69.2% | -0.1870 [-0.1905, -0.1833] |
| general | ETTh1 | 512 | patch_mask: 19 of 64 patches | 19,495 | 0.9992 | 0.9345 | 0.5819 | 0.4488 | +37.7% | +52.0% | -0.1331 [-0.1352, -0.1311] |
| general | weather | 512 | patch_mask: 19 of 64 patches | 50,000 | 1.0035 | 0.2066 | 0.2980 | 0.1750 | -44.2% | +15.3% | -0.1229 [-0.1245, -0.1215] |
| general | exchange_rate | 512 | patch_mask: 19 of 64 patches | 11,376 | 1.0076 | 0.1364 | 0.2227 | 0.1179 | -63.2% | +13.6% | -0.1048 [-0.1068, -0.1027] |

McMaster by channel — voltage: mean 1.0033, linear 0.5929, vanilla 0.6055, v3 0.4654; current: mean 0.9975, linear 0.7451, vanilla 0.7088, v3 0.5731

## Table C. Domain-gap summary (relative gain of vanilla_large over the best simple baseline, %)

| Evaluation | Domain | n tasks | mean | median | min | max | tasks where vanilla beats best simple |
|---|---|---|---|---|---|---|---|
| Linear probe | general | 3 | -9.4 | -9.4 | -28.1 | +9.4 | 1/3 |
| Linear probe | manufacturing | 7 | +9.3 | +4.8 | -56.7 | +84.8 | 4/7 |
| Zero-shot imputation (excl. sk_chemical) | general | 3 | -23.2 | -44.2 | -63.2 | +37.7 | 1/3 |
| Zero-shot imputation (excl. sk_chemical) | manufacturing | 6 | -495.4 | +12.2 | -3106.7 | +62.1 | 5/6 |

## Table D. Manufacturing: does v3 widen the gap? (relative gain over best simple baseline, %; Δ = v3 − vanilla)

| Task | eval | vanilla vs best simple | v3 vs best simple | gap change (pp) | v3 vs vanilla | verdict |
|---|---|---|---|---|---|---|
| tep | LP | +72.3% | +72.3% | -0.0 | -0.0% | TIE/NS |
| sk_chemical | LP | -56.7% | -55.3% | +1.4 | +3.3% | TIE/NS |
| hydraulic_system | LP | +4.8% | +5.6% | +0.8 | +0.8% | TIE/NS |
| turning_chatter | LP | +84.8% | +86.4% | +1.6 | +0.9% | TIE/NS |
| samyang | LP | -39.3% | -23.8% | +15.5 | +11.1% | WIN |
| coal_fired_boiler | LP | -33.8% | -21.6% | +12.2 | +9.1% | WIN |
| mcmaster | LP | +33.1% | +38.8% | +5.6 | +8.4% | TIE/NS |
| tep | Imputation | +22.6% | +31.4% | +8.9 | +11.5% | WIN |
| sk_chemical (L=16) | Imputation | -42.6% | -58.4% | -15.8 | -11.1% | LOSS |
| hydraulic_system | Imputation | +62.1% | +79.0% | +16.8 | +44.4% | WIN |
| samyang | Imputation | +0.6% | +12.1% | +11.5 | +11.5% | WIN |
| coal_fired_boiler | Imputation | -3106.7% | +59.8% | +3166.5 | +98.7% | WIN |
| mcmaster | Imputation | +1.8% | +22.4% | +20.6 | +21.0% | WIN |
| turning_chatter | Imputation | +47.2% | +69.2% | +22.0 | +41.7% | WIN |
