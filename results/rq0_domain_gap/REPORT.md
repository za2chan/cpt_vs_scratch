# RQ0 도메인 갭 검증 — vanilla MOMENT-1-large vs 제조 CPT(v3_large) vs 단순 기준선

작성 2026-11-22 · 코드/원본 결과: 이 디렉토리 (`scripts/`, `results/`, `logs/`) · 기존 디렉토리는 읽기/import만 함

## 0. 한 줄 결론

- **1단계(Domain Gap)는 "부분적으로만" 지지된다.** 같은 지표(MSE)로 비교 가능한 forecasting Linear Probe만 보면, vanilla_large의 MSE는 최고 단순 기준선 대비 일반 도메인에서 기하평균 **1.08배**(3개 중 1개 승), 제조 도메인에서 **1.37배**(2개 중 0개 승)로 제조에서 더 크게 뒤진다. 그러나 7개 전체로 보면 분류 과제(TEP, Turning Chatter, Hydraulic)에서는 vanilla가 raw 선형 기준선을 크게 이기고, sk_chemical에서는 raw 선형(0.993)에 대패(0.430)하는 등 과제 의존성이 크다. 일반 3개도 vanilla가 기준선을 이기는 곳은 weather 하나뿐이라, "일반 도메인에서는 잘 되는데 제조에서만 안 된다"는 깔끔한 대비는 아니다.
- **2단계(제조 CPT 필요성)는 Linear Probe에서 약하게, Zero-shot Imputation에서 강하게 지지되지만 imputation 이득은 제조 특이적이지 않다.** v3_large는 LP 7개 중 2개(samyang, boiler)에서만 95% CI로 유의하게 좋아졌고(나머지 5개 TIE), 그 두 과제에서도 **여전히 Raw Linear(Ridge)보다 MSE가 22–24% 나쁘다** (samyang은 Naive persistence 0.778보다도 약간 나쁨, 0.787). Imputation은 제조 6/7에서 유의하게 개선(sk_chemical L=16만 악화)되지만, **일반 도메인 3개에서도 비슷한 크기(−0.10~−0.13 MSE)로 개선**되어 "제조 데이터라서"가 아니라 복원 헤드/재구성 목적 자체가 추가 학습된 효과일 가능성이 크다.
- 즉, 현재 수치만으로 RQ0 주장을 쓰려면 "범용 TSFM이 단순 선형 기준선을 못 이기는 제조 forecasting 과제가 있다"와 "CPT가 그 격차를 줄이지만 닫지는 못한다"까지가 데이터가 지지하는 범위다.

## 1. 실험 설정 요약

| 항목 | 내용 |
|---|---|
| 모델 | `vanilla_large` = AutonLab/MOMENT-1-large @ `ca58581b…`; `v3_large` = `final_retrain_v3/.../kamp_awesome_final_v3_nomax_large/checkpoint_moment_joint_final.pth` (복원 헤드 포함, strict load) |
| 제조 LP | 기존 `final_retrain_v3_eval` 결과 그대로 인용 (Table 7 Linear Head 5 seeds / TC Q2 nested_cv 10 reps / McMaster LOCO Ridge) |
| 제조 기준선 | `run_eval_tuned.prepare_task`로 동일 split·정규화 재생성, Table-7 5개 과제는 저장된 `ground_truth.npy` (vanilla_large·v3_large × 5 seeds 전부)와 **assert 일치**; McMaster는 셀별 test n 일치, TC는 저장된 OOF에서 chunk_fw 재현 assert |
| 일반 도메인 | Autoformer split (ETTh1 12/4/4개월, weather·exchange 70/10/20), train 통계 표준화, channel-independent, seq 512 → H 96 |
| 일반 LP | `run_eval_tuned.fit_head/evaluate/build_head`를 그대로 쓰고 DataLoader만 GPU 상주 버전으로 교체 (`scripts/probe_lib.py`). **재현 검증: samyang vanilla_large를 다시 돌려 선택 LR/bs, best epoch, 5 seed test MSE가 저장값과 완전 일치(차이 0.0)** — `results/probe_repro_check_samyang_vanilla_large.json` |
| 일반 LP 서브샘플 | train ≤64k, val ≤24k (origin×channel)로 origin stride; weather만 해당(train stride 12, val stride 5). test는 전 origin (weather 219,324 샘플) |
| Imputation | `imputation_eval`과 동일 forward (윈도우 정규화 → `model(x_enc, input_mask, mask)` → 마스킹 지점 MSE), 사전학습 복원 헤드 그대로, `patch_mask` random30 (19/64; TEP 500-길이는 18/62 = v3 규칙), sk_chemical은 1/2 패치 |
| Imputation 윈도우 | 각 과제 test split 입력 윈도우를 채널별로; 상수 윈도우 제거 후 50,000 초과 시 `SeedSequence([20261122, task_tag, 0])`로 50,000개 서브샘플 (tep, sk_chemical, hydraulic, weather). McMaster는 `imputation_eval`의 윈도우·마스크 그대로 (전압 7,022 + 전류 6,987) |

기준선 정의:
- Forecasting: Naive = 마지막 관측값 유지. Seasonal Naive = 일반 도메인은 지정 lag(24/144/5); 제조는 train 윈도우 ACF의 local max ≥ 0.3일 때만 적용하는 사전 규칙 → **samyang(최대 ACF 0.089 @ lag 94), boiler(−0.077 @ 297) 모두 명확한 주기 없음 → N/A**. (참고: samyang lag 96 seasonal naive MSE 1.799.) Raw Linear = 512 lookback Ridge, plain / NLinear식(마지막 값 빼기) 두 변형 × α 17개를 val MSE로 선택.
- 분류: Stratified(1000회 시뮬레이션 평균) / Majority, Raw Linear = 표준화 후 one-hot Ridge(RidgeClassifier), α는 val macro-F1로 선택. Turning chatter는 Q2 nested_cv와 같은 L2 LogisticRegression(평탄화 8×512 raw).
- McMaster: Mean predictor(fit 평균 SOC), Raw Linear = `fe_heads.mcmaster` 동일 Ridge LOCO, 특징 [v_last, v_mean, raw 전압 512, raw 전류 512].
- Imputation: Mean(0 예측), Linear interpolation (`imputation_eval` 규칙).

## 2. 결과 표 (자동 생성: `scripts/50_aggregate.py` → `results/tables.md`)

상대 이득(%) = 낮을수록 좋은 지표는 (기준 − 모델)/기준, 높을수록 좋은 지표는 (모델 − 기준)/기준. "best simple" = 해당 과제의 단순 기준선 중 최고값.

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

### 보조 요약: MSE 비율(모델/최고 단순 기준선)의 기하평균 — 극단값에 덜 민감

| 평가 | 도메인 | vanilla_large | v3_large | 과제별 비율 (vanilla) |
|---|---|---|---|---|
| Forecasting LP | 일반 (3) | 1.083 | 1.065 | ETTh1 1.094 / weather 0.906 / exchange 1.281 |
| Forecasting LP | 제조 (2) | 1.365 | 1.227 | samyang 1.393 / boiler 1.338 |
| Imputation | 일반 (3) | 1.136 | 0.706 | ETTh1 0.623 / weather 1.442 / exchange 1.632 |
| Imputation | 제조 (6, sk 제외) | 1.301 | 0.480 | tep 0.774 / hyd 0.379 / samyang 0.994 / boiler 32.07 / mcmaster 0.982 / TC 0.528 |

(Table C의 제조 imputation 평균 −495%는 boiler 한 과제(−3107%) 때문이며 의미 있는 요약이 아님 — 중앙값 +12.2% 또는 위 기하평균을 볼 것.)

## 3. 해석

### 3.1 1단계 — Domain Gap (vanilla_large vs 단순 기준선)

**지지하는 근거**
- Forecasting LP: 제조 2개 모두에서 vanilla가 Raw Linear보다 MSE 34–39% 나쁘고, samyang은 Naive persistence(0.778)보다도 나쁨(0.886). 일반 도메인에서는 최고 기준선 대비 −9%(ETTh1), +9%(weather), −28%(exchange; Naive 대비)로 격차가 평균적으로 작다 (기하평균 비 1.08 vs 1.37).
- Zero-shot imputation: 제조 boiler에서 vanilla는 선형보간(0.0035)보다 32배 나쁘고(0.113), samyang·McMaster에서도 선형보간과 사실상 동률(+0.6%, +1.8%).

**반대·혼재 근거 (투명하게)**
- 분류 과제는 raw 선형 기준선이 약해서 vanilla가 크게 이긴다: TEP 0.998 vs 0.579, Turning Chatter 0.670 vs 0.362, Hydraulic 0.974 vs 0.930, McMaster MAE 3.54 vs 5.30. LP 7개 전체 평균 이득은 제조(+9.3%)가 일반(−9.4%)보다 오히려 높다. 즉 "제조 전이 한계"는 과제 유형(특히 forecasting)에 한정된다.
- **sk_chemical: Raw Linear macro-F1 0.993 vs vanilla 0.430 / v3 0.444.** 길이 16 윈도우에서 MOMENT의 윈도우별 RevIN이 채널의 절대 레벨(공정 상태 정보)을 제거하는 것이 원인으로 보인다 (raw ridge는 표준화된 레벨을 그대로 씀). 이건 "도메인 갭"이라기보다 입력 정규화/길이 설계의 한계이며 CPT로도 해결되지 않았다.
- 일반 도메인에서도 vanilla는 3개 중 weather만 기준선을 이긴다(imputation도 ETTh1만). 일반 도메인이 "잘 되는 기준점" 역할을 충분히 하지 못한다.
- 교란 요인: ETTh1/weather/exchange는 Time-series Pile에 포함된 데이터셋(MOMENT는 train split만 사전학습에 사용)이므로, "일반 도메인"은 vanilla 입장에서 사전학습 분포 내(in-distribution) 데이터다. *(정정: 기존에 v3 CPT도 Pile 20% replay를 사용했다고 적었으나 이는 오기이며, `v3`의 `train_config.json`에서 `data_source="awesome"`이라 `use_pile=False`였고 `pile_ratio: 0.2`는 미사용 기본값이다. 즉 `v3`는 100% 순수 제조 데이터로만 CPT를 수행했다.)*

### 3.2 2단계 — 제조 CPT(v3_large)의 필요성

**Linear Probe**
- 유의한 개선은 forecasting 2개뿐: samyang −0.099 MSE [−0.130, −0.068] (+11.1%), boiler −0.043 [−0.059, −0.026] (+9.1%). 최고 단순 기준선 대비 격차가 −39%→−24%, −34%→−22%로 **좁혀졌지만 역전되지 않았다** — v3도 두 과제에서 Raw Linear보다 나쁘고, samyang은 Naive(0.778)와 비슷한 수준(0.787).
- 분류 4개와 McMaster는 TIE/NS (TEP는 천장, sk_chemical은 RevIN 한계, hydraulic +0.8%, TC +0.9%, McMaster +8.4%이나 n=3 셀로 CI 넓음).
- 일반 도메인 LP에서도 v3가 vanilla보다 약간 좋거나 같다 (ETTh1 −0.013 유의, weather −0.0006 유의, exchange NS). → **망각은 없었다**는 긍정적 신호이지만, 동시에 v3의 LP 이득이 제조 특이적이라는 주장은 약해진다 (ETTh1 개선 폭 3.3% vs 제조 9–11%로 크기 차이는 있음).

**Zero-shot Imputation**
- 제조 6/7에서 v3가 유의하게 개선 (클러스터 부트스트랩 CI 모두 0 미포함): TC −0.187, hydraulic −0.167, McMaster −0.138, boiler −0.111 (선형보간 0.0035보다도 좋은 0.0014로 역전), TEP −0.075, samyang −0.068. 최고 단순 기준선 대비 기하평균 비가 1.30 → 0.48.
- **sk_chemical(L=16, 1/2 패치)은 악화** (1.429 → 1.588, 둘 다 Mean 1.002보다 나쁨). 극단적으로 짧은 입력이라 별도 표기.
- **그러나 일반 도메인 3개에서도 같은 크기로 개선**: ETTh1 −0.133, weather −0.123, exchange −0.105 (기하평균 비 1.14 → 0.71). 개선 폭(제조 중앙값 ≈ −0.12 vs 일반 ≈ −0.12)이 비슷하므로, imputation 이득을 "제조 CPT의 필요성" 근거로 쓰기는 어렵다. 공개 MOMENT 복원 헤드가 이 forward 설정에서 원래 약하다는 기존 관찰(`imputation_eval`: 공개 small 복원 헤드가 평균 예측보다 나쁨)과도 일치한다 — 추가 재구성 학습 자체의 효과일 수 있다.

### 3.4 추가 실험 — sk_chemical: RevIN 유지 + 윈도우 평균·표준편차 concat (`scripts/60_sk_revin_stats.py`)
백본 RevIN은 그대로 두고, RevIN이 지운 채널별 윈도우 평균·log 표준편차(`model.normalizer.mean/stdev`, train 통계로 z-score)를 임베딩 뒤에 붙여 같은 Table-7 헤드(LR 9×bs 2, 5 seeds)로 학습. `emb` 변형은 저장값과 5 seed 모두 차이 0으로 재현.

| 변형 | 입력 차원 | vanilla_large macro-F1 | v3_large macro-F1 |
|---|---|---|---|
| emb (기존) | 51,200 | 0.430 ± 0.023 | 0.444 ± 0.011 |
| emb + stats | 51,300 | 0.816 ± 0.033 | 0.795 ± 0.036 |
| stats only (대조군) | 100 | 0.995 ± 0.001 | 0.995 ± 0.001 |
| (참고) Raw Linear | 800 | 0.993 | |

- 통계를 붙이면 0.43 → 0.82로 크게 오르므로 원인이 RevIN의 레벨 정보 제거라는 해석은 확인됨.
- 그러나 **통계만 쓴 100차원 헤드(0.995)가 emb+stats(0.80–0.82)보다 높다.** 임베딩은 정보를 더하지 않고 오히려 51k차원 잡음으로 헤드를 과적합시킨다 (val 0.71–0.77 vs 0.95). L=16 윈도우는 train 표준화 단위로 표준편차 중앙값 0.09, 7%가 std<1e-3인 거의 평탄한 구간이라 RevIN 이후 모양 정보가 거의 잡음이다.
- v3 ≈ vanilla (emb+stats는 v3가 약간 낮음, seed SD 범위 내). sk_chemical은 TSFM 표현이 아니라 채널 레벨로 풀리는 과제이므로 도메인 갭/CPT 근거 과제로 쓰기 어렵다.

### 3.5 추가 실험 — MOMENT-1-small 3종 Zero-shot Imputation 비교 (`scripts/41_imputation_small.py`)
기존 `data/imputation/` 윈도우·마스크·기준선과 `scripts/40_imputation.py`의 `se_batch`를 100% 동일하게 적용해 `AutonLab/MOMENT-1-small` (`411e2882…`) 기반 3종(`vanilla_small`, 순수 제조 2 epochs `v3_small`, 65-domain 순수 제조 CPT 64k `a1_small_64k`)을 추가 평가했다 (`results/imputation/{vanilla_small,v3_small,a1_small_64k}.npz`, 전 모델 `strict=True` 로드 및 `base["count"]` 일치 assert 통과).

#### 10개 과제별 Masked MSE (per-window normalized, ↓; 참고로 large 2종 병기)

| Domain | Task | Mean (0) | Linear interp | vanilla_small | v3_small | a1_small_64k | (참고) vanilla_large | (참고) v3_large |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| manufacturing | tep | 0.9997 | 0.8482 | 1.3885 | 0.6008 | 0.5749 | 0.6568 | 0.5816 |
| manufacturing | hydraulic_system | 1.0021 | 0.9928 | 1.6220 | 0.2334 | 0.1809 | 0.3759 | 0.2089 |
| manufacturing | samyang | 0.9858 | 0.5950 | 1.3956 | 0.5434 | 0.5204 | 0.5913 | 0.5230 |
| manufacturing | coal_fired_boiler | 0.9984 | 0.0035 | 1.3175 | 0.0037 | 0.0018 | 0.1128 | 0.0014 |
| manufacturing | mcmaster | 1.0004 | 0.6688 | 1.3936 | 0.5446 | 0.5248 | 0.6570 | 0.5192 |
| manufacturing | turning_chatter | 1.0013 | 0.8496 | 1.4307 | 0.3198 | 0.2075 | 0.4487 | 0.2617 |
| manufacturing | sk_chemical *(L=16, 별도)* | 1.0022 | 2.0946 | 1.7250 | 1.4923 | 1.7019 | 1.4292 | 1.5876 |
| general | ETTh1 | 0.9992 | 0.9345 | 1.3961 | 0.4874 | 0.4358 | 0.5819 | 0.4488 |
| general | weather | 1.0035 | 0.2066 | 1.3325 | 0.1827 | 0.1751 | 0.2980 | 0.1750 |
| general | exchange_rate | 1.0076 | 0.1364 | 1.3435 | 0.1215 | 0.1188 | 0.2227 | 0.1179 |

- McMaster 채널별 — voltage: mean 1.0033, linear 0.5929, `vanilla_small` 1.3942, `v3_small` 0.4880, `a1_small_64k` 0.4717 (`vanilla_large` 0.6055, `v3_large` 0.4654); current: mean 0.9975, linear 0.7451, `vanilla_small` 1.3930, `v3_small` 0.6015, `a1_small_64k` 0.5783 (`vanilla_large` 0.7088, `v3_large` 0.5731).
- 전 10개 과제에서 `v3_small` 및 `a1_small_64k`의 Δ(vs `vanilla_small`) 95% cluster-bootstrap CI는 모두 0 미만(유의 개선).

#### 제조 6개(`sk_chemical` 제외) vs 일반 3개 기하평균 비교

| 도메인 | 지표 | vanilla_small | v3_small | a1_small_64k | (참고) vanilla_large | (참고) v3_large |
|---|---|---:|---:|---:|---:|---:|
| 제조 (6개) | 기하평균 MSE | 1.4217 | 0.1915 | 0.1476 | 0.4115 | 0.1518 |
| 제조 (6개) | 기하평균 (모델 / 최고 단순 기준선) | 4.4946 | 0.6054 | 0.4666 | 1.3009 | 0.4798 |
| 제조 (6개) | 기하평균 (모델 / vanilla) | 1.0000 | 0.1347 (−86.5%) | 0.1038 (−89.6%) | 1.0000 | 0.3688 (−63.1%) |
| 일반 (3개) | 기하평균 MSE | 1.3571 | 0.2212 | 0.2085 | 0.3380 | 0.2100 |
| 일반 (3개) | 기하평균 (모델 / 최고 단순 기준선) | 4.5616 | 0.7435 | 0.7008 | 1.1360 | 0.7058 |
| 일반 (3개) | 기하평균 (모델 / vanilla) | 1.0000 | 0.1630 (−83.7%) | 0.1536 (−84.6%) | 1.0000 | 0.6213 (−37.9%) |

#### 핵심 확인 포인트 해석
1. **`vanilla_small`은 일반 3개에서도 평균 예측(`≈1.0`)보다 크게 나쁘다 (제조 특이적 붕괴가 아님).**
   - 일반 3개 모두 1.33–1.40(`ETTh1` 1.396, `weather` 1.333, `exchange_rate` 1.344; 기하평균 MSE **1.357**, 최고 단순 기준선 대비 **4.56배**)으로, 제조 6개(1.32–1.62; 기하평균 MSE **1.422**, 최고 단순 기준선 대비 **4.49배**)와 거의 동일한 수준으로 무너진다.
   - 반면 `vanilla_large`는 L=512 9개 과제 전부에서 평균 예측(`1.0`)보다 좋다(제조 0.412, 일반 0.338). 즉 `vanilla_small`의 zero-shot imputation 붕괴는 제조 도메인 갭이 아니라 공개 `MOMENT-1-small` 복원 헤드 자체의 전 도메인 공통 결함(또는 forward 정렬 문제)이다.
2. **순수 제조 CPT(`v3_small`, `a1_small_64k`)는 1차적으로는 일반 3개에서도 거의 같은 폭으로 개선되지만, CPT 스케일업(`v3_small → a1_small_64k`) 단계에서는 제조에서 뚜렷하게 더 크게 개선된다.**
   - **1차 복구 (`vanilla_small → v3_small / a1_small_64k`)**: Pile replay 없이 100% 순수 제조 데이터만 학습했는데도 일반 3개의 기하평균 MSE가 `1.357 → 0.221 (−83.7%)` / `0.209 (−84.6%)`로 급감하며 일반 3개 전부에서 선형보간을 이기고 `v3_large` (`0.210`)와 동등해진다. 제조 6개 개선 폭(`−86.5%` / `−89.6%`)과 비교해 1차 폭락 복구의 대부분은 도메인 무관한 복원 헤드 정상화 효과다.
   - **제조 특화 이득 (`v3_small → a1_small_64k` 및 기준선 대비 비율)**: 복원 헤드가 정상화된 이후 65-domain 순수 제조 CPT를 64k까지 확장하면, **제조 6개 기하평균 MSE는 22.9% 추가 감소**(`0.1915 → 0.1476`, 특히 `boiler` 0.0037→0.0018, `turning_chatter` 0.3198→0.2075, `hydraulic_system` 0.2334→0.1809)해 `v3_large` (`0.1518`)까지 앞지르는 반면, **일반 3개는 5.7% 추가 감소**(`0.2212 → 0.2085`)에 그친다. 최고 단순 기준선 대비 기하평균 비율도 `a1_small_64k`에서 제조 **0.467** vs 일반 **0.701**로 제조 우위가 분명하다.

### 3.6 추가 실험 — MOMENT-1-small 3종 일반 도메인 Forecasting LP (망각 검증, `scripts/31_general_forecast_small.py`)
`scripts/30_general_forecast.py`와 100% 동일한 Autoformer split·표준화·서브샘플링·Table-7 튜닝 그리드·5 seeds 프로토콜로 일반 3개 과제에서 인코더 표현 수준의 망각 여부를 검증했다 (`results/general_forecast/{ETTh1,weather,exchange_rate}__{vanilla_small,v3_small,a1_small_64k}.json`).

| Task | Best simple | `vanilla_small` | `v3_small` | `a1_small_64k` | `v3_small − vanilla_small` [95% t-CI] | `a1_small_64k − vanilla_small` [95% t-CI] | *(참고)* `vanilla_large` / `v3_large` |
|---|---:|---:|---:|---:|---|---|---|
| `ETTh1` | 0.3678 | 0.3901 ± 0.0023 | 0.3810 ± 0.0019 | **0.3789 ± 0.0007** | −0.0092 [−0.0137, −0.0046] **WIN** (+2.3%) | −0.0112 [−0.0148, −0.0077] **WIN** (+2.9%) | 0.4023 / 0.3892 |
| `weather` | 0.1714 | 0.1540 ± 0.0010 | **0.1532 ± 0.0015** | 0.1557 ± 0.0002 | −0.0008 [−0.0020, +0.0005] TIE/NS (+0.5%) | +0.0017 [+0.0005, +0.0029] **LOSS** (−1.1%) | 0.1552 / 0.1546 |
| `exchange_rate` | 0.0811 | 0.0981 ± 0.0021 | 0.0975 ± 0.0032 | **0.0958 ± 0.0024** | −0.0006 [−0.0022, +0.0010] TIE/NS (+0.6%) | −0.0023 [−0.0056, +0.0009] TIE/NS (+2.4%) | 0.1039 / 0.1026 |
| **기하평균 (/ best simple)** | 1.000 | 1.0486 | 1.0364 | **1.0339** | 기하평균 (/ `vanilla_small`): **0.9884 (+1.2%)** | 기하평균 (/ `vanilla_small`): **0.9859 (+1.4%)** | 1.0827 / 1.0651 |

- **결론 (망각 여부)**: Pile replay 없는 100% 순수 제조 CPT에서도 **catastrophic forgetting은 일어나지 않는다.**
  - `v3_small` (2 epochs, `lr=1e-5`): 3개 중 악화 0건 (`ETTh1` 유의 개선, `weather`/`exchange_rate` 동률, 기하평균 +1.2% 개선).
  - `a1_small_64k` (64k steps, `lr=1e-3`): 높은 학습률로 장기 CPT를 수행했음에도 `ETTh1`은 `v3_small`보다도 더 개선되고(`−0.0021` WIN), `exchange_rate`도 수치상 개선되며, 일반 3개 기하평균은 `vanilla_small` 대비 **+1.4% 개선**된다. 다만 `weather`에서만 아주 미세한 통계적 악화(`+0.0017`, −1.1%)가 관측되지만 절대 MSE(`0.1557`)는 여전히 Raw Linear(`0.1714`)를 크게 이기며 `vanilla_large`(`0.1552`) 수준을 유지한다.

### 3.3 논문 서술에 대한 제안
1. RQ0의 1단계는 "제조 forecasting 과제에서 범용 TSFM LP가 단순 선형 기준선보다 나쁘다(제조 2/2, 일반 1/3 대비 격차 확대)"로 범위를 좁히는 것이 안전하다. 분류 과제는 raw 선형 기준선이 약해 갭 근거가 되지 않는다.
2. 2단계는 "CPT가 제조 forecasting 격차를 유의하게 줄이지만 닫지 못한다"로 기술하고, imputation 이득은 일반 도메인에서도 나타난다는 점을 대조군으로 함께 보고해야 한다.
3. sk_chemical은 별도 한계로 기술 (RevIN/짧은 입력). 단순 선형 기준선이 0.99를 내는 과제에서 TSFM이 0.43인 점은 리뷰어가 반드시 짚을 지점.
4. 강한 제조 주장을 원하면, (a) Pile에 없는 일반 도메인 대조군, (b) RevIN off 또는 레벨 특징 결합 LP, (c) forecasting 과제 추가가 필요해 보인다.

## 4. 주의·한계
- 일반 LP의 weather는 train/val을 stride 서브샘플(63,504 / 21,735 샘플). Raw Linear는 같은 서브샘플로 학습(주 결과), 전체 train 학습 시 0.1700 (서브샘플 0.1714) — 결론 불변.
- Raw Linear α가 grid 끝에 걸린 경우: boiler (α=1e-3, 최소값), exchange_rate (NLinear, α=1e5 최대값 → 사실상 Naive). boiler는 더 작은 α에서 더 좋아질 여지가 있으므로 기준선이 보수적(약한 쪽)일 수 있다.
- 일반 도메인 forecasting 기준선 수치는 문헌과 정합: ETTh1 Raw Linear 0.368 (DLinear-336 문헌 0.375), weather 0.171 (0.176), exchange Naive 0.081 (Repeat 0.081). vanilla ETTh1 LP 0.402 (MOMENT 논문 LP 0.387).
- Imputation 정규화는 `imputation_eval`과 같이 윈도우 전체(마스킹 지점 포함) 평균·표준편차로 함 → Mean 기준선 ≈ 1.0.
- McMaster LP는 n=3 셀이라 CI 의미 제한. Turning chatter 기준선 SD는 10 CV 반복 기준.
- GPU는 동시에 돌던 학습 작업(train_125.py, ~49 GB)과 공유해서 실행함.

## 5. 재실행
```bash
cd /mnt/workspace/jaechan_lee/project/rq0_domain_gap_eval && source env.sh
python scripts/10_mfg_baselines.py                 # 제조 7개 기준선 (TC nested_cv ≈ 6 min @ 20 jobs)
python scripts/20_probe_repro_check.py samyang vanilla_large   # GPU 프로브 재현 검증
python scripts/30_general_forecast.py baselines     # 일반 3개 기준선
python scripts/30_general_forecast.py probe all     # vanilla/v3 × 3 LP (≈ 43 min)
python scripts/31_general_forecast_small.py probe all  # MOMENT-1-small 3종 × 3 LP
python scripts/40_imputation.py build && python scripts/40_imputation.py run   # ≈ 6 min GPU
python scripts/41_imputation_small.py run                                       # MOMENT-1-small 3종 (≈ 1 min GPU)
python scripts/50_aggregate.py                      # results/tables.md, gains.csv, imputation_summary.csv
```
원본: `results/mfg_baselines/*.json`, `results/general_forecast/*` (per-window MSE npz 포함), `results/imputation/*.npz` (윈도우별 SE), `data/imputation/` (윈도우·마스크·기준선 SE, `windows_summary.csv`).
