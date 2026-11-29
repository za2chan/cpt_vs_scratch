# MFM Downstream Task Overview

> 12개 제조/산업 downstream 데이터셋 요약 (AD 4 / Classification 4 / Forecasting 4)

---

## 한눈에 보기

| # | Task | Dataset | Domain | Samples | Channels | Label 방식 | 시뮬레이션 | 제조 관련성 |
|---|------|---------|--------|---------|----------|-----------|:---------:|:---------:|
| 1 | AD | High Storage (HRSS) | 자동 창고 | 50K rows | 18 | point-wise (0: normal / 1: anomaly) | X | 높음 |
| 2 | AD | BATADAL SCADA | 수도 인프라 | 11K rows | 44 | point-wise (0: normal / 1: attack) | O | 낮음 |
| 3 | AD | Plant Fault (PHM 2015) | 산업 플랜트 HVAC | 1.7M rows | 7 | point-wise (0: normal / 1: anomaly) | X | 중간 |
| 4 | AD | NoBoom | 화학 증류/반응 | 6 sub-datasets (3~63 runs/set) | 18~244 | run-level binary (normal/abnormal) | X | 높음 |
| 5 | CLS | TEP | 화학 공정 | 8,000 train / 8,000 test runs | 52 | 16 classes (faultfree + 15 faults) | O | 높음 |
| 6 | CLS | Turning Chatter | CNC 가공 | 101 files (7K~100K rows/file) | 1 | 4 classes | X | 높음 |
| 7 | CLS | Hydraulic System | 유압 시스템 | 2,205 cycles (6K steps/cycle) | 7 | 3 classes (쿨러 상태) | X | 높음 |
| 8 | CLS | SK Chemical ACENE | 화학 (진동) | 10,163 rows | 50 | 7 classes | X | 높음 |
| 9 | FC | Appliances Energy | 스마트홈 | 19,735 rows | 29 | continuous target (Wh) | X | 낮음 |
| 10 | FC | Tetouan Power | 도시 전력 | 52,416 rows | 9 | continuous target (kW) | X | 낮음 |
| 11 | FC | Coal-Fired Boiler | 화학 공장 보일러 | 86,400 rows | 30 | continuous target (°C) | X | 높음 |
| 12 | FC | Samyang | 화학 공정 | 122,640 rows | 25 | continuous target (유량) | X | 높음 |

---

## 1. Anomaly Detection

**Input**: 각 센서 채널의 과거 512 time steps (univariate window)
**Output**: 각 time point의 anomaly score → threshold 기반 anomaly 판정
**Metric**: Best F1 (PA%F1), VUS-ROC, VUS-PR

**방법론**: MOMENT 원 논문(Goswami et al., ICML 2024)이 multivariate anomaly detection 벤치마크(MSL, SMAP, SMD, SWaT, PSM)에 적용한 방식을 그대로 따른다. MOMENT는 channel-independent univariate 모델로, 각 센서 채널을 독립적으로 reconstruction한다. 정상 데이터(train)로 학습된 모델이 test 시점의 입력을 reconstruct할 때, 정상 패턴에서 벗어난 구간은 높은 reconstruction error를 보인다. 각 채널 $c$의 reconstruction error $e_c(t)$를 전체 채널에 대해 평균하여 최종 anomaly score $s(t) = \frac{1}{C}\sum_{c=1}^{C} e_c(t)$를 산출하고, threshold $\tau$를 적용하여 $s(t) > \tau$인 time point를 anomaly로 판정한다.

### 1.1 High Storage (HRSS)

자동화 창고 시스템의 6개 센서 그룹(위치, 전력, 전압)을 모니터링하여 구동 이상을 탐지하는 데이터셋.

| 항목 | 내용 |
|------|------|
| **출처** | High Storage System Anomaly Detection (UCI) |
| **도메인** | 자동화 창고 시스템의 6개 센서 그룹 모니터링 |
| **Label** | Train: 100% normal (0), Test: 0=normal, 1=anomaly (24% anomaly) |
| **Train / Test** | 25,907 rows × 18ch / 23,645 rows × 18ch |
| **Features** | 18개 — 6개 센서 그룹(BLO, BHL, BHR, BRU, HR, HL) × 3개 측정값(위치, 전력, 전압) |
| **시계열 길이** | anomaly segment 길이 3~262 (median 24), 총 106 segments |
| **결측** | 0% |
| **신호 특성** | Normal/Anomaly 파일 별도 제공됨 |
| **Input Features** | 6개 power 채널 (`O_w_{BLO,BHL,BHR,BRU,HR,HL}_power`) — 구동부 실제 부하를 반영하여 이상 시 가장 민감하게 반응. Weg(명령값)와 voltage(power와 중복)는 제외 |

### 1.2 BATADAL SCADA

수도 배관 네트워크에 대한 사이버 공격 시나리오를 시뮬레이션한 데이터셋. 해커가 SCADA 시스템에 침입하여 밸브를 조작하거나 센서 값을 위변조하면, 탱크 수위나 펌프 유량 등에 평소와 다른 미묘한 변화가 발생하는데 — 이를 센서 시계열의 anomaly로 탐지하는 것이 목표.

| 항목 | 내용 |
|------|------|
| **출처** | BATADAL (BATtle of the Attack Detection ALgorithms) |
| **도메인** | 수도 배관 네트워크 SCADA 시스템 |
| **Label** | Train: 100% normal (ATT_FLAG=0), Test: ATT_FLAG (0=normal, 1=attack, 19.5% attack) |
| **Train / Test** | 8,761 rows × 44ch (training_dataset_1) / 2,089 rows × 44ch (test_dataset) |
| **Features** | 44개 — Tank levels (L_T1~L_T7), Pump flows/status (F_PU, S_PU), Junction pressures (P_J), Valve (F_V2, S_V2) |
| **시계열 길이** | attack segment 다수 포함, 총 407/2,089 rows가 attack |
| **결측** | 0% |
| **신호 특성** | hourly 샘플링, 컬럼명 공백 존재 → `strip()` 필요 |
| **데이터 구성** | `training_dataset_1` (8,761 rows, 100% normal) → train, `training_dataset_2` (4,177 rows, 11.8% attack 포함) → **train에서 제외**, `test_dataset` (2,089 rows) → test |
| **Input Features** | 상수 컬럼 제거 후 사용. Tank Level, Junction Pressure 등 연속값 센서 사용. Pump Status(0/1 이산값)는 연속 시계열 reconstruction에 부적합하여 제외 가능 |

### 1.3 Plant Fault (PHM 2015)

산업 빌딩 HVAC 시스템의 온도/에너지 센서로 다중 사이트의 설비 고장을 탐지하는 데이터셋.

| 항목 | 내용 |
|------|------|
| **출처** | PHM 2015 Data Challenge |
| **도메인** | 산업 빌딩 HVAC 시스템 (다중 사이트) |
| **Label** | Train: 0/1 (10.6% anomaly 포함), Test: 0/1 (32.1% anomaly) |
| **Train / Test** | 704K rows × 7ch (2 sites) / 1.0M rows × 7ch (2 sites) |
| **Features** | 7개 numeric 센서 (온도, 에너지 관련) |
| **시계열 길이** | anomaly segment 길이 1~18,205 (median 42), 총 2,001 segments, 66개 사이트, 28개 fault 유형 |
| **결측** | 0% |
| **신호 특성** | Train에 10.6% anomaly 포함 → normal-only 학습 시 `labels==0` 필터링 필요 |
| **전처리 주의** | (1) parquet 첫 행이 실제 데이터의 헤더로 사용됨 → 로딩 시 컬럼명 재할당 필수. (2) a파일(정상, 7센서)과 b파일(고장, demand_value+temperature 2개)의 **스키마가 다름** → a파일 기반으로 AD 수행, c파일(fault_start/end/type)로 label 매핑 |
| **Input Features** | 7개 전체 (`sensor_1`~`sensor_7`, a파일 기준) — a파일에 7개 센서만 존재하므로 전체 사용. 모두 HVAC 온도/에너지 관련 연속값으로 reconstruction에 적합 |

### 1.4 NoBoom

화학 증류/반응 공정 시뮬레이션 데이터셋. 6개 서브 데이터셋으로 구성되며, 각 run 단위로 정상/비정상을 판별하는 anomaly detection task.

| 항목 | 내용 |
|------|------|
| **출처** | NoBoom (시뮬레이션) |
| **도메인** | 화학 증류/반응 공정 (batch + continuous) |
| **Label** | run-level binary (normal / abnormal) |
| **서브 데이터셋** | 6개: batch\_dist\_ternary (2종), cont\_binary, cont\_reactive, cont\_single, industry\_process |
| **데이터** | 서브셋별 train 5~28 runs, test 3~63 runs |
| **Features** | 18~244개 (서브셋별 상이) |
| **결측** | 0% |
| **신호 특성** | 시뮬레이션 데이터, 서브셋별 공정 특성과 feature 수가 크게 다름 |
| **Input Features** | 서브셋별 전체 센서 사용 (18~244개) — 시뮬레이션 데이터로 노이즈가 적어 전체 채널 사용이 적합 |

---

## 2. Classification
### 제외된 데이터셋

| Dataset | Task | 제외 이유 |
|---------|------|-----------|
| 3W Oil Well | CLS | 데이터 규모가 커서(2,228 files, 파일당 최대 770K rows) downstream task 대신 pretrain 데이터로 활용 |
| Gas Sensor Array Drift | CLS | 테이블 데이터(row=독립 측정값, 128 features=정상상태 통계량). 시계열이 아니므로 MOMENT 부적합. Window 내 label 혼재 100% |

**Input**: 시계열 파일/window → 512 step으로 slicing 후 MOMENT embedding
**Output**: 클래스 label 예측
**Metric**: Accuracy, Macro-F1, Weighted-F1

### 2.1 TEP (Tennessee Eastman Process)

화학 공정 시뮬레이션 벤치마크로, 52개 센서에서 정상 + 15종 고장을 분류하는 16-class classification task.

| 항목 | 내용 |
|------|------|
| **출처** | Tennessee Eastman Process (시뮬레이션) |
| **도메인** | 화학 공정 고장 분류 |
| **Label** | run-level, 16 classes (0=faultfree, 1~15=fault types) |
| **데이터** | train 8,000 runs (window 1-500) / test 8,000 runs (window 141-640) |
| **Features** | 52개 (공정 변수 + 제어 변수) |
| **Split** | 고정 train/test split |
| **결측** | 0% |
| **신호 특성** | 시뮬레이션 데이터, 균등 class 분포 (fault당 500 runs) |

### 2.2 Turning Chatter

CNC 선반 가공 중 가속도 센서 1채널로 채터(진동) 상태를 4단계로 분류하는 데이터셋.

| 항목 | 내용 |
|------|------|
| **출처** | Turning Dataset for Chatter Diagnosis |
| **도메인** | CNC 선반 가공 중 채터(진동) 상태 분류 |
| **Label** | s(stable):41개 파일, i(inception):19개 파일, c(chatter):33개 파일, u(unknown):8개 파일 |
| **데이터** | 101 parquet files, 파일당 7K~100K+ rows |
| **Features** | 1개 — acceleration_x (4채널 가속도 중 1개 사용) |
| **Split** | Stratified 80/20 file-level |
| **결측** | 0% |

### 2.3 Hydraulic System (Condition Monitoring)

유압 시스템의 100Hz 압력/전력 센서 데이터로 쿨러 상태를 3단계로 분류하는 데이터셋.

| 항목 | 내용 |
|------|------|
| **출처** | Condition Monitoring of Hydraulic Systems (UCI) |
| **도메인** | 유압 시스템 쿨러 상태 분류 |
| **Label** | cycle-level, 3 classes: Near Failure (0), Reduced (1), Full Efficiency (2) |
| **데이터** | 2,205 cycles × 6,000 timesteps (100Hz, 60초/cycle) |
| **Features** | 7개 — PS1~PS6 (압력 6ch) + EPS1 (모터 전력 1ch), 모두 100Hz |
| **Split** | Stratified 80/20 cycle-level |
| **결측** | 0% |
| **Label 유래** | CE (cooling efficiency) 값 클러스터링: CE<23 → Near Failure, 23≤CE<38 → Reduced, CE≥38 → Full Efficiency |
| **비고** | 3W Oil Well → Gas Sensor Drift(테이블 데이터, 부적합) → Hydraulic System으로 최종 변경 |

### 2.4 SK Chemical ACENE

SK Chemical 화학 공정의 진동 센서 데이터로 설비 고장 유형을 7개 클래스로 분류하는 데이터셋.

| 항목 | 내용 |
|------|------|
| **출처** | SK Chemical (내부 데이터) |
| **도메인** | 화학 공정 설비 진동 기반 고장 분류 |
| **Label** | row-level, 7 classes: Normal(0), CA-12(1), CC-16(2), CC-15(3), CB-15(4), UP-402B(5), CB-10\_CB-11(6) |
| **데이터** | 10,163 rows × 58 columns → 완전결측 3개(AF2, AF3, AF25) 제거 후 55 columns |
| **Features** | 50개 — 진동 센서 그룹 (VT, VF, AF, AT, ET, EF), time/label/unit/tag/timestamp 제외 |
| **Split** | Stratified 60/20/20 (SKChemical_vib.csv 단독, segment 기반) |
| **결측** | 3개 컬럼 완전 결측 (AF2, AF3, AF25 → 제거), 나머지 0% |

---

## 3. Forecasting

**Input**: 과거 512 time steps (multivariate context)
**Output**: 미래 6 time steps의 univariate target 예측
**Metric**: MSE, RMSE, MAE (normalized space)

### 제외된 데이터셋

| Dataset | Task | 제외 이유 |
|---------|------|-----------|
| Multistage Manufacturing | FC | 1Hz 고빈도 샘플링, 총 ~4시간(14K rows)으로 resampling하게 되면 삼양사 데이터(122K rows) 대비 데이터 크기 부족 |

### 3.1 Appliances Energy

스마트홈 가전 에너지 소비량(Wh)을 29개 환경 센서로 예측하는 데이터셋. 10분 간격, ~4.5개월.

| 항목 | 내용 |
|------|------|
| **출처** | Appliances Energy Prediction (UCI) |
| **도메인** | 스마트홈 가전 에너지 소비량 예측 |
| **Target** | Appliances (Wh), mean 97.7, std 102.5 |
| **데이터** | 19,735 rows × 29 features, 10분 간격 |
| **Features** | 29개 — 온습도, 기상, 조명 등 |
| **기간** | 2016-01-11 ~ 2016-05-27 |
| **Split** | Chronological 80/10/10 |
| **결측** | 0% |

### 3.2 Tetouan Power

모로코 Tetouan시의 전력 소비량(kW)을 기상 데이터로 예측하는 데이터셋. 10분 간격, 1년.

| 항목 | 내용 |
|------|------|
| **출처** | Power Consumption of Tetouan City |
| **도메인** | 모로코 Tetouan시 전력 소비량 예측 |
| **Target** | Zone 1 Power Consumption (kW), mean 32,345, std 7,131 |
| **데이터** | 52,416 rows × 9 features, 10분 간격 |
| **Features** | 9개 — 기온, 습도, 풍속, 일반/확산 일사량, 전력 3개 zone |
| **기간** | 2017-01-01 ~ 2017-12-30 |
| **Split** | Chronological 80/10/10 |
| **결측** | 0% |

### 3.3 Coal-Fired Boiler (Zhejiang)

중국 저장성 화학 공장의 석탄 연소 보일러 센서 데이터로 출구 증기 온도(°C)를 예측하는 데이터셋. 5초 간격, ~5일. Target은 보일러 운전 상태의 핵심 지표로, 정상 범위(530-545°C)를 벗어나면 비정상 운전으로 판단됨.

| 항목 | 내용 |
|------|------|
| **출처** | Nature Scientific Data (2025), Figshare DOI: 10.6084/m9.figshare.28868849 |
| **도메인** | 화학 공장 — 석탄 연소 보일러 |
| **Target** | TE_8332A (보일러 출구 증기 온도, °C), mean 537.5, std 4.3 (해당 논문에서 선정한 target variable)|
| **데이터** | 86,400 rows × 30 features, 5초 간격 |
| **Features** | 30개 — 압력(8), 온도(6), 유량(5), 산소(2), 제어밸브(1), 팬/진동(3), 차압(4), 수량(1) |
| **기간** | 2022-03-27 ~ 2022-04-01 (~5일) |
| **Split** | Chronological 80/10/10 |
| **결측** | 0% (completed 버전) |

### 3.4 Samyang

삼양사 화학 공정의 센서 데이터로 Saturator 공급 유량을 예측하는 데이터셋. 15분 간격.

| 항목 | 내용 |
|------|------|
| **출처** | 삼양사 (내부 데이터) |
| **도메인** | 화학 공정 — Saturator 공급 유량 예측 |
| **Target** | SATURATOR_ML_SUPPLY_F_PV.Value (유량) |
| **데이터** | 122,640 rows × 27 columns, 15분 간격 |
| **Features** | 25개 (target + time 제외) |
| **Split** | Chronological 80/10/10 |
| **결측** | 0% |

---

## 4. 데이터 위치

```
data/MFM_data/awesome_industrial_dataset/
├── High-storage-system-data-for-energy-optimization/    ← AD #1
├── BATADAL/                                              ← AD #2
├── PHM-2015/                                             ← AD #3
├── Turning Dataset for Chatter Diagnosis/csv_output/     ← CLS #1
├── Condition monitoring of hydraulic systems/              ← CLS #2
├── Appliances Energy Prediction/                         ← FC #1
├── Power Consumption of Tetouan City/                    ← FC #2
└── Coal-Fired Boiler Zhejiang/                           ← FC #3
```

## 5. Benchmark 노트북

| Task | 노트북 |
|------|--------|
| AD (downstream) | `notebooks/benchmarks/anomaly_detection/08_downstream_ad_benchmark.ipynb` |
| AD (NoBoom) | `notebooks/benchmarks/anomaly_detection/07_noboom_anomaly_detection.ipynb` |
| CLS (downstream) | `notebooks/benchmarks/classification/13_downstream_classification_benchmark.ipynb` |
| CLS (TEP) | `notebooks/benchmarks/classification/08_tep_classification.ipynb` |
| CLS (SK Chemical) | `notebooks/benchmarks/classification/10_sk_chemical_classification.ipynb` |
| FC (downstream) | `notebooks/benchmarks/forecasting/12_downstream_forecasting_benchmark.ipynb` |
| FC (Samyang) | `notebooks/benchmarks/forecasting/11_samyang_forecasting.ipynb` |
