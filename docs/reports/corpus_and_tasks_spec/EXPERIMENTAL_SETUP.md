# MFM Downstream Experimental Setup

> 논문 작성에 필요한 downstream/fine-tune 실험 설정 정리.
> 모든 값은 `scripts/benchmark/configs/{anomaly_detection,classification,forecasting}.yaml` 와 `mfm/data/downstream_{ad,cls,fc}.py`, `mfm/data/dataset.py`, `mfm/data/dataloader.py`, `mfm/data/preprocessing.py` 에서 추출한 실값.

---

## 0. 공통 설정 (모든 task)

| 항목 | 값 | 출처 |
|------|-----|------|
| Backbone | MOMENT (AutonLab/MOMENT-1-{small, base, large}) | `configs/*.yaml` |
| Pretrained checkpoints | `kamp_awesome_max500k_{small,base,large}`, `kamp_awesome_nomax_{small,base,large}` | `data/MFM_data/checkpoints/` |
| Encoder | **frozen** (`freeze_encoder=True`, `freeze_embedder=True`) | `run_benchmark.py:137-139` |
| Head | trained (`freeze_head=False`) | `run_benchmark.py:139` |
| Head 구조 | **2-layer MLP** with GELU + dropout 0.1, hidden_dim=1024 (CLS/FC) / linear (AD default) | `configs/*.yaml` |
| Seed | **42** (전역 고정) | `configs/*.yaml`: `seed: 42` |
| Optimizer | AdamW (MOMENT 기본) | `mfm/models/forecasting.py` |
| Mixed precision | bfloat16 | MOMENT 내부 |

> **참고**: Encoder를 frozen으로 고정하고 head만 학습 — Linear probing에 가까운 fine-tuning. PEFT-style 비교에는 부적합.

---

## 1. Anomaly Detection (AD)

### 1.1 공통 설정

| 항목 | 값 | 출처 |
|------|-----|------|
| Task type | Channel-multivariate reconstruction → channel-mean error → quantile threshold | `mfm/tasks/anomaly_detection.py:37-60` |
| Threshold quantile | **0.95** (test score 분포의 95% 분위수) | `configs/anomaly_detection.yaml:69, 83, 95, 109` |
| Anomaly criterion | **MSE** (reconstruction error) | `configs/anomaly_detection.yaml:70, 84` |
| Metrics (primary) | **Best F1, Adjusted F1 (PA%F1), Accuracy** | `mfm/tasks/anomaly_detection.py:46-59` |
| Metrics (optional) | VUS-ROC, VUS-PR (`report_vus_roc=False` default) | 같은 파일 |
| Fine-tune epochs | **5** | `configs/anomaly_detection.yaml:16` |
| Train/Val split | train_runs[:90%] / train_runs[90%:] | `mfm/data/dataloader.py:180-182` |
| Train label | 0 (normal-only) — anomalous data는 test에만 사용 | 각 loader 참고 |
| Input shape | `[n_features, seq_len]` (모든 채널을 한번에 입력, NOT channel-independent) | `mfm/data/dataset.py:382-385, 493` |
| Window labeling | Window 끝 이후 `pred_len` 구간에 anomaly가 하나라도 있으면 label=1 | `dataset.py:418-421` |

### 1.2 데이터셋별 설정

| Dataset | seq_len | stride | n_channels (features) | Train rows | Test rows | Batch | 비고 |
|---------|:-------:|:------:|:---------------------:|:----------:|:---------:|:-----:|------|
| **NoBOOM** (6 subsets) | **512** | 64 | 서브셋별 18~244 | 5~28 runs/subset | 3~63 runs/subset | 8 | run 단위 시뮬레이션, `noboom_run_all_datasets=True` |
| **High Storage (HRSS)** | **512** | 64 | **18** (6 센서 × 3 측정값) | 25,907 (100% normal) | 23,645 (24% anomaly) | 32 | `HRSS_normal/anomalous_standard.parquet` |
| **BATADAL** | **512** | 64 | **36** (43개 중 train 상수 컬럼 7개 제거) | 8,761 (100% normal, training_dataset_1만) | 2,089 (19.5% attack) | 32 | `training_dataset_2.parquet`는 train에서 **제외** |
| **Plant Fault (PHM 2015)** | **512** | 64 | **7** (sensor_1~7, a파일 기준) | 번호순 앞 33 site | 번호순 뒤 33 site | 32 | 66 site 전부 (`max_sites: null`), site별 a/c 파일 매칭, 숫자순 정렬 |

#### NoBOOM 서브셋 목록 (전부 실행)
```
batch_dist_ternary_1_butanol_2_propanol_water
batch_dist_ternary_acetone_1_butanol_methanol
cont_binary_component_n_butanol
cont_reactive_ome
cont_single_component_water
industry_process
```

#### Train/Test 분할 정책
- **NoBOOM**: CSV 파일명 prefix (`train_normal*` vs `test*`) — 데이터셋 자체에서 제공
- **HRSS**: 별도 파일 (normal_standard → train, anomalous_standard → test)
- **BATADAL**: 별도 파일 (training_dataset_1 → train, test_dataset → test)
- **Plant Fault**: site 번호순 정렬 후 앞 절반 train / 뒤 절반 test (66 → 33/33). site가 1개면 시계열 mid-point split
- **지표**: `report_vus_roc: true` 로 VUS-ROC / VUS-PR 을 주지표로 산출하고, best F1 · PA-F1 을 함께 보고

---

## 2. Classification (CLS)

### 2.1 공통 설정

| 항목 | 값 | 출처 |
|------|-----|------|
| Task type | Window 단위 multivariate → MLP head → softmax | `mfm/data/dataset.py:442-496` |
| Input shape | `[n_features, seq_len]` | `dataset.py:493` |
| Loss | CrossEntropy | MOMENT 내부 |
| Metrics | **Accuracy, Macro-F1, Weighted-F1** | `run_benchmark.py:382-392` |
| Head 구조 | 2-layer MLP + GELU (`head_type: mlp`, `head_hidden_dim: 1024`) | `configs/classification.yaml:24-25` |
| Fine-tune epochs | **10** | `configs/classification.yaml:17` |
| Train/Val split | train_runs[:90%] / train_runs[90%:] (val) | `mfm/data/dataloader.py:234-236` |
| Milestone checkpoints | 1%, 5%, 20%, 50%, 100% 학습 시점 head 저장 | `configs/classification.yaml:26` |

### 2.2 데이터셋별 설정

| Dataset | seq_len | stride | n_channels | n_classes | Train/Test split | Batch | 비고 |
|---------|:-------:|:------:|:----------:|:---------:|------------------|:-----:|------|
| **TEP** | **500** | 50 | **52** (xmeas_* + xmv_*) | **18** | 데이터셋 제공 (train 1~500 / test 141~640) | 128 | 정상 + fault 20종 중 3,9,15 제외. run 길이 500 → run당 윈도우 1개, MOMENT 입력은 512로 left-pad |
| **SK Chemical ACENE** | **32** | 1 | **50** (진동 그룹 VT/VF/AF/AT/ET/EF) | **7** | **60/20/20 stratified**, segment-level | 128 | `SKChemical_vib.csv` 단독, tag별 연속 동일라벨 구간으로 segment 형성 |
| **Turning Chatter** | **512** | 64 | **1** (acceleration_x만 사용) | **3** (s/i/c, `exclude_prefixes: [u]`) | **80/20 stratified file-level** | 128 | 라벨 대상 81 files (u 19개 제외) |
| **Hydraulic System** | **512** | 128 | **7** (PS1~PS6 + EPS1, 100Hz) | **3** (Near/Reduced/Full) | **80/20 stratified cycle-level**, 2,205 cycle 전부 | 128 | CE<23 / 23≤CE<38 / CE≥38로 라벨 derivation |

#### TEP 윈도잉
- 1 run = 500 timesteps (train) 또는 500 timesteps (test, sample 141~640)
- seq_len=500 → 1 run당 윈도우 1개 (stride 50은 사실상 무의미). 500은 8의 배수가 아니므로 MOMENT 입력 시 512로 left-pad + input_mask
- 정상 + fault 1~20 중 **fault 3/9/15 제외** → 최종 18 classes (Yin et al., 2012)

#### Hydraulic System 윈도잉
- 1 cycle = 6,000 timesteps (100Hz × 60sec)
- seq_len=512, stride=128 → 1 cycle당 `(6000-512)/128 + 1 ≈ 43 windows`
- 2,205 cycle 전부 사용 (`max_cycles` 미지정)

#### SK Chemical 분할 로직 (특수)
- Tag(설비)별로 시간순 정렬 후, 같은 label이 연속되는 구간을 한 segment로 묶음 (`mfm/data/preprocessing.py:1198-1214`)
- Segment 수 ≥3인 label: stratified split
- Segment 수 <3인 sparse label: **단일 segment를 시간순 60/20/20으로 내부 분할** → 모든 split이 모든 class를 보장

---

## 3. Forecasting (FC)

### 3.1 공통 설정

| 항목 | 값 | 출처 |
|------|-----|------|
| Task type | Multivariate context → multi-channel forecasting → **target column만 평가** | `mfm/models/forecasting.py:833-858` |
| Input shape | `[n_channels, seq_len]` | `mfm/data/dataset.py:309-327` |
| Output shape | `[n_channels, pred_len]` (target index만 metric 계산) | 같은 파일 |
| seq_len | **512** (모든 FC task 공통) | `configs/forecasting.yaml` |
| Metrics | **MSE, RMSE, MAE** (normalized space, target만) | `mfm/tasks/forecasting.py` |
| Loss | MSE (target index만) | `mfm/models/forecasting.py:854-860` |
| Fine-tune epochs | **10** | `configs/forecasting.yaml:16` |
| LR | **1e-3** | `configs/forecasting.yaml:19` |
| Head 구조 | 2-layer MLP + GELU, hidden_dim=1024 | `configs/forecasting.yaml:24-25` |
| Train/Val/Test split | **80/10/10 chronological** (시간순 분할, NOT random) | `mfm/data/dataset.py:131-139` |
| Normalization | StandardScaler — train split 통계로 fit 후 전체에 transform | `dataset.py:160-173` |
| Window 유효성 | 윈도우 내 timestamp 연속성 검사 + `outlier=1` row 있으면 skip | `dataset.py:75-101` |
| Milestone checkpoints | [1%, 5%, 10%, 20%, 30%, 40%, 50%, 100%] | `configs/forecasting.yaml:27` |

### 3.2 데이터셋별 설정

| Dataset | pred_len | n_channels | Target column | Sampling interval | keep_ratio | Batch | 비고 |
|---------|----------|:----------:|---------------|:-----------------:|:----------:|:-----:|------|
| **Samyang** (CLI) | **[6, 24, 48, 96]** (주 horizon 6 = 1시간 30분) | **1 (univariate, `target_only: true`)** | `SATURATOR_ML_SUPPLY_F_PV.Value` | 15분 | 1.0 | 256 | `cutoff_date: null` (필터 없음) |
| **Appliances Energy** | **[36, 144]** (6h / 24h) | **1 (univariate)** | `Appliances` (Wh) | 10분 | 1.0 | 128 | downstream loader가 `[TimeStamp, target]`만 반환 |
| **Tetouan Power** ★ | **[36, 144]** (6h / 주 24h) | **1/zone × 3 zones** | `Zone {1,2,3} Power Consumption` | 10분 | 1.0 | 128 | **Channel-independent**: 3개 zone 각각 fine-tune 후 metric **평균** |
| **Coal-Fired Boiler** | **[60, 180, 360]** (5분 / 15분 / 30분) | **1 (univariate)** | `TE_8332A.AV_0#` (출구 증기온도 °C) | 5초 (`minute_interval=5/60`) | 1.0 | 128 | 30개 공정 변수 중 target 1개만 사용 |

### ★ Channel-independent forecasting (Tetouan)
- **유일하게 channel-independent 처리되는 task** — `mfm/data/downstream_fc.py:93-119` (3개 zone 컬럼 반환) → `scripts/benchmark/run_benchmark.py:410-489`
- 처리 흐름:
  1. `prepare_tetouan_power()` → `[TimeStamp, Zone1, Zone2, Zone3]` DataFrame 반환
  2. Benchmark runner가 각 zone을 **독립적으로** `[TimeStamp, Zone_i]` univariate CSV로 저장
  3. zone 하나당 별도 fine-tune (각 zone별 model copy)
  4. 최종 metric은 3개 zone의 **arithmetic mean** (`per_zone` 별도 기록)
- 다른 모든 FC task는 univariate (target 한 컬럼만 입력)

### 3.3 Forecasting 입력 채널 명확화
| Task | 입력 채널 구성 | n_channels |
|------|----------------|:----------:|
| Samyang (CLI) | `target_only: true` → `[TimeStamp, target(, outlier)]` 만 사용 | **1** |
| Appliances / Tetouan(per-zone) / Coal-Fired Boiler | downstream loader가 `[TimeStamp, target]` 만 추출 → `feature_cols=[]`, target만 1채널 | **1** |

> 모든 FC task 는 **univariate** 로 동작한다 (정본). Samyang 은 `target_only: true`, custom mode 3개는 loader 가 target 만 반환.

---

## 4. 설정 정본

downstream 설정의 정본은 `spectral-adapt/downstream_task_2/configs/*.yaml` 이다 (2026-09-17 기준 이 문서와 `scripts/benchmark/configs/*.yaml`, `scripts/hp_tuning/*/run_*.sh` 를 그 값으로 맞췄다).
정본과 달리 남아 있는 항목:

| 항목 | 정본 | 현재 코드 | 비고 |
|------|------|-----------|------|
| AD 라벨 단위 | 시점(point) 단위 | 윈도우 끝 이후 `pred_len` 구간에 이상이 있으면 윈도우=1 | `mfm/data/dataset.py` 윈도우 라벨링 구조 |
| SK Chemical 분할 | run 시간순, val 0.2 (데이터 미공개 placeholder) | segment 단위 60/20/20 stratified | 데이터 공개 후 재정의 |

---

## 5. 데이터 경로

| Mode | Path 설정 | 용도 |
|------|-----------|------|
| Custom mode | `awesome_data_dir: data/MFM_data/awesome_industrial_dataset` | HRSS/BATADAL/Plant Fault, Turning/Hydraulic, Appliances/Tetouan/Coal-Fired Boiler |
| CLI mode | `data_dir: data` | NoBOOM(`data/downstream_ad/noboom/`), TEP RData(`data/tep/`), SAMYANG(`data/downstream_fc/`), SK Chemical(`data/MFM_data/SK_Chemical&ACENE/...`) |
| Checkpoints | `data/MFM_data/checkpoints/{ckpt_name}/checkpoint_moment_joint_final.pth` | Pretrained MOMENT |

현재 `data/MFM_data` → `/mnt/workspace/data/MFM_data` symlink로 연결됨.

CLI 모드 데이터(SAMYANG_dataset_full.csv, NoBOOM, TEP `.RData`)는 별도 다운로드 필요 — `data/README.md` 참조.

---

## 6. 빠른 재현 명령어

```bash
# Anomaly Detection (전 task)
python scripts/benchmark/run_benchmark.py --config scripts/benchmark/configs/anomaly_detection.yaml

# 특정 task만
python scripts/benchmark/run_benchmark.py --config scripts/benchmark/configs/anomaly_detection.yaml --filter high_storage

# Classification
python scripts/benchmark/run_benchmark.py --config scripts/benchmark/configs/classification.yaml

# Forecasting
python scripts/benchmark/run_benchmark.py --config scripts/benchmark/configs/forecasting.yaml

# Dry-run (어떤 실험이 돌지 미리 확인)
python scripts/benchmark/run_benchmark.py --config scripts/benchmark/configs/classification.yaml --dry-run
```

---

## 7. 논문 표 작성용 한 줄 요약

> 모든 downstream task는 **MOMENT-large** backbone에 **encoder를 frozen**한 채 **2-layer MLP head(hidden 1024, GELU, dropout 0.1)** 만 학습. **Seed 42** 고정. Anomaly Detection은 reconstruction error 분포의 **95% 분위수 thresholding** + best F1/PA-adjusted F1. Classification은 sliding window + cross-entropy → Accuracy / Macro-F1 / Weighted-F1. Forecasting은 **80/10/10 chronological split**으로 multivariate context → target-only forecasting (MSE/RMSE/MAE, normalized). Tetouan Power만 channel-independent (3 zone 평균).
