# 7개 제조 다운스트림 태스크 평가 프로토콜 (최종 확정본)

확정 시각: 2026-11-29 01:07 KST  
용도: 논문 Methods / Appendix 서술 기준 및 통합 GitHub 저장소 `protocols/` 정본

---

## 1. 공통 원칙
- **7개 태스크 전부 100% Frozen Encoder + L2-Regularized Linear Probe**로 평가한다 (`model.eval()`, `requires_grad=False`, End-to-End Fine-tuning 및 비선형 MLP 미사용).
- 모든 태스크에서 인코더는 채널 독립(channel-independent) 방식으로 동작하며, 입력 윈도우는 MOMENT 백본 내부의 **RevIN(instance-wise mean/std normalization, affine=False)**을 거친다.
- **프로토콜 이원화의 논리**:
  1. **대규모 고정 분할 태스크 (5개 — TEP, SK Chemical, Hydraulic System, Samyang, Coal-Fired Boiler)**: 미니배치 기반 PyTorch Linear Probe (`Dropout(0.1) → nn.Linear`, AdamW + 검증 기반 LR/BS 탐색).
  2. **소규모 독립 그룹 전이 태스크 (2개 — Turning Chatter 51 experiments, McMaster Battery 3 cells)**: 단일 분할의 실험 누수 및 소표본 SGD/조기종료 분산을 원천 차단하기 위해 **결정적 볼록 선형 프로브(L2 Multinomial Logistic Regression / Closed-form SVD Ridge) + Group CV / LOCO** 적용.

---

## 2. 7개 태스크 요약표

| # | 태스크 | 유형 | 도메인 | 입력 / 윈도우 | 특징 추출 (Frozen Encoder) | 선형 프로브 & 최적화 | 분할 / 튜닝 | 주 지표 |
|---|---|---|---|---|---|---|---|---|
| 1 | **TEP** | 18-cls 분류 | 화학 공정 | 52ch, `L=500→512` (left-pad), stride 50 | 패치 평균 풀링 → 채널 concat `[N, C·d]` | PyTorch `Dropout(0.1)→Linear`, AdamW (`wd=0.01`, clip `0.5`), Constant LR, 10 ep, patience 3 | 고정 Train/Val/Test; `seed=42`로 9 LR × 2 BS (`{64,128}`) val 선택 → multi-seed | Macro-F1 ↑ |
| 2 | **SK Chemical** | 7-cls 분류 | 화학 공정 | 50ch, `L=16` (패딩 없음, 2 patches), stride 1 | 패치 평균 풀링 → 채널 concat `[N, C·d]` | 상동 | 상동 | Macro-F1 ↑ |
| 3 | **Hydraulic System** | 3-cls 분류 | 유압 설비 | 7ch, `L=512`, stride 128 (2,205 cycles) | 패치 평균 풀링 → 채널 concat `[N, C·d]` | 상동 | 상동 | Macro-F1 ↑ |
| 4 | **Samyang** | 단변량 예측 | 제조 유량 | 1ch, `L=512 → H=6` (15분, 1.5h) | 패치 flatten `[N, C, 64·d]` + RevIN `(μ, σ)` 역정규화 | PyTorch `Dropout(0.1)→Linear`, AdamW (`wd=0.01`, clip `0.5`), OneCycleLR (`pct=0.3`), 20 ep, patience 3 | 시간순 80/10/10 (target 겹침 purge); `seed=42`로 9 LR × 2 BS (`{128,256}`) val 선택 → multi-seed | MSE ↓ (train 표준화 단위) |
| 5 | **Coal-Fired Boiler** | 단변량 예측 | 발전/보일러 | 1ch, `L=512 → H=180` (5초, 15분) | 상동 | 상동 | 상동 | MSE ↓ (train 표준화 단위) |
| 6 | **Turning Chatter** | 3-cls 분류 (`s/i/c`, `u` 제외) | 절삭 가공 | 1ch (`acc_x`, 10 kHz), 비중첩 8×512 (`4096`=0.41s chunk), 81 files / 51 exps | 윈도우별 패치 평균 → chunk 내 8윈도우 평균 `[N, d]` | `StandardScaler` + L2 Multinomial `LogisticRegression(lbfgs, max_iter=20000)` (deterministic) | **10-repeat 5-fold StratifiedGroupKFold** (`experiment=(stickout,rpm,doc)`); 내부 4-fold로 `C ∈ 10^[-4:0.5:3]` 선택 (inner BA 최대) | `chunk_fw` Macro-F1 ↑ (`1/#chunks` 가중) |
| 7 | **McMaster Battery** | 연속 SOC 회귀 (`0–100%`) | EV 배터리 | 2ch (V, I, 1 Hz), `L=512`, 7,022 windows, 3 cells (`m1000`, `m448-N`, `m80`) | fold별 fit 통계로 V·I 표준화 → 채널 독립 인코딩 → **`[v_last, v_mean, emb_V, emb_I]`** concat `[N, 2+2d]` | `StandardScaler` + Closed-form SVD **Ridge Regression** (deterministic, 비클리핑) | **3-fold Leave-One-Cell-Out (LOCO)**; 훈련 2셀에서 온도별 2기록(24기록)을 record-level val로 분리해 `α ∈ 10^[-3:0.5:5]` 선택 (val MAE 최소) | Cell Macro MAE (%p) ↓ |

---

## 3. 세부 하이퍼파라미터 명세

### 3.1 5개 태스크 — Linear Probing Protocol (구 "Table 7")
- **LR 그리드 (9개)**: `{1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1}`
- **Batch Size 그리드 (2개)**: 분류 `{64, 128}`, 예측 `{128, 256}` (총 18조합)
- **OneCycleLR 세부 (예측)**: `pct_start=0.3`, `div_factor=25`, `final_div_factor=1e4`, cosine annealing, batch 단위 step
- **조기 종료 및 복원**: `patience=3`, 검증 주 지표(분류 Macro-F1 최대 / 예측 MSE 최소)가 최고인 epoch의 가중치 복원; 동률 시 작은 LR → 작은 BS 우선
- **Head Seed 수 (논문 표기 주의)**:
  - `cpt_vs_scratch` Small (`eval_tuned`): **3 head seeds (`42, 43, 44`)**
  - `final_retrain_v3_eval` 및 `cpt_vs_scratch/large_cpt_64k`: **5 head seeds (`42, 43, 44, 45, 46`)**
- **선정 이유**: 고정 2-layer MLP + 고정 LR 방식에서 무작위 초기화 인코더가 우연히 1위를 기록하는 등 디코더 설정 민감도가 커, 인코더별 공정한 검증 튜닝이 가능한 순수 선형 프로브로 표준화함.

### 3.2 Turning Chatter — Q2 Nested Group CV + L2 Logistic Regression
- **변경 근거**:
  1. 기존 파일 단위 랜덤 분할에서 test 17개 파일 중 **10개(59%)가 train과 동일 실험 조건**, **4개가 `<1ms` 시간 연속 세그먼트**인 심각한 실험 누수가 확인됨 → `experiment=(stickout, rpm, doc)` 그룹 분할 필수.
  2. 단일 분할(val 7 / test 17 files)의 split-to-split SD가 `0.064–0.086`으로 인코더 간 차이보다 큼 → 10-repeat 5-fold Nested Group CV로 분산 축소.
  3. Table 7 SGD 헤드에서 63%가 LR 상한(`1e-1`)에 도달하고 재평가 변동이 최대 `0.10` F1에 달함 → 볼록·결정적 L2 Logistic Regression으로 head seed 노이즈 제거.
- **투명성 주석**: 주 지표 `chunk_fw`는 파일 길이 불균형 보정을 위해 `file-level macro-F1`에서 사후(2026-11-17) 전환되었으며, `file`, `chunk`, `chunk_fw` 세 지표 모두 결론이 동일함.

### 3.3 McMaster Battery SOC — LOCO Closed-form Ridge + `[v_last, v_mean]`
- **변경 근거**:
  1. 초기 OneCycle + patience 3 설정에서 일부 head seed가 4–5 epoch에 조기 종료되어 MAE가 약 2배 폭등하는 불안정성이 확인됨 → 결정적 SVD Ridge로 제거.
  2. 공개 셀 3개에 대한 미관측 셀·부하 전이 평가를 위해 3-fold LOCO 적용.
  3. **RevIN DC 레벨 손실 보완**: 아래 §4 참조.
- **투명성 주석**: `[v_last, v_mean]` 결합은 pilot 실험에서 선정되었으며, 3-cell LOCO 표본 한계 및 `voltage_summary_only` 기준선(MAE `8.74%p`)을 함께 보고한다.

---

## 4. RevIN 트레이드오프 정책 및 실증 근거 (확정 논리)

> **원칙**: Forecasting·Imputation처럼 출력이 역정규화(`pred * σ + μ`)되는 태스크에서는 RevIN이 정보 손실을 일으키지 않지만, Classification·Regression처럼 임베딩만 추출하는 표현 태스크에서는 인스턴스별 `μ, σ`가 제거되어 절대 레벨/진폭 정보가 손실된다.  
> **평가 프로토콜 결정**: 모든 분류 태스크에 일괄로 `μ, σ`를 concat하지 않고 **현행 프로토콜을 유지**하되, 아래 실증 근거를 논문 Analysis/Discussion에 명시한다.

| 태스크 | 실험 조건 | 실측 결과 | 해석 및 프로토콜 결정 |
|---|---|---|---|
| **SK Chemical** (`60_sk_revin_stats.py`) | `emb` vs `emb + [z(μ), z(log σ)]` vs `stats only` | `0.430/0.444` → `0.816/0.795` vs **`stats only 0.995`** (Raw Linear `0.993`) | `L=16` 짧은 평탄 구간이라 레벨 통계 100차원만으로 99.5% 해결됨. 통계 concat 시 51k 임베딩이 과적합 잡음이 되고 인코더 변별력 상실 → **현행 `emb` 유지 + RevIN 구조적 한계 사례로 논의**. |
| **Turning Chatter** (`03_evaluate.py`, 86 encoders) | `emb` vs `emb + amp (log-std)` | `ZERO_BASE`: `0.752` vs `0.752`; `16k` CPT−SCR: `+0.004` vs `+0.004` | 스펙트럼 형상이 핵심이라 진폭 추가가 성능·순위에 영향 없음 → **순수 `emb` 유지**. |
| **McMaster Battery** (`soc4_pilot/REPORT.md`) | `A(v_last, v_mean)` vs `V·I emb` vs `A + V·I emb` | 회귀 MAE: `8.74` / `11.45` → **`3.31%p`**<br>분류 BA: `69.2%` / `71.4%` → **`87.0%`** | `A` 단독과 `emb` 단독이 모두 부족하나 결합 시 압도적 상보적 시너지 발생 → **`[v_last, v_mean]` concat 공식 채택**. |
| **TEP / Hydraulic** | 순수 `emb` (별도 `μ, σ` 실험 없음) | TEP `0.998` (Raw `0.579`), Hydraulic `0.975–0.986` (Raw `0.930`) | 순수 임베딩만으로 높은 성능과 변별력 확보 → **순수 `emb` 유지**. |

---

## 5. 논문 Methods 섹션용 영문 초안 (참고)

> **Downstream Evaluation Protocol.** All seven manufacturing downstream tasks are evaluated via *frozen-encoder linear probing* (`eval` mode, no encoder updates) to isolate representation quality. For the five large-scale fixed-split benchmarks—three classification tasks (TEP, SK Chemical, Hydraulic System) and two forecasting tasks (Samyang, Coal-Fired Boiler)—we train a single linear layer with 0.1 dropout using AdamW (`weight_decay=0.01`, gradient clipping `0.5`, early stopping `patience=3`) over an 18-point `(LR, batch_size)` grid tuned on validation (`tune_seed=42`; constant LR for 10 epochs on classification, OneCycleLR for 20 epochs on forecasting), and report multi-seed test performance only for the selected configuration. For the two small-group transfer benchmarks—Turning Chatter (51 cutting experiments) and McMaster Battery SOC (3 cells)—we use deterministic L2-regularized convex linear probes (`StandardScaler` + L2 multinomial logistic regression under 10-repeat 5-fold experiment-grouped nested CV for Turning Chatter; `StandardScaler` + closed-form SVD Ridge regression under 3-fold leave-one-cell-out CV for McMaster) to eliminate experiment leakage and mini-batch early-stopping variance. Because MOMENT's instance-wise RevIN removes absolute DC voltage levels essential for battery SOC estimation, McMaster concatenates two window voltage scalars (`v_last`, `v_mean`) with frozen voltage/current embeddings—a complementary combination verified in pilot ablation (`8.74` MAE for voltage scalars alone and `11.45` for embeddings alone vs. `3.31` percentage points combined). In contrast, all four classification tasks use pure embeddings to preserve encoder discriminability, as re-injecting RevIN statistics either leaves rankings unchanged (Turning Chatter) or allows raw channel levels alone to saturate the task (`0.995` macro-F1 on SK Chemical).
