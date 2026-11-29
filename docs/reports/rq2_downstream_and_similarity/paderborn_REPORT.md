# Paderborn Bearing 3-class 분류 파일럿 — REPORT

작성 2026-11-11 · 코드/결과 `project/downstream_pilots/paderborn/` · 데이터 감사 `data_audit.md` · 설정 `config.json`

## 1. 설정 (실행 완료)
- 타깃: healthy / inner race / outer race. **27 bearing (6/9/12), 2,159 측정 파일**. 제외: KB23·KB24·KB27(복합), KI04·KI14(fact sheet IR+OR, 논문 IR → 불일치), 손상 파일 1개.
- 입력: vibration_1 (단일 진동 채널). A 64 kHz(8 ms/512) · B `resample_poly(1,8)` 8 kHz(64 ms) · C `resample_poly(1,16)` 4 kHz(128 ms).
  필터와 다운샘플링은 각 4 s 파일 전체에 먼저 적용하고, 그다음 512/512 윈도우를 만듦(파일 경계 넘지 않음, 남는 구간 버림).
- 인코더: 공개 MOMENT-1-base (HF rev 5e44b0ea), 동결 (추출 전후 가중치 해시 동일, trainable 0, eval).
  기존 분류 경로 `run_eval_tuned.extract(kind=classification)`(RevIN → encoder bf16 → 64 patch 평균 → 768-d)를 그대로 사용함. 파일 임베딩 = 윈도우 임베딩 평균.
- 분류기: StandardScaler + L2 LogisticRegression (McMaster SOC4 파일럿과 같은 C grid 10^[-4:0.5:3]).
  외부 5-fold StratifiedGroupKFold(bearing), 내부 4-fold group CV로 C 선택 → 외부 train 전체로 refit. 테스트 fold는 어떤 선택에도 쓰지 않음.
- 기준선: 같은 조건 신호에서 파일별 RMS, std, kurtosis, peak-to-peak, crest factor (5-d), 같은 분류기와 같은 fold.
- 평가 단위: 측정 파일 1개 = 예측 1개. A/B/C와 기준선 모두 같은 bearing 분할 (outer seed 42; 모든 test fold에 3개 클래스가 있음).

| fold | test bearings |
|---|---|
| 0 | K001 KA03 KA06 KA16 KI07 KI21 |
| 1 | K002 KA04 KA07 KA22 KI01 KI18 |
| 2 | K003 KA05 KA08 KI03 KI08 |
| 3 | K004 K006 KA09 KI05 KI16 |
| 4 | K005 KA01 KA15 KA30 KI17 |

## 2. 결과 (실측, `results/summary.csv`, `metrics.csv`)
파일 2,159개, 3-class 우연 수준 BA 33.3%.

| 모델 | 윈도우 수 | Pooled BA | Macro-F1 | Fold BA 평균±SD | 최저 fold BA | majority가 틀린 bearing (/27) |
|---|---:|---:|---:|---:|---:|---:|
| MOMENT A (64 kHz, 8 ms) | 1,082,433 | 43.5 | 45.0 | 44.9 ± 17.4 | 25.6 | 15 |
| MOMENT B (8 kHz, 64 ms) | 134,220 | 53.7 | 52.2 | 51.3 ± 13.1 | 40.1 | 13 |
| **MOMENT C (4 kHz, 128 ms)** | 67,061 | **62.5** | **62.1** | **64.9 ± 10.6** | 52.4 | 11 |
| MOMENT nested (내부 CV로 A/B/C 선택) | – | 61.0 | 60.8 | 62.5 ± 14.8 | 40.1 | 11 |
| stats A | – | 45.0 | 44.5 | 47.3 ± 14.6 | 25.6 | 13 |
| stats B | – | 48.5 | 47.8 | 49.7 ± 8.6 | 41.9 | 12 |
| stats C | – | 48.4 | 48.8 | 49.7 ± 9.4 | 34.6 | 10 |
| stats nested | – | 48.7 | 47.5 | 50.1 ± 8.3 | 41.9 | 12 |

Fold별 BA (%):

| fold | MOMENT A | B | C | stats B | stats C |
|---|---:|---:|---:|---:|---:|
| 0 | 49.0 | 69.9 | 64.4 | 44.0 | 34.6 |
| 1 | 25.6 | 40.7 | 60.7 | 41.9 | 55.8 |
| 2 | 70.8 | 59.9 | 65.6 | 44.7 | 46.6 |
| 3 | 46.5 | 45.8 | 81.5 | 60.6 | 55.2 |
| 4 | 32.6 | 40.1 | 52.4 | 57.2 | 56.4 |

클래스별 (pooled, MOMENT C): healthy P/R/F1 65.8/70.4/68.0 · inner 51.9/52.1/52.0 · outer 67.6/65.1/66.3.
Confusion matrix (행 = 정답 healthy/inner/outer): C `[[338,102,40],[86,375,259],[90,245,624]]` → `results/confusion_matrix.png`.

**내부 CV에 따른 조건 선택**: 외부 fold마다 내부 CV 최고 조건은 C, C, C, C, B였음 (내부 BA, C: 57.5/67.2/56.1/59.2/68.2). 내부 검증 기준으로 **C를 주 설정으로 채택**함.
외부 테스트 결과는 이 선택에 쓰지 않았음. nested 결과(61.0)가 C 고정(62.5)보다 약간 낮은데, fold 4에서 B를 골랐기 때문임.

### Bearing별 (MOMENT C 정확도, `metrics.csv` level=bearing)
- healthy: K001 1.00, K002 **0.09**(inner로 오분류), K003 1.00, K004 0.75, K005 0.40, K006 0.99
- inner 인위 손상: KI01 1.00, KI03 **0.00**, KI05 0.15, KI07 0.19, KI08 0.22 → 5개 중 4개 실패
- inner 실제 손상: KI16 1.00, KI17 0.96, KI18 1.00, KI21 0.16
- outer 인위 손상: KA01 0.16, KA03 0.99, KA05 0.71, KA06 0.29, KA07 0.94, KA08 1.00, KA09 1.00
- outer 실제 손상: KA04 1.00, KA15 0.41, KA16 1.00, KA22 0.26, KA30 0.05
- bearing 정확도가 0 또는 1 근처로 양극화됨 → **실효 표본은 파일 2,159개가 아니라 bearing 27개**. 한 bearing의 80개 파일은 서로 독립 표본이 아님.

### 민감도 (`results/sensitivity.csv`)
- 시간축 정상 파일(1,568개)만으로 다시 학습 (같은 fold): MOMENT A 41.4 / B 49.7 / C 60.9, stats A 35.0 / B 47.2 / C 43.0 → 순위 C > B > A와 MOMENT 우위가 유지됨.
- 손상 유래별 (주 예측 사용, healthy 파일 포함): MOMENT C — healthy+인위 58.1, healthy+실제 67.7. 인위 inner 손상(소형 EDM/engraver)이 가장 어려움.
- 운전조건별 BA (MOMENT C): N09_M07_F10 69.3, N15_M01_F10 56.0, N15_M07_F04 66.8, N15_M07_F10 58.0.
- **bearing bootstrap** (`results/group_bootstrap.json`; 클래스 안에서 bearing 복원추출 5,000회, 저장된 OOF 예측 사용, refit 변동은 포함하지 않음):
  MOMENT C 62.5 [47.4, 77.0], stats nested 48.7 [37.5, 60.0]. 차이 C − stats nested +13.8 [3.4, 25.1] (P(d≤0) = 0.005),
  C − B +8.8 [−2.4, 20.2], B − A +10.3 [−1.2, 22.7]. 단일 모델 BA의 95% CI 폭이 약 ±15pp임.
- 수렴: 모든 fit이 수렴함. 선택된 C가 grid 끝값인 경우가 30개 중 11개 (예: MOMENT C fold 0의 1e-4). 내부 CV 곡선이 평평해서 규제 강도 선택이 불안정함.

## 3. 해석
- **샘플링 레이트와 시간 범위가 함께 바뀜**: A→B→C에서 fs는 64→8→4 kHz로 낮아지고, 512-step이 담는 시간은 8→64→128 ms (1500 rpm에서 0.2→1.6→3.2회전)로 늘어남.
  C가 가장 좋다는 결과가 "저주파 대역이 유용해서"인지 "회전 주기를 여러 번 담아서"인지는 이 설계로 구분할 수 없음.
  C의 Nyquist는 2 kHz라 고주파 공진 대역(수 kHz – 30 kHz)은 제거됨. 그래도 C가 가장 좋다는 점은 MOMENT가 특성 결함 주파수(BPFO 약 77 Hz, BPFI 약 123 Hz @1500 rpm, 6203 기하로 계산한 값)의 주기 구조를 128 ms 안에서 일부 포착한다는 것과 맞음 (추정, 미검증).
- 기준선 대비: MOMENT C가 stats 최고값보다 pooled BA +13.8pp, fold 평균 +14.8pp. 다만 5-feature 통계량은 베어링 진단에서 약한 기준선임 (envelope spectrum/BPFO·BPFI 대역 에너지 기준선은 이번 범위에 없어 실행하지 않음).
- 그룹 간 변동이 큼: fold SD 10.6pp, bearing 27개 중 11개는 majority 예측이 틀림. 결과는 "결함 유형"보다 "bearing 개체"에 크게 의존함.

## 4. 문제점
1. bearing 수가 적음 (inner 9, healthy 6). 표본이 bearing 수에 묶여 있어 인코더 간 차이를 검출할 검정력이 낮음 (fold SD 약 11pp).
2. 인위 inner 손상 4/5 실패. 인위 손상과 실제 손상의 신호 특성 차이로 보이며, 클래스 내 이질성이 큼.
3. 시간축 이상 파일 29%, 손상 파일 1개, KA04 내부 중복 4개 (bearing 간 누수는 없음).
4. KI04·KI14를 제외했으므로 이들을 inner로 쓰는 선행연구와 수치를 직접 비교할 수 없음.
5. 선택된 C가 grid 끝값인 fit 11/30. 측정 세션과 bearing이 교락되었을 가능성.

## 5. 권고
**채택 후보 유지 (조건부)** — 2026-11-12 후속 분석(§6) 반영.
512-step MOMENT 임베딩(C, 4 kHz)은 우연 수준(33%)과 단순 통계량(약 49%)보다 확실히 높은 62.5% BA를 보여 정보가 있음.
반면 envelope 기준선(82.9%)보다는 20pp 낮음. 따라서 "공개 MOMENT가 도메인 신호처리와 경쟁력이 있다"고는 말할 수 없음.
그러나 이 과제의 목적은 인코더 사이의 비교임. 신호 안의 결함 정보가 분명하고(envelope 26/27 bearing 정답), 공개 Base와 강한 도메인 기준점 사이에 측정 가능한 차이가 있다는 점은 비교용 과제로서 장점임.
다만 envelope는 다른 정보와 귀납적 편향을 쓰는 실측 비교값이지, MOMENT의 성능 상한이나 목표가 아님. 이 차이가 사전학습으로 줄어든다는 보장은 없음.
조건:
- (i) 주 설정은 C로 고정
- (ii) 같은 fold에서 짝지은 차이와 bearing bootstrap CI를 보고
- (iii) envelope(A, 그리고 입력을 맞춘 B·C) 결과를 도메인 특화 기준점으로 함께 보고
- (iv) 인위/실제 손상 유래별 결과를 분리해서 보고
운전조건 OOD 교차표는 완전(조건별 20개)하여 후속 OOD 평가는 구성 가능함 (미실행).

## 6. 후속 분석 (2026-11-12, 검토 의견 반영, 실행 완료) — `followup/`
### 6.1 Envelope 기준선 (`05_envelope_baseline.py`)
- 설계 (결과를 보기 전에 고정):
  - 입력은 64 kHz 원신호(조건 A와 같은 구간).
  - 고정 대역 1–4 / 4–10 / 10–20 / 20–30 kHz에서 Butterworth BP → Hilbert envelope → FFT.
  - 파일별 실측 회전수 fr과 6203 기하로 FTF·BSF·BPFO·BPFI·fr의 1–3차 고조파 peak/median 로그비를 구하고, 여기에 대역 RMS를 더함 (64-d).
  - 같은 fold와 같은 nested LR 사용. 모든 fit이 수렴함.
  - 수정 1건: 창 폭을 "±2%"에서 "±max(2%, 1 bin)"으로 바꿈. 한 파일(KA05, win_A 513)에서 ±2% 창 안에 FFT bin이 없어 오류가 났기 때문이며, 결과를 보기 전에 고침.
- 결과:

| 모델 | Pooled BA | Macro-F1 | fold BA | majority가 틀린 bearing |
|---|---:|---:|---|---:|
| **envelope 64-d** | **82.9** [72.1, 92.2] | 83.6 | 95.2 / 65.4 / 95.2 / 81.0 / 75.1 | **1/27** (K002) |
| MOMENT C | 62.5 [47.4, 77.0] | 62.1 | 64.4 / 60.7 / 65.6 / 81.5 / 52.4 | 11/27 |
| stats nested | 48.7 [37.5, 60.0] | 47.5 | – | 12/27 |

  - MOMENT C − envelope **−20.4 [−31.1, −9.4]** (P(d≤0) = 0.9998). envelope − stats +34.2 [21.9, 46.7].
- 대역별 (`07_envelope_bands.py`, 16-d씩): 1–4 kHz 76.2 · 4–10 kHz 76.5 · 10–20 kHz 56.6 · 20–30 kHz 48.6.
  - 결함 정보는 주로 10 kHz 아래 공진 대역의 envelope에 있음.
  - 입력을 맞춘 비교는 §6.3 참조.

### 6.2 손상 유래별 오류 분석 (`06_error_analysis.py`, 저장된 OOF 예측, refit 없음)

| 클래스 / 유래 | bearing | MOMENT C 파일 recall | MOMENT majority 정답 | envelope recall | envelope majority 정답 |
|---|---:|---:|---:|---:|---:|
| healthy | 6 | 70.4 | 5/6 | 73.1 | 5/6 |
| inner 인위 (EDM 1, engraver 4) | 5 | **31.3** | **1/5** | 83.3 | 5/5 |
| inner 실제 | 4 | 78.1 | 3/4 | 88.4 | 4/4 |
| outer 인위 (EDM 1, engraver 3, drilled 3) | 7 | 72.6 | 5/7 | 97.9 | 7/7 |
| outer 실제 | 5 | 54.5 | 2/5 | 79.3 | 5/5 |

- MOMENT가 틀린 11개: K002, KI03/05/07/08(인위 inner, 모두 electric engraver), KI21, KA01(EDM), KA06(engraver), KA15/KA22/KA30(실제 outer; KA15·KA30은 plastic deformation).
  - **envelope는 이 중 10개를 맞힘** → 신호에 정보가 없어서가 아님. 현재 전처리·표현 추출 설정이 그 정보를 충분히 활용하지 못함 (§6.3에서 입력 효과와 파이프라인 효과를 분리함).
  - MOMENT의 인위 inner 오류는 주로 outer로 감 (200/400).
  - 손상 방법: drilled(KA07/08/09)는 3/3 정답, electric engraver는 8개 중 5개 오답.
- K002 (healthy, 수명 19 h)는 envelope와 MOMENT 모두 inner로 분류함 → bearing 고유 특성이나 세션 효과로 보이며, 라벨 문제 여부는 미확인.
- healthy+인위 / healthy+실제 BA: MOMENT 58.1 / 67.7, envelope 84.7 / 80.3, stats 36.5 / 64.3.

### 6.3 입력을 맞춘 envelope 비교 (`08_envelope_same_input.py`, 실행 완료)
- 배경: §6.1의 envelope는 64 kHz 원신호(A)를 쓰고, MOMENT 주 설정은 4 kHz(C)를 씀. 입력이 서로 달랐음.
  - 이렇게 된 이유: envelope 기준선은 베어링 진단의 관례대로 원신호의 kHz 대역 공진을 쓰도록 설계했음.
  - MOMENT 주 설정 C는 원 지시에 따라 내부 CV로 고른 것임. 두 설정을 맞추지 않은 것은 설계상 비대칭임.
- 같은 입력(sig_B, sig_C, 즉 resample_poly 이후 신호)에서 Nyquist 아래 고정 대역으로 envelope를 다시 계산함. 대역은 B 0.5–1 / 1–2 / 2–3.8 kHz, C 0.5–1 / 1–1.9 kHz이고, 나머지는 §6.1과 같음. 모든 fit이 수렴함.

| 입력 | MOMENT BA | envelope BA | MOMENT − envelope (bearing bootstrap) | envelope majority 오답 |
|---|---:|---:|---|---:|
| A 64 kHz | 43.5 | 82.9 | – | 1/27 |
| B 8 kHz | 53.7 | 81.6 | **−27.9 [−41.1, −16.1]** | 4/27 |
| C 4 kHz | 62.5 | 73.9 | **−11.4 [−21.0, −2.2]** | 5/27 |

- envelope A − C = +9.0 [−0.0, 18.4] (P = 0.025), A − B = +1.3 [−10.4, 12.6].
  - 4 kHz로 낮추면 envelope가 쓰던 정보의 일부가 빠지지만, 8 kHz 입력에는 대부분 남아 있음.
- 해석 (실측에 근거, 원인은 미분리):
  - 원래의 20.4pp 차이 ≈ 입력 대역 차이 약 9pp + 같은 입력에서의 파이프라인 차이 약 11pp.
  - B 입력에서 MOMENT와 envelope의 차이가 가장 큼 (28pp) → 정보가 입력에 남아 있어도 현재 MOMENT 파이프라인이 활용하지 못함.
  - 다만 이 차이에는 두 가지 귀납적 편향 차이가 섞여 있음.
    - envelope: 파일 전체 4 s에서 0.25 Hz 해상도의 스펙트럼을 구하고, 회전수로 결함 주파수를 겨냥함.
    - MOMENT: 64–128 ms 윈도우의 임베딩을 평균함.
  - 따라서 "사전학습 표현이 정보를 학습하지 못한 것"인지 "윈도우 길이·집계 방식의 한계"인지는 이 결과로 구분할 수 없음.

### 6.4 윈도우 임베딩 집계 방식 비교 (`09_pooling.py`, 실행 완료, 재추출 없음)
- 고정 조건: C 입력(4 kHz, 512/512), 같은 MOMENT 윈도우 캐시(`cache/win_C`, mean은 emb_C와 max diff 0으로 재현됨), 같은 5-fold, 같은 nested L2 LR. 모든 fit이 수렴함.
- 집계 방식: mean(768) · mean+std(1,536) · mean+max(1,536, 차원별 최댓값). `pool_nested`는 외부 fold마다 내부 CV로 집계 방식을 고른 결과임.

| 집계 | Pooled BA [bearing bootstrap] | Macro-F1 | fold BA 평균±SD | majority 오답 bearing | mean 대비 |
|---|---:|---:|---:|---:|---|
| mean (기존) | 62.5 [47.4, 77.0] | 62.1 | 64.9 ± 10.6 | 11 | – |
| mean+std | 60.0 [45.5, 74.3] | 59.8 | 59.6 ± 15.1 | 12 | −2.5 [−9.0, 3.3] |
| mean+max | 63.5 [48.9, 77.5] | 63.3 | 65.6 ± 10.2 | 12 | +1.0 [−1.4, 3.5] |
| pool_nested (선택: std/max/mean/mean/mean) | 61.7 [46.2, 76.5] | 61.2 | 64.1 ± 10.9 | 11 | −0.9 [−2.3, 0.2] |

- **인위 inner 손상 5개: 세 방식 모두 majority 정답 1/5로 변화 없음.** 파일 정확도 평균은 31.3 / 33.5 / 32.8%이고, KI03은 세 방식 모두 0.0임.
- mean+std는 일부 실제 outer 손상(KA15 0.41→0.73, KA30 0.05→0.41)을 개선했지만, KI17(0.96→0.26)과 KI21(0.16→0.01)을 악화시킴 → 전체적으로 개선 없음.
- 결론 (실측): 윈도우 간 변동성(std)이나 드문 국소 활성(max)을 추가해도 개선이 없음. **평균 집계는 MOMENT C와 envelope C 사이 11pp 차이의 주원인이 아님.**
  남은 후보는 RevIN이 지운 윈도우 진폭 정보, 128 ms보다 긴 주기 구조와 회전수 정보, 그리고 표현 자체이며, 모두 미검증임.
  RMS를 추가하는 실험은 도메인 특징과의 상보성 평가에 해당하므로 주 실험과 따로 보고해야 함.

### 6.5 시간 구간 분할 집계 (Temporal Pyramid Pooling) (`10_temporal_pyramid.py`, 실행 완료, GPU 재추출 없음)
- 고정 조건: C 입력(4 kHz, 512/512), 같은 윈도우 캐시, 같은 5-fold, 같은 nested L2 LR. 모든 fit이 수렴함.
  - 윈도우는 시작 샘플 순서로 정렬했고, 파일 안에서 연속(간격 512)임을 assert로 확인함.
  - 파일당 윈도우 30–36개(대부분 31개)이며, seg4 구간 크기는 예를 들어 8/8/8/7임.
- 방식: mean(768) · seg2 = `np.array_split` 2구간 평균 concat(1,536) · seg4 = 4구간(3,072). `seg_nested`는 외부 fold마다 내부 CV로 mean/seg2/seg4 중 하나를 고른 결과이며, 이것을 대표값으로 사전에 정함.

| 집계 | dim | Pooled BA [bearing bootstrap] | Macro-F1 | fold BA 평균±SD | majority 오답 | mean 대비 (paired bootstrap) |
|---|---:|---:|---:|---:|---:|---|
| mean (기존) | 768 | 62.5 [47.4, 77.0] | 62.1 | 64.9 ± 10.6 | 11 | – |
| seg2 | 1,536 | 64.5 [49.7, 78.4] | 64.0 | 66.6 ± 10.5 | 11 | +1.9 [−0.3, 5.3] (P = 0.066) |
| seg4 | 3,072 | 66.3 [51.5, 79.9] | 66.0 | 68.1 ± 11.6 | 11 | +3.8 [0.3, 8.3] (P = 0.009) |
| **seg_nested** (선택: mean, seg2, mean, mean, mean) | – | **62.8** [47.9, 77.3] | 62.4 | 65.2 ± 10.5 | 11 | +0.3 [0.0, 0.7] |
| mean+std (§6.4) | 1,536 | 60.0 | 59.8 | 59.6 ± 15.1 | 12 | −2.5 [−9.0, 3.3] |
| mean+max (§6.4) | 1,536 | 63.5 | 63.3 | 65.6 ± 10.2 | 12 | +1.0 [−1.4, 3.5] |

- **내부 CV는 seg4를 고르지 않았음**: 외부 fold 5개 모두에서 내부 BA가 seg4 ≤ mean이었음 (mean 0.575/0.672/0.562/0.592/0.682, seg4 0.556/0.672/0.547/0.582/0.678).
  - seg4의 +3.8pp는 외부 테스트에서만 보인 차이이고, 학습 데이터 안의 검증으로는 재현되지 않음.
  - 사전에 정한 대표값(seg_nested)은 mean과 사실상 같음(+0.3).
  - 테스트 점수를 근거로 seg4를 채택하지 않음.
- 개선된 bearing (seg4, mean 대비 정확도 변화 ≥ 0.2): **KI21**(실제 inner) 0.16 → 0.73, **KA05**(인위 outer) 0.71 → 0.99.
  - 실제 inner 손상 majority 정답은 3/4 → 4/4. 인위 inner 손상은 **1/5로 변화 없음** (KI03 0.00 / KI05 0.19 / KI07 0.29 / KI08 0.26).
  - majority 오답 bearing 수는 11개로 같음 (KI21이 정답으로 바뀐 대신 KA05는 이미 정답이었음).
- 구간 표현 유사도 (진단, `tpp_cosine.json`):
  - raw cosine은 공통 성분 때문에 모두 0.99 이상이라 정보가 없음.
  - 전체 평균을 뺀(centered) 경우, 같은 파일 안 4구간 평균 사이 cosine은 평균 0.91 (중앙값 0.95, 5백분위 0.71)임.
  - 참고값: 같은 bearing의 다른 파일 사이 0.66, 다른 클래스 파일 사이 −0.00. 클래스별로는 healthy 0.87, inner 0.92, outer 0.92.
  - 즉, 4 s 안 시간 구간별 표현은 파일 간 차이보다 훨씬 작게 변함.
- 결론 (실측):
  - 시간 구간 정보를 보존해도 사전에 정한 nested 평가에서는 개선이 없음. 일부 bearing(KI21, KA05)에서만 테스트 개선이 있었음.
  - 인위 inner 손상 실패는 그대로임.
  - 이 실험은 4 s 전체의 주파수 정보를 복원한 것이 아님. 구간 수 4는 약 1 s 단위이며, 결함 반복 주파수(약 77–124 Hz)와는 관계가 없음.

### 6.6 전통 특징 + MOMENT 결합 (Feature Augmentation, McMaster 방식) (`11_feature_augmentation.py`, 실행 완료, CPU)
- 블록:
  - stats_C (4 kHz 신호의 RMS/std/kurtosis/p2p/crest, 5-d)
  - env_C (같은 4 kHz 입력의 envelope, 32-d)
  - env_A (64 kHz envelope, 64-d)
  - moment_C (mean pooling, 768-d)
- 결합 방식은 두 가지임.
  - 단순 concat: 전체 StandardScaler.
  - 블록 가중: 학습 파일로만 fit한 StandardScaler 뒤에 MOMENT 블록에 α를 곱함. α ∈ {0, 0.1, 0.2, 0.5, 1}이고, α와 C를 각 외부 fold의 내부 bearing CV에서 함께 고름. α = 0이면 전통 특징 단독임.
- 같은 5-fold, 같은 내부 split 구성을 씀. 모든 fit이 수렴함.
  - 단일 블록 모델은 기존 결과(moment_C, stats_C, env_A)와 예측이 100% 같음 (재현 확인).

| 모델 | BA | Macro-F1 | fold BA 평균±SD | majority 오답 | 선택된 α (fold 0–4) | 전통 블록 단독 대비 Δ_embedding [paired bootstrap] |
|---|---:|---:|---:|---:|---|---|
| moment_C | 62.5 | 62.1 | 64.9 ± 10.6 | 11 | – | – |
| stats_C | 48.4 | 48.8 | 49.7 ± 9.4 | 10 | – | – |
| stats_C + moment_C | 62.4 | 62.3 | 64.8 ± 11.1 | 12 | 1 (고정) | +14.0 [2.3, 26.2]; moment_C 대비 −0.1 [−2.2, 1.5] |
| stats_C + moment_C (α) | 62.4 | 62.3 | 64.7 ± 11.1 | 12 | 0.1, 1, 1, 1, 1 | +14.0 [2.3, 26.4]; moment_C 대비 −0.1 [−2.7, 2.2] |
| env_C | 73.9 | 73.8 | 75.8 ± 7.6 | 5 | – | – |
| **env_C + moment_C** (주 분석) | 75.1 | 75.0 | 76.0 ± 10.4 | 5 | 1 (고정) | **+1.2 [−5.0, 8.2]** (P(d≤0) = 0.38) |
| env_C + moment_C (α) | 76.0 | 75.9 | 76.9 ± 7.9 | 4 | 0, 0.1, 0.1, 0.1, 0.1 | +2.0 [−1.4, 6.6] (P = 0.18) |
| env_A | 82.9 | 83.6 | 82.4 ± 13.0 | 1 | – | – |
| env_A + moment_C (보조) | 82.2 | 82.3 | 82.3 ± 13.4 | 3 | 1 (고정) | −0.8 [−8.5, 6.2] |
| env_A + moment_C (α) | 81.6 | 82.0 | 81.5 ± 15.1 | 2 | 0.2, 0.1, 0, 0, 0 | −1.3 [−3.8, 0.6] |

- 결과 (실측):
  1. **Stats + MOMENT는 MOMENT 단독과 같음** (−0.1pp). 진폭·충격 통계 5개를 더해도 MOMENT에 정보가 추가되지 않음.
     - McMaster에서 수준 정보가 보완된 현상은 재현되지 않음.
     - 이 5개 통계로 보완할 수 있는 RevIN 진폭 손실은 병목이 아님. 다른 진폭 표현은 미검증.
  2. **Envelope C + MOMENT C는 Envelope C 대비 +1.2 / +2.0pp이고 CI가 0을 포함함.**
     - 내부 CV는 MOMENT 블록에 작은 가중치(α = 0.1, fold 0은 α = 0)를 골랐음.
     - env_C 대비 bearing별 변화는 엇갈림. 좋아진 것: KA22 0.21 → 0.48 (concat) / 0.36 (α). 나빠진 것: KI07 0.61 → 0.39 (concat, α에서는 0.61), K002 0.30 → 0.05 (concat).
     - 인위 inner KI03(0.05 → 0.00)과 KI05(0.15 → 0.24 / 0.21)는 사실상 그대로임.
  3. **Envelope A + MOMENT C는 Envelope A보다 낮거나 같음** (−0.8 / −1.3). 내부 CV는 fold 3개에서 α = 0, 즉 MOMENT를 쓰지 않는 쪽을 골랐음.
- 결론: 현재 설정(공개 MOMENT Base, C 입력, mean pooling)에서는 MOMENT 임베딩이 envelope 특징 이상의 추가 정보를 제공한다는 근거가 확인되지 않음.
  - 이 결론은 공개 Base 한 개에 대한 것이며, 사전학습 효과 전반에 대한 결론은 아님. 같은 결합 설정으로 Base, CPT, Scratch를 비교해야 사전학습의 기여를 구분할 수 있음.
  - 다만 Δ_embedding이 양수인 것만으로는 사전학습 효과를 증명할 수 없음.

### 6.7 인위 손상 bearing 제외 (`12_real_only.py`, 실행 완료, CPU)
- 대상: healthy 6 + 실제 inner 4 + 실제 outer 5 = **15 bearing, 1,200 파일**. 각 bearing은 원래 fold를 유지함.
  - 원래 fold 2에는 K003(healthy) 하나만 남아 fold BA가 의미 없음 → pooled BA가 대표값임.
  - 각 외부 fold의 학습 set에 실제 inner bearing이 3개뿐이라, 내부 CV fold에 inner가 0–1개만 들어감 → C 선택이 불안정함 (C grid 끝값 다수).
- (a) **재집계**: 기존 모델(인위 손상 포함해 학습)의 OOF 예측을 15 bearing에서만 다시 평가함.
- (b) **재학습**: 15 bearing만으로 학습하고 평가함 (같은 nested LR). 모든 fit이 수렴함.

| 모델 | 전체 27 bearing BA | (a) 재집계 BA [CI] | (a) majority 오답 | (b) 재학습 BA [CI] | (b) majority 오답 |
|---|---:|---:|---:|---:|---:|
| MOMENT A (64 kHz) | 43.5 | 39.2 [25.1, 53.4] | 9/15 | 31.0 [18.6, 43.8] | 9/15 |
| MOMENT B (8 kHz) | 53.7 | 64.5 [48.0, 81.8] | 5/15 | 50.7 [31.3, 71.0] | 7/15 |
| MOMENT C (4 kHz) | 62.5 | 67.7 [48.9, 85.1] | 5/15 | 55.1 [39.8, 71.6] | 6/15 |
| MOMENT C seg4 | 66.3 | 73.2 [59.0, 87.6] | 5/15 | – | – |
| stats C | 48.4 | 56.0 [37.3, 72.1] | 6/15 | **65.6** [47.5, 83.7] | 5/15 |
| envelope C | 73.9 | 78.2 [66.3, 89.4] | 3/15 | **75.4** [58.9, 89.8] | 3/15 |
| envelope A | 82.9 | 80.3 [68.0, 91.1] | 1/15 | 73.0 [55.8, 88.0] | 2/15 |
| envelope C + MOMENT C | 75.1 | 81.4 [69.3, 92.2] | 2/15 | 54.5 [40.2, 70.6] | 5/15 |

- paired bootstrap:
  - (a) MOMENT C − stats C +11.7 [−1.0, 24.9], − env C −10.5 [−23.5, 1.1], env C + MOMENT − env C +3.2 [−3.2, 10.8].
  - (b) MOMENT C − stats C **−10.5 [−20.6, 0.1]**, − env C **−20.3 [−38.0, −2.7]**, env C + MOMENT − env C **−20.9 [−35.6, −5.9]**.
- 해석 (실측):
  - (a) 평가에서만 인위 손상을 빼면 모든 모델이 비슷하게 3–7pp 오름. 순위(envelope > MOMENT C > stats)와 MOMENT의 envelope 대비 열위는 그대로임.
  - (b) 학습에서도 빼면 MOMENT(768-d)는 55.1로 떨어져 stats(5-d, 65.6)보다 낮아짐. envelope C + MOMENT 결합도 envelope C 단독보다 21pp 낮아짐.
    - 실제 inner 손상 학습 bearing이 fold당 3개뿐인 상황에서 고차원 임베딩이 bearing 개체 특성에 과적합한 것으로 보임 (예: KI17 0.96 → 0.00, KA04 1.00 → 0.25).
    - 저차원 특징은 영향을 덜 받음.
    - 즉, 인위 손상 bearing은 평가를 어렵게 만드는 동시에, MOMENT 분류기에는 학습 다양성을 주고 있었음.
  - 15 bearing 설정은 독립 단위가 너무 적어(실제 inner 4) CI 폭이 ±15–20pp임. 인코더 비교용 주 설정으로는 부적합함. 인위 손상 bearing은 주 설정에 유지하고, 유래별 결과를 분리 보고하는 기존 권고를 유지함.
