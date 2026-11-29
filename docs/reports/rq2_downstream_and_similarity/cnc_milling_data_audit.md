# CNC Milling 2025 — 데이터 감사 (data_audit)

작성 2026-11-11. 수치는 원본 `raw_data.zip`을 직접 읽어 계산함 (`01_audit.py` → `audit/cycles_audit.csv`).

## 1. 원본 확보
- figshare 10.6084/m9.figshare.28589216 v1 (2025-04-18): `raw_data.zip` 25,345,272,829 B, **md5 615fef19c51344a163acea913d3f7f22 = figshare supplied_md5**;
  `metadata.xlsx` (md5 ef0845b6…), `FeatureAndMetadata_Milling.csv` (md5 cbcad3f9…) → `/mnt/workspace/jaechan_lee/data/cnc_milling_2025/raw`.
- 원논문: Piecuch & Żabiński, Sci Data 12 (2025), s41597-025-04923-y. 본문과 Table 1–4 확인함.
- 후속 4-class 논문 (Shen, Liu, Shi, J. Eng. Appl. Sci. 2026, s44147-026-01210-4): **본문 미확인**. Springer 페이지가 봇 차단(JS challenge)이라 접근하지 못했고,
  Crossref 초록만 확인함. 초록 내용: FeatureAndMetadata_Milling.csv(통계 특징) 사용, mean imputation, Min–Max, Z-score 이상치 제거, Boruta-RF, LightGBM+XGBoost(WOA), accuracy 0.991.
  분할 방식(무작위/공구 단위)은 초록에 없어 확인하지 못함.

## 2. 사이클 · 공구
- zip 안에 CSV 968개 = metadata 968행 (누락 0, 여분 0). 이름 규칙 `P<sample>_F<layer>_C<cycle>`. CSV 크기 중복 0.
- 공구 14개 (MillingToolType 1: 10개·617 사이클, Type 2: 4개·351 사이클). ToolIndex별 사이클 수:

| Tool | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 101 | 102 | 103 | 105 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 사이클(실제) | 48 | 44 | 41 | 51 | 28 | 124 | 116 | 149 | 15 | 1 | 84 | 82 | 60 | 125 |
| 논문 Table 4 CycleToFailure+1 | 50 | 50 | 41 | 54 | 30 | 127 | 116 | 150 | 15 | 1 | 84 | 85 | 60 | 125 |
| Healthy/Slight/Moderate/Severe | 13/11/11/13 | 10/12/12/10 | 11/10/10/10 | 13/11/13/14 | 7/7/7/7 | 30/32/31/31 | 29/29/29/29 | 38/37/37/37 | 4/4/3/4 | 0/0/0/1 | 21/21/21/21 | 21/21/19/21 | 15/15/15/15 | 32/31/31/31 |

- **원본과 논문 사이의 차이**: Table 4의 CycleToFailure(첫 사이클 값)는 metadata 최댓값과 14개 공구 모두 일치함.
  그러나 0…max 범위에서 **CycleToFailure 값 20개가 비어 있음** (tool 2: 17,18,30 / 3: 2,3,11,38,41,45 / 5: 30,38,43 / 6: 1,28 / 7: 1,106,107 / 9: 3 / 102: 34,35,80).
  tool 2에는 같은 값이 중복(16 두 번)된 경우도 있음. Table 4 기준 988 사이클 대비 968 사이클.
  metadata 행 순서상 CycleToFailure가 단조감소하지 않는 공구: 2, 5, 103.
  `CycleToFailureNormalized = CycleToFailure / 공구별 max` (최대 오차 0). 따라서 빈 사이클이 있어도 정규화 값에는 영향이 없음 (사이클 기록만 빠진 것으로 보임, 원인 미확인).
- Tool 11 (P114_F01_C1): 첫 사이클에 파손됨. 논문은 이를 outlier로 보되 데이터에는 남겨 두었고 "13 partitions" group CV를 권고함 → **주 평가에서 제외** (967 사이클, 13 공구).
- HardnessMean 범위는 Table 4와 일치함.

## 3. 신호 · 채널
- 22열 헤더가 논문 Table 2와 968/968 일치: Timestamps-Acc(ms), 가속도계 8개(spindle +Y,−Z,−X / X축 +Z,−X / Y축 +Z,+Y,−X), Timestamps-Current(ms), 전류 12개(spindle·X·Y·Z × L1–L3).
- **진동 25 kHz 확인**: 모든 사이클의 Acc dt = 0.04 ms (0.04에서 벗어난 dt 0개, 공백 0개).
  **전류 500 Hz 확인**: Current dt = 2 ms, 앞쪽 연속 행에만 값이 있음 (진동 행 수의 1/50). 시작·끝 시각이 진동과 동일함. 전류는 이번 파일럿에서 사용하지 않음.
- 값: 진동은 ADC 정수 count (968개 모두 정수, int16 범위) → int16으로 저장. g 변환(식 1, 감도 98.8–101.7 mV/g)은 적용하지 않음.
  RevIN과 StandardScaler가 채널별 상수배를 상쇄하므로 MOMENT/통계 기준선 결과는 바뀌지 않음.
- 결측 NaN 0, 상수 채널 0.
- **클리핑**: 12개 사이클에서 spindle 가속도계(+Y 12, −Z 4, −X 6)가 ADC 한계(±32,767)에 닿음. 최대 비율 15.7%(P112_F01_C1, +Y).
  이 중 7개는 파손 사이클(CycleToFailure = 0: P007_F01_C2, P008_F03_C2, P016_F01_C2, P036_F03_C5, P041_F01_C1, P114_F01_C1, P119_F07_C1)이고, 함께 최대 1.6 s(41,438 샘플)의 상수 구간이 있음.
  나머지는 tool 10의 처음 두 사이클(P112_F01_C1/C2)과 P006_F01_C1, P017_F03_C1, P112_F02_C2. 공개된 그대로 유지함.
- 사이클 길이 8.1–198.9 s (중앙값 56.6 s). 각 layer의 C1은 중앙값 145 s로 C2–C7(44–62 s)보다 길다 (진입 경로 포함으로 보임).

## 4. 512-step 윈도우 (25 kHz, 512 샘플 = 20.48 ms, stride 512, 사이클 경계 넘지 않음)
- 사이클당 397–9,712개 (중앙값 2,762, 5–95% 구간 1,744–7,377). 클래스별 중앙값 2,868 / 2,733 / 2,752 / 2,647.
- 전체 3,185,308 윈도우/채널 × 8채널 = **25,482,464 channel-window** (968 사이클; 주 평가 967 사이클은 3,177,612 × 8).
- 20.48 ms 윈도우 = 3,200 rpm(53.3 Hz) 스핀들 약 1.1회전 (공구 날 수는 논문에 없어 날 통과 횟수는 계산하지 않음). 수명 단계처럼 수십 초 규모의 변화는 시간 평균된 임베딩으로만 담김.

## 5. 라벨
- 원본 `CycleToFailureNormalized` r 사용. Healthy r ≥ 0.75 (1.0 포함), Slight 0.50 ≤ r < 0.75, Moderate 0.25 ≤ r < 0.50, Severe 0 ≤ r < 0.25.
  경계값 정확히 일치하는 사이클: 0.75 3개, 0.50 5개, 0.25 3개 (모두 상위 클래스로 들어감).
- 968 사이클 생성 결과 **244 / 241 / 239 / 244 = 후속 논문 수치와 정확히 일치**. 주 평가(tool 11 제외) 244 / 241 / 239 / 243.
- **라벨은 공구 마모량을 직접 측정한 값이 아니라 정규화된 Tool Life Stage(잔여 사이클 비율)임.** 공구마다 수명(15–150 사이클)과 조건(ADOC/RDOC/홀더)이 달라, 같은 단계라도 실제 마모 상태는 다를 수 있음.
- 그룹 CV 가능성: tool 11을 제외한 13개 공구는 모두 4개 클래스를 가짐 → leave-one-tool-out으로 모든 test fold에 4개 클래스가 있음.
