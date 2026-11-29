# McMaster Tesla Model 3 2170 — 단변량 단자전압 예측 (미관측 셀 및 해당 부하 설정으로의 전이)

입력: 과거 단자전압 512점(1 Hz)만. 타깃: 다음 30 s / 96 s 전압 전체. 같은 예측 시작점(stride 512)을 두 horizon에 공유.
leave-one-cell-out 3-fold (m80 / m448-N / m1000). 각 셀은 차량 부하 설정(payload·HVAC)이 다르므로 결과는
**"미관측 셀 및 해당 부하 설정으로의 전이"** 이다. 상세 설정: `config_used.json`.

## 재실행
```bash
bash run_all.sh        # 01 audit → 02 windows → 03 ridge/persistence → 03b analog 진단 → 04 MOMENT → 05 집계
```
원자료: Borealis doi:10.5683/SP3/ZVTR4B v3.0 `1-Open Data_Updated_30_06_2026.zip` (md5 b05b8bf5…) →
`/mnt/workspace/jaechan_lee/data/mcmaster_tesla2170/raw`.

## 데이터 사용 내역 (실제 파일 대조)
- 공개 셀 m80(Ch1), m448-N(Ch3), m1000(Ch4) — 공식 설명과 일치. 6개 온도 × 10개 공개 drive cycle
  (REORDERED1–8, HWCUST1, HWGRADE1) = 셀당 60, 총 180 기록. Drive Cycles 폴더의 CC_CV_charge 181개와 characterization은 제외.
  HWGRADE2/HWCUST2/표준 4종은 공개 데이터에 없음(blind) → README의 HWGRADE2=HWGRADE1 중복 이슈는 해당 없음.
- 필드: `meas` struct, TimeStamp(MATLAB datetime 객체, 미해석), Time(s, Arbin test-time 상대 카운터), Voltage(V), Current(A, 음수=방전),
  Battery_Temp_degC, Ambient_Temp_degC, Cycle_Label, Test_Cell. 공식 문서와 대소문자 차이(`_degC`).
- 1 Hz 확인: 정상 구간 dt 0.93–1.02 s. 결측 0, Time 감소/중복(dt≤0) 0.
- 이상: (a) Test_Cell 배열 길이가 다른 필드보다 1–60개 김(180/180, 값은 폴더 셀과 일치). (b) Ambient_Temp 필드가 0°C 파일 30개 모두 1, 40°C m448-N 2개는 0,
  10/40°C 일부는 25 혼재 → 온도 메타데이터는 폴더/파일명 기준. (c) Time이 거의 멈추는 구간(dt≈0): m1000 40°C HWGRADE1(19,762점),
  m448-N 40°C REORDERED1(23,876점), m80 10°C HWGRADE1(336), -20°C HWCUST1 3개(25–256) 등 → |dt−1|>0.1 s를 모두 분할 경계로 처리해 해당 구간에서 윈도우를 만들지 않음.
- 중복: 전압 해시 완전 중복 0, 전류 변동 600점 블록(V,I) 해시 충돌 0 (`audit/duplicates.json`). Time 범위 겹침 287쌍은
  온도 블록마다 test-time 카운터가 재시작된 것(내용 충돌 없음)이라 제거하지 않음.
- 윈도우: 6,985 (m1000 2,054 / m448-N 2,614 / m80 2,317), 180 기록 모두 ≥1 윈도우.
- 검증 세트: 훈련 셀마다 온도별 2개 기록(전체 기록 단위, seed 42) → fold당 fit 96 / val 24 / test 60 기록. 모든 모델 동일 분할.
- 공통 프로파일: 모든 fold에서 10개 프로파일 전부 훈련·테스트에 공통.

## 결과 (MAE mV, 3셀 동일가중 평균; MOMENT는 head seed 3개 평균)
`results/summary_by_horizon.csv`, 셀별 `results/per_cell_results.csv`

| 모델 | 30 s MAE | 30 s 개선 | 96 s MAE | 96 s 개선 |
|---|---:|---:|---:|---:|
| persistence | 67.64 | 0 | 78.27 | 0 |
| ridge | 39.57 | +28.07 | 43.52 | +34.75 |
| MOMENT Base 공개 | 23.61 | +44.03 | 25.70 | +52.57 |
| 65개 혼합 v3 Base | 24.10 | +43.54 | 26.22 | +52.05 |
| (진단) 1-NN 유사구간 | 14.19 | +53.45 | 15.25 | +63.02 |

셀별 MAE 30 s / 96 s:
m1000 — pers 78.07/89.96, ridge 40.47/44.24, 공개 24.96/26.98, 혼합 20.56/22.53;
m448-N — 70.79/81.52, 41.25/44.96, 26.61/28.39, 30.41/32.37;
m80 — 54.06/63.33, 36.99/41.36, 19.25/21.73, 21.32/23.77.
모든 모델이 세 셀 모두에서 persistence를 개선. 공개 vs 혼합 순위는 셀에 따라 바뀜(m1000만 혼합 우세).

### 주의 1 — head seed 불안정
기존 프로토콜(OneCycle + patience 3)에서 일부 seed가 4–5 epoch에 조기 종료되어 MAE가 약 2배(≈40 mV)가 됨:
공개 m1000·m448-N seed 43, 혼합 m448-N seed 44(30 s)/43(96 s). 20 epoch까지 간 seed만 보면 공개 Base가
6개 셀×horizon 조합 모두에서 혼합보다 2–3.5 mV 낮음(예: 30 s m1000 18.3 vs 20.6). 즉 m1000에서의 혼합 우세는 seed 조기 종료의 영향.
(seed 제외는 사후 민감도 확인용이며 주 결과는 3-seed 평균.)

### 주의 2 — 셀 간 동일 주행 스케줄
1-NN 진단(입력 512점 z-정규화 후 다른 셀의 최근접 윈도우의 미래를 복사)이 모든 모델보다 좋음. 최근접 이웃의 76–87%가
다른 셀의 같은 프로파일·같은 시작 위치이며, 테스트 윈도우의 83–97%가 훈련 셀에 같은 (프로파일, 온도, 시작 위치)를 가짐.
이 분할은 "같은 속도 스케줄을 다른 셀·부하에서 재생"하는 성격이 강함. 같은 스케줄이 없는 윈도우(723개)에서도 MOMENT는
persistence 대비 개선(30 s +22.5 mV 공개 / +21.4 혼합)했지만 ridge 개선은 +4.8 mV로 작아짐 (`current_change_summary.csv`, threshold=schedule_match).

### 미래 전류 변화 구간
dI = max|I(t+k) − I(t−1)|, 임계값 = fold 훈련 셀 윈도우의 q75(30 s: 4.0–4.7 A, 96 s: 5.5–6.6 A), q90도 저장.
q75 이상 구간에서 persistence MAE 120.6(30 s)/124.4(96 s) mV, 개선량: ridge +69.7/+72.5, 공개 +90.0/+94.0, 혼합 +88.7/+92.8 — 세 셀 모두 유지.

### 예측 거리별 (96 s, `results/horizon_curve_H96.png`)
1 s: persistence 18.2, ridge 13.5, 공개 16.7, 혼합 15.7 → 첫 1 s는 ridge가 최선. 10 s 이후 MOMENT 두 모델 23–28 mV로 평탄, persistence 68→88.

## 검증 (`results/checks.json`)
원시 .mat 재로딩(m80_+25C_REORDERED1@2048): 마지막 입력→첫 타깃 Time 차 1.0009 s(윈도우 내 0.9991–1.0009),
입력·타깃 = 원시 Voltage 일치, persistence = 마지막 입력값 반복, V×1000 = mV. 모든 모델 테스트 윈도우 ID 일치(3 fold).
인코더 동결: 추출 전후 인코더 가중치 해시 동일, requires_grad 파라미터 0, eval 모드; head만 학습(49152×H+H).

## 미실행 조건 (`results/missing_conditions.csv`)
절삭, 베어링, 배터리, 절삭+베어링, 절삭+배터리, 베어링+배터리, 세 분야 전체 — 저장소·공유 체크포인트 폴더에 해당 체크포인트 없음.
65개 혼합 v3 Base는 '세 분야 전체'와 다른 조건으로 별도 보고. v3 코퍼스에는 다른 배터리 데이터(Panasonic 18650PF, NASA 배터리 등)가 있으나 McMaster Tesla 2170은 없음.

## 파일
- `audit/` 기록별 감사, 제외 파일, 중복, 세그먼트 · `data/` 윈도우·folds
- `results/window_manifest.csv`, `split_manifest.csv`, `fold_summary.json`, `checkpoints.csv`
- `results/per_window_mae_H{30,96}.csv`, `test_predictions_H{30,96}.npz`(window_id, y_V, 모델·seed별 예측 V), `preds/` 원본 및 튜닝 기록
