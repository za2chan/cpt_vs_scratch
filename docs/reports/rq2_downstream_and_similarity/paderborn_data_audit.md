# Paderborn Bearing — 데이터 감사 (data_audit)

작성 2026-11-11. 모든 수치는 실제 원본 파일에서 계산함 (`01_labels.py`, `02_signals.py`, `02b_dupcheck.py`).

## 1. 원본 확보
- 공식 페이지(https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download)의 다운로드 링크 →
  `https://groups.uni-paderborn.de/kat/BearingDataCenter/` 의 `<code>.rar` 32개 + `readme_versions.txt`
  (변경 이력: 2016-07-13 KI03 손상 기하 설명 수정 1건). md5: `audit/rar_md5.txt`.
- 각 rar = 측정 파일 80개(.mat) + fact sheet `<code>.pdf`("Profile of rolling bearing damage") + `measuring_log_<code>.pdf`.
- 32 bearing × 80 = 2,560개 .mat. 이 가운데 **N15_M01_F10_KA08_2.mat 1개는 읽을 수 없음**
  (scipy.io.loadmat `TypeError: Expecting matrix here`, 8.7 MB, rar CRC는 정상 → 원본 파일 내부 구조 손상). 제외하고 기록: `audit/unreadable_files.csv`.
- 논문: Lessmeier et al., PHME 2016 (`data/paderborn_bearing/PHME16_CM_bearing.pdf`), Table 4(인위 손상), 5(실제 손상), 7(정상).

## 2. 라벨 (개체 단위, fact sheet 기반)
fact sheet 2쪽의 `Component` 항목(손상별 OR/IR)을 모든 손상에 대해 합집합 → {OR}=outer, {IR}=inner, {IR,OR}=복합(제외).
손상 페이지가 없고 수명·하중 정보만 있는 bearing은 healthy. 파일명/폴더명(K/KA/KI/KB 접두어)은 사용하지 않았고, 사후 대조만 함.

| 라벨 | 인위 손상 | 실제 손상(가속수명시험) | 계 | bearing |
|---|---:|---:|---:|---|
| healthy | – | – | 6 | K001–K006 (run-in 1–>50 h) |
| inner | 5 | 4 | 9 | KI01 KI03 KI05 KI07 KI08 / KI16 KI17 KI18 KI21 |
| outer | 7 | 5 | 12 | KA01 KA03 KA05 KA06 KA07 KA08 KA09 / KA04 KA15 KA16 KA22 KA30 |
| **제외** | – | 5 | 5 | KB23 KB24 KB27 (IR+OR), **KI04, KI14** |

- **KI04, KI14 (메타데이터 불일치)**: fact sheet에는 손상 2개(IR pitting + **OR particle-caused indentation**, combination M)로 적혀 있으나
  논문 Table 5에는 "IR, M"(내륜만)으로 적혀 있음. 지시에 따라 복합/불일치로 보고 주 실험에서 제외함. 이 두 개를 inner로 쓰는 선행연구가 많으므로 비교할 때 주의.
- **KA08**: fact sheet의 Component가 `AR`(독일어 Außenring = 외륜)로 적혀 있음. 논문 Table 4에 OR로 나와 있어 outer로 매핑함 (해석 1건, `component_note`).
- 기타: KA16·KA30·KI17은 반복(R)/분산(distributed) 손상이지만 단일 부품이라 포함함. KI01의 damage method는 fact sheet에 n/a(논문 EDM).
- 상세 내역: `audit/bearing_labels.csv`, 원문 텍스트: `audit/factsheets/`.

## 3. 운전조건 · 파일 수
- 4개 조건(N15_M07_F10 / N09_M07_F10 / N15_M01_F10 / N15_M07_F04) × 20회 반복 × 4 s. 포함 bearing 27개 모두 조건별 20개
  (KA08 N15_M01_F10만 19개). 교차표: `results/bearing_class_opcond_crosstab.csv` → 클래스·조건별로 결측이 없어 **운전조건 OOD(조건 1개를 test로 두는 방식) 구성 가능**.
- 파일명 조건과 실측값 대조 (speed/torque/force 평균, 4 kHz): 2,559/2,559 일치 (불일치 0).
  speed 899–931 / 1,499–1,501 rpm, force 345–533 / 914–1,116 N은 공칭값과 맞음.
  torque 실측값은 M01 0.49–0.71, M07 0.74–1.33 Nm로 공칭값(0.1/0.7)과 차이가 있음(offset/scale). 순위로는 분리됨.
- 주 실험: 27 bearing, **2,159 파일** (healthy 480 / inner 720 / outer 959).

## 4. 채널 · 샘플링 · 길이
- Y 채널 7개: vibration_1, phase_current_1/2 (64 kHz, Raster `HostService`), force/speed/torque (4 kHz), temp_2_bearing_module (1 Hz). 모든 파일 동일.
- **진동 채널은 vibration_1 하나뿐** (PCB 336C04, 하우징 상단, charge amp LPF 30 kHz) → 채널 선택 문제 없음.
- measuring log 기재: 전류·진동 64 kHz, 기계량 4 kHz, 온도 1 Hz.
- 실제 길이: 256,001 샘플 1,042개, 255,999–256,005 대부분. 범위 249,940–299,038.
  시간벡터(float) 기준 정상 파일의 dt는 1/64 kHz의 0.93–1.12배로 양자화 지터 수준.
  **시간축 이상(major: 샘플 수가 ±64(1 ms) 넘게 벗어남, 64샘플 초과 공백, 또는 지속시간이 4 s에서 10 ms 넘게 벗어남) 751/2,559 (29%)**, 모든 bearing·클래스에 분포
  (주 실험 대상 2,159개 중 591개). 예: K002 N15_M01_F10_10은 4.0 s에 291,847 샘플(dt 0.27배 구간 약 5만 개, 실효 약 73 kHz),
  KI16 N15_M01_F10_4는 4.67 s, KA08 N15_M07_F10_11은 3.905 s, K001 N15_M07_F10_10은 7.4 ms 공백.
  → 주 실험은 공개된 대로 샘플 인덱스를 균일 64 kHz로 취급함. 시간축 정상 파일만으로 다시 학습한 민감도 결과는 `results/sensitivity.csv`.
- 결측/비유한값 0, 상수 구간 최대 6샘플, 클리핑 징후 없음(|max| 근처 샘플 비율 ≤ 8e-6).
- 512-step 윈도우 (stride 512, 파일 경계 넘지 않음, 남는 구간 버림):

| 조건 | fs | 512-step 시간 | 파일당 윈도우 | 윈도우 총수 (2,159 파일) |
|---|---|---|---|---:|
| A | 64 kHz | 8 ms | 488–584 (대부분 500) | 1,082,433 |
| B | 8 kHz | 64 ms | 61–73 (대부분 62) | 134,220 |
| C | 4 kHz | 128 ms | 30–36 (대부분 31) | 67,061 |

  파일당 사용 시간: A 3.91–4.67 s 중 약 4.0 s(500×8 ms), B 약 3.97 s(62×64 ms), C 약 3.97 s(31×128 ms) → 파일 전체를 거의 동일하게 사용함.
  회전 주기(1500 rpm = 40 ms, 900 rpm = 66.7 ms) 기준으로 A 윈도우는 0.2회전, B는 1–1.6회전, C는 1.9–3.2회전에 해당함.

## 5. 중복 · 누수
- 파일 단위 완전 중복 3그룹이 모두 KA04 내부에 있음: N09_M07_F10_KA04_{17,18}, N15_M07_F04_KA04_{6,15,20}, N15_M07_F04_KA04_{5,19} (중복 사본 4개).
  512-윈도우 해시 공유 1,500개도 전부 이 그룹에서 나옴. **bearing 사이 중복은 0** → bearing 그룹 분할에서는 누수가 없음. 공개된 그대로 유지함 (KA04 가중치만 4/80 늘어남).
- 분할 검증: 5개 fold 모두 train/test bearing 교집합 0 (`results/tuning.json` leak_check), inner CV도 bearing 단위.
- 알려진 한계: healthy·inner·outer 측정이 bearing마다 다른 날짜(measuring log 2014-06 – 2015-10)에 이루어져, bearing 고유 특성(장착 상태, 세션)과 클래스가 교락될 수 있음.
