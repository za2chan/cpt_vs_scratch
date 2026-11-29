# 논문 수정 사항(v3 기준) — 기존 주장 → 최종 코퍼스 사실 → 권장 수정

**기준 코퍼스**: v3(`final_retrain_v3`, 로더 v6)입니다. 모델은 `kamp_awesome_final_v3_nomax_{small,base,large}`이며, preflight가 `final_retrain_v3/expected_corpus.json`과 데이터셋별로 대조한 뒤 학습합니다. 근거와 변경 이력은 `outputs_v3/audit_report.md`, 표는 `outputs_v3/paper_tables.md`에 있습니다. 논문의 성능 결과는 v3 모델로 내야 합니다.

## 1. 포함 데이터셋 수

| 기존 주장 | 최종 코퍼스 | 권장 수정 |
|---|---|---|
| "92 candidates … yields 59 admitted datasets (57 A/A*/B + 2 T)" | 서버에 있는 Awesome 후보 87개 중 **49개**가 학습 윈도우를 냅니다(A/A* 36, B:group 11, B:time-reset 1, B:aligned-group 1). 0개 12개, holdout 9개, 제외 17개입니다. 전치(T) 처리 데이터셋은 남지 않습니다. ECO는 재실 0/1 라벨뿐이라 이진 규칙으로 빠졌고, Battery cycle life는 추출 불완전으로 제외했습니다. | "Of the 87 catalogue datasets retrieved, 49 contribute training windows." 92와 59는 쓰지 않습니다. 표 1의 Strategy T 행은 "not used in the final corpus"로 표기하거나 삭제합니다. |
| KAMP "16 additional candidate sources" | KAMP 16개 중 **14개 기여**합니다. KAMP 4(열풍건조)·5(산제 전처리)는 Lot마다 공정이 다시 시작되는 독립 배치라 Lot 단위로 나눴고, 각 36행·69행이라 0개입니다. | "14 of the 16 KAMP datasets contribute; two consist of independent lots shorter than one window." |
| 추가 공개 데이터 2종 | Bosch CNC Machining 학습 1,027,986, PHM 2018 Ion Mill Etching 학습 242,963. Siemens Four-Tank와 CFRP는 구간 경계 미확인, Superconductivity는 표 데이터로 제외합니다. | "about 1.03 M and 0.24 M" |
| (합계) | **학습 기여 데이터셋 65개 = Awesome 49 + KAMP 14 + Additional 2.** 검증 전용 데이터셋은 0개입니다. | 본문 표 A로 교체합니다. |

## 2. Holdout과 제외

| 기존 주장 | 최종 코퍼스 | 권장 수정 |
|---|---|---|
| 분류 holdout 4개(Gas Sensor Array Drift 포함), "11 held-out catalogue entries" | **holdout 9개** = 이상탐지 3(High Storage System, BATADAL, Plant Fault Detection) + 분류 3(Tennessee Eastman, Turning/Chatter, Hydraulic System) + 예측 3(Appliances Energy, Tetouan Power, Coal-Fired Boiler). 로컬 TE 폴더의 내용은 Additional TEP(Rieth et al. 2017, DOI 10.7910/DVN/6C3JR1)입니다. Gas Sensor Array Drift는 특징 추출 표라 D:tabular입니다. | 세 과제 × 3개로 쓰고 TE는 Rieth et al. 2017을 인용합니다. "two TE entries" 각주와 Gas Drift의 "remains reserved"는 삭제합니다. |
| "Excluded (D:tabular / format / duplicate / no_numeric) 22" | 제외 17개 = D:tabular 14(AssetOpsBench 포함) + D:format 3(Green House Gas, NASA_12, Battery cycle life). D:duplicate와 D:no_numeric에 해당하는 데이터셋은 없습니다. | 표 1의 D:duplicate와 D:no_numeric 행을 삭제합니다. 부록 표 C로 교체합니다. |
| "CMAPSS/Turbofan … only its redundant re-uploads are dropped" | C-MAPSS(FD001–FD004)는 512 cycle 이상인 엔진 2대에서 39개를 기여합니다. PHM 2008은 별도 데이터이며 0개입니다. | "C-MAPSS is included (two engines with ≥ 512 cycles)." |
| 부록 A.1 NASA_21 "Accelerated Battery Life Testing" | NASA PCoE #17 **Turbofan Engine Degradation Simulation-2(N-CMAPSS)**, Chao et al. 2021. 학습 2,548,627개(21.1%, 최대)이고, C-MAPSS와 같은 윈도우는 0개입니다. | 이름과 설명을 바꿉니다. |
| 부록 A.1 battery cycle life "T, 594 files, 829 windows" | 594개 parquet는 원본 `.mat` 참조 배열(약 104만 개)의 약 0.06%를 셀·사이클·변수 식별 정보 없이 꺼낸 조각입니다(조각 안의 값 순서는 원본과 같음, 시간축·배치 날짜 포함). 제외했습니다(원본: Severson et al. 2019, data.matr.io/1). | 제외 표로 옮기고 "incomplete extraction"으로 적습니다. |

## 3. 전처리 — 모든 소스에 같은 규칙(본문 §3.1.3–3.1.4)

권장 서술: "**All sources (catalogue, KAMP and the additional datasets) are processed by the same loader with the same rules**". 규칙 전체는 표 E에 있습니다.

| 항목 | 최종 규칙 | 권장 수정 |
|---|---|---|
| 파일 선택 | 같은 기록을 두 번 내보낸 파일은 한쪽만 읽습니다. 라벨 전용 파일, 메타데이터, 요약표는 읽지 않습니다. | 한 문장을 추가합니다. |
| 숫자 변환 | 문자열 열은 앞뒤 괄호를 뗀 뒤 50% 이상 숫자로 바뀌면 사용합니다(리스트 형식으로 저장된 Robot Arm 복구). | A* 설명에 반영합니다. |
| 열 제외 | 시간·달력, 행 번호(`Unnamed*`, `index`, 이름 없는 열), ID·로트, 라벨·검사 결과·실험 조건(예: Gas sensor의 주입 가스 농도), 상태·알람·에러 코드, 누적 카운터를 뺍니다. | 범주를 명시합니다. |
| 분할 | 엔티티, 배치(시간 리셋), 비행, Lot 단위로 나눕니다. Lot마다 공정이 다시 시작되는 경우(KAMP 4·5)는 나누고, 같은 욕조의 연속 기록에 Lot만 표시된 경우(KAMP 7·8)는 나누지 않습니다. | 판단 기준을 한 문장으로 적습니다. |
| 결측 | 분할 후 구간 단위로 계산합니다. 결측 30% 이상인 열은 제거합니다. **연속 32행 미만**은 선형 보간하고(시작·끝은 끝값으로 연장), **32행 이상**은 그 자리에서 분할하며 512 미만 조각은 버립니다. | 32를 명시합니다. |
| 상수·이진 열 | 구간 안 관측값이 **2개 이하**인 열(상수, 상태 플래그, on/off, 2단 설정값)을 제거합니다. 로더에는 열 표준편차 < 1e-6 규칙도 있지만, v3 코퍼스에서 이 규칙에 걸리는 열 40,825개(구간 단위)는 상수 39,910개, 2값 913개, 값이 수치적으로 0인 열 2개(윈도우 0개)뿐입니다. 따라서 두 서술은 같은 코퍼스를 뜻합니다(`outputs_v3/overlap/column_std_rule.csv.gz`). | "*columns that are constant or take at most two distinct values within a segment are removed*"(표준편차 기준은 본문에서 생략 가능). 부록 각주 권장: 값이 큰 상수 열은 float32 반올림 때문에 윈도우 표준편차가 0이 아니게 나오므로, 열 단위 제거가 필요합니다(이 규칙이 없으면 상수 윈도우 12,051개가 들어감). |
| 패딩 | **ManyWells만** 패딩합니다(500행 유정 → 왼쪽 12칸 0 패딩, 윈도우 115,885개 = 학습의 0.96%, 전부 학습 쪽). 다른 짧은 구간과 잔여분은 버립니다. | "Only ManyWells …" |
| 윈도우 점검 | NaN/±Inf를 0으로 바꾼 뒤, 비유한 float32 표준편차 윈도우와 표준편차 < 1e-6 윈도우를 버립니다. | 순서를 명시합니다. |
| 학습·검증 분할 | (세그먼트, 채널, 결측 없는 조각) 단위로, 윈도우 2개 이상이면 뒤쪽 `max(1, int(n × 0.02))`개를 검증으로, 1개면 학습으로 보냅니다. 검증은 기록용입니다. | 식과 용도를 명시하고, "index non-overlap" 수준의 주장으로 유지합니다. |
| 마스크 | 패딩 = 0, 보간 위치는 관측(1)으로 취급합니다. 마스킹·loss는 관측 위치에서만 합니다. | 한 문장을 추가합니다. |

## 4. 통계

| 기존 주장 | 최종 코퍼스 | 권장 수정 |
|---|---|---|
| ≈ 23.2 M windows / "≈ 12.4 million training windows" | **학습 12,063,332 / 검증 750,923** | 교체합니다(초록: "12.1 million"). |
| Validation windows | 750,923개, **실제 검증 비율 5.86%**(Awesome 5.55%, KAMP 7.32%, Additional 7.98%; 데이터셋별 0–50%). 검증의 81.0%가 윈도우 50개 미만 조각의 "최소 1개" 규칙에서 나옵니다. | 5.86%와 이유를 씁니다. 0.02는 설정값으로만 표기합니다. |
| Maximum share | N-CMAPSS **21.1%** | 교체합니다. |
| "15 largest ≈ 95%"; "XJTU-SY ≈ 54% of files" | 상위 5 / 10 / 15개 = **64.1% / 87.6% / 94.7%**. XJTU-SY는 기여 파일 15,962개 중 9,216개(**57.7%**)입니다. | 교체합니다(65개 기준). |
| 1.45 B / 13.0 B / 44.3 GB | 다변량 행 **1,574,434,717** / 유한 스칼라 값 **7,153,894,838** / 기여 원본 파일 **30.05 GB**(15,962개) | 교체하고 단위를 각주로 밝힙니다. |
| 채널 수 통계("per-file channel count median 2, mean ≈ 8.9") | 데이터셋별 채널 수는 범위로 보고합니다(표 B). 65개 중 23개는 범위가 있습니다. 원인은 파일별 열 구성 차이(S)와 구간별 결측·상수·2값 열 제거(C)이고, 데이터셋마다 표 B의 "Ch. range" 열에 표시했습니다(`audit_report.md` §4.4). | 파일 단위 평균은 삭제하고, "the number of channels can differ between files and segments of one dataset …; Table B reports the range" 한 문장을 추가합니다. |
| "two passes" | 2 에폭 × 5,890 step × 2,048 = 24,125,440 샘플(에폭마다 612개가 `drop_last`로 빠짐). 고유 학습 윈도우는 12,063,332개입니다. | v3 학습 로그로 확인 후 기재합니다. |

## 5. KSIC

| 기존 주장 | 최종 코퍼스 | 권장 수정 |
|---|---|---|
| 그림 2 "14 of the 25 categories"; 초록 "14 domains" | 65개 모두 **C부문 12개 중분류**에 배정됩니다. 데이터셋 수 / 학습 점유율: C29 21 / 41.4%, C31 3 / 28.3%, C28 11 / 12.7%, C19 4 / 7.9%, C27 4 / 3.2%, C26 4 / 2.1%, C21 1 / 1.8%, C25 8 / 1.2%, C22 2 / 1.0%, C20 2 / 0.3%, C10 4 / 0.1%, C24 1 / 0.0%. | "**12 of the 25 division-C categories**". 비제조 성격 데이터 5개는 "closest division" 각주를 답니다. |

## 6. 이름과 출처(부록 표 G)

- 표 이름은 짧은 이름을 씁니다. 공식 제목, DOI, URL은 별도 열에 둡니다.
- 바로잡은 이름: NASA_21 → N-CMAPSS, NASA_5 → NASA Battery(aging), Steel → UCI #851 Steel Industry Energy Consumption(로컬 파일은 Kaggle 사본).
- Kaggle 사본은 원 기관을 인용합니다.

## 7. 다운스트림 중복 투입

v3 학습·검증 윈도우 12,814,255개를, 다운스트림 11개 과제와 holdout 9개 폴더의 모든 512값 구간(stride 1)과 비트 단위로 대조했습니다. 학습하지 않은 AI4I와 AssetOpsBench를 대조군으로 함께 돌렸습니다. 결과는 `outputs_v3/overlap/`에 있습니다.

| 대상 | 일치 위치 | 일치한 사전학습 윈도우 |
|---|---:|---:|
| NoBOOM | 2,784 | 20 |
| TEP(다운스트림 사본) / TE 폴더 | 26 / 3,072 | 23 / 23 |
| SAMYANG | 101 | 12 |
| BATADAL | 13 | 6 |
| HRSS / Plant Fault / Hydraulic | 1 / 6 / 6 | 1 / 1 / 1 |
| Turning, Appliances, Tetouan, Coal-Fired | 0 | 0 |
| 대조군 AI4I / AssetOpsBench | 32 / 0 | 4 / 0 |

- **일치 구간의 성격**: 모든 일치 구간(대조군 포함)은 고유값이 **2개 이하**입니다.
  - 다운스트림 쪽: 라벨·플래그·회차 열(`ATT_FLAG`, `Labels`, `Anomaly`, `outlier`, `simulationRun` 등)
  - 사전학습 쪽: 서로 무관한 데이터셋의 상태성 구간(Panasonic, Plastic Extrusion, PHM2018, Household Power, Versatile, KAMP 9·12)
- **결론**: **평가 신호가 그대로 사전학습에 들어간 흔적은 없습니다.** 다운스트림 과제의 입력 신호와 일치한 경우는 없었습니다. final_post에서 보이던 행 번호 카운터 일치(고유값 512개)는 사라졌습니다.
- **한계**:
  - 정확 일치만 찾습니다. 재스케일·리샘플된 사본은 찾지 못합니다.
  - 첫 16값이 상수인 윈도우는 검사 사각지대입니다.
  - 다운스트림 TEP의 Faulty 사본 2개는 손상돼 원본 TE 폴더로 대신 검사했습니다.
  - SK Chemical은 데이터가 없습니다.
- **사전학습 내부 중복**: 12,814,255개 중 내용 기준 고유한 것은 **12,256,461개**(중복 사본 557,794개)입니다. 학습·검증에 걸친 동일 내용 그룹은 1,725개(31,483개 윈도우)입니다. 대부분 상수·2값 구간과 N-CMAPSS 비행 조건 채널의 재사용입니다.

권장 문장: "*Held-out benchmark folders are excluded at the folder level, and an exact-content scan of all downstream data against every pretraining window found no copied evaluation signal (only coincidental two-valued stretches).*" MOMENT 원본 사전학습 데이터에 대한 단서(v0.35)는 유지합니다.

## 8. 데이터 처리 각주(부록 권장)

- PHM 2018: 원본 CSV에서 같은 시각의 행 117,533개(0.14%)를 하나로 정리한 변환본을 사용했습니다.
- Gearbox Fault Detection: 변환 과정에서 파일마다 첫 데이터 행이 열 이름으로 쓰였습니다(파일당 1행 손실).
- Panasonic 18650PF: 같은 측정을 두 번 내보낸 `_meas` 파일은 한쪽만 사용했습니다.

## 9. 용어

- `inventory`는 삭제합니다.
- `catalogue`는 Awesome 외부 목록을 가리킬 때만 씁니다.
- 수집 경로는 Awesome / KAMP / Additional public datasets입니다.
- 분야(KSIC)는 수집 경로와 별도 열로 둡니다.
