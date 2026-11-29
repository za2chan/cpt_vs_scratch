# 최종 사전학습 코퍼스(v3) — 데이터셋별 시간축·샘플링 간격 근거

작성: 2026-11-05 (KST)
범위: 읽기 전용 조사. 데이터, 로더, 학습 설정, 체크포인트, 논문 수치는 바꾸지 않았습니다.

## 결과물

| 파일 | 내용 |
|---|---|
| `frequency_audit.csv` | 데이터셋별 요약 71행(65개 데이터셋; ManyWells·Panasonic·NASA Battery·SACAC·Fatigue는 하위 자료별 행). 필수 12열 뒤에 파일 집계 열(기여 파일·구간 수, 윈도우 수, 최빈·중앙값, 0·음수·큰 공백 수)을 붙임 |
| `outputs/timing_by_file.csv` | 기여 구간 171,059개마다 1행: 구간 행 수, 학습/검증 윈도우, 시간 단위, 양의 간격 최빈값·비율·중앙값·p01/p99·최소/최대, 중복(0)·역전(음수)·큰 공백(>2×, >10× 최빈값) 수, 윈도우 범위 안의 공백 수 |
| `outputs/timing_by_dataset.json` | 데이터셋별 양의 간격 히스토그램(유효숫자 4자리) 상위 8개와 카운터 |
| `outputs/special_checks.json` | IMS 스냅샷 구조, KAMP 7·8 Lot 내부/경계 간격, N-CMAPSS 비행 길이, Algae 블록 구조 |
| `outputs/subgroup_checks.json` | GREEND 지터 분포, Control loop RAW/SEL, NASA Battery 사이클 종류별, ManyWells 행 순서 검사, Genesis 중복 |
| `notes/web_research.md` | 공식 제공처·원저자 문서의 인용문과 URL, 접근 실패 목록 |
| `notes/schemas.txt` | 데이터셋별 첫 기여 파일의 스키마와 앞 5행 |
| `scripts/` | 재실행 코드(아래) |

CSV의 빈 칸은 0이 아니라 "해당 없음" 또는 "미확인"입니다.

### `verification_status` 값

| 값 | 뜻 |
|---|---|
| file-verified | 실제 기여 파일의 시간 열로 로더 구간 안 간격을 계산함 |
| file-verified; differs from documentation | 파일로 확인했으나 문서상 주기와 다름 |
| documented only (no time column in retained file) | 보관 파일에 시간 열이 없어 문서 값만 있음 |
| irregular (file-verified) | 파일로 확인했고 간격이 불규칙함 |
| not a time unit | 사이클·표본 번호·개체 순서처럼 물리 시간이 아님 |
| unresolved | 판단 불가(변환 결함 등) |

## 1. 조사 대상 확정

| 근거 | 값 |
|---|---|
| 실행 스크립트 | `final_retrain_v3/run_pretrain_final.sh`(data_source awesome + post_awesome + KAMP, seq 512, stride 512, val_split 0.02, 데이터셋별 상한 없음) |
| 학습 로그 | `final_retrain_v3/checkpoints/logs/20261029_031944/{preflight,small_train,base_train}.log`, `20261029_041859/{preflight,large_train}.log`: 학습/검증 12,063,332 / 750,923, steps/epoch 5,890, 기대값 `OK` |
| 체크포인트 설정 | `kamp_awesome_final_v3_nomax_small/train_config.json`: 같은 데이터 경로·인자 |
| 캐시 | `/mnt/data/MFM_data/_cache/awesome_windows/awesome_seq512_stride512_da376abb7a1b/`: `cache_config.json` n_train/n_val 일치, `build_info.json`의 code=`final_retrain_v3` |
| 데이터셋별 | 캐시 `domain_counts.json` 65개 학습 윈도우 수 = `expected_corpus.json` = 조사표 C열(전부 일치) |
| 구간·파일 목록 | `corpus_audit_final_post/outputs_v3/rebuild/awesome_{files,segments,pieces}` |

조사표 기준(65개, 12,063,332 / 750,923)과 서버의 최종 실행은 차이가 없습니다. 다른 판본(final_post 12,373,176, v2 12,057,907)은 섞지 않았습니다.

참고로 `final_retrain_v3/README.md`와 `CLAUDE_PROMPT.md`에는 이전 no_max 재현 기준값(KAMP 321,357, cache `dfc81a09…`)이 남아 있습니다. 실제 v3 학습은 이 값을 쓰지 않았습니다(문서 정리 대상).

## 2. 원자료 → 학습 입력 연결

- **로더 동작** (`final_retrain_v3/mfm/data/awesome_dataset.py`)
  - 파일을 `sorted(rglob)` 순서로 읽고, 구간을 `groupby(sort=False)`, 시간 리셋, 정렬된 키 파일로 나누거나 파일 전체를 하나의 구간으로 씁니다.
  - 구간 안에서는 **행을 정렬·리샘플링·집계·삭제하지 않습니다.** 결측 보간은 값만 채우고 행은 그대로 둡니다.
  - 시간 공백이 있어도 구간을 자르지 않습니다. 32행 이상 연속된 NaN이 있는 열만 그 열을 잘라 냅니다.
  - 따라서 학습 입력의 한 스텝 = 구간 안에서 연속한 parquet 두 행입니다.
- **재현 방법**
  - `scripts/timing_audit.py`는 v3 로더 모듈의 규칙(`GROUP_SPLIT_CONFIG`, `domain_config.yaml`)으로 구간을 다시 만듭니다.
  - rebuild 기록과 순서·행 수로 맞춘 결과, 실패 0건입니다(`outputs/problems.txt` 비어 있음).
  - 맞춘 구간의 윈도우 합은 학습 12,063,332 / 검증 750,923으로 정확히 일치합니다.
- **parquet 변환:** 원본 대비 변환 내역은 이전 감사(`outputs_v3/audit_report.md` §3)를 따릅니다. 이번에 새로 확인한 변환 문제는 §6에 적었습니다.

## 3. 우선 확인 항목

### A. 시간축 의미

**SECOM**
- 근거: UCI(`secom.names`)는 한 행을 "a single production entity"로, 타임스탬프를 "that specific test point"의 시각으로 정의합니다.
- 파일 실측:
  - 1,567행이 시간순으로 정렬되어 있습니다(역전 0).
  - 간격 중앙값은 38분, 범위는 60초–48.6시간이고 중복 시각이 33개입니다.
  - 파일 전체가 하나의 구간입니다(A 경로). 각 윈도우는 특징 1개를 연속된 512개 생산 개체에 걸쳐 본 것입니다.
- 기준 일관성:
  - 전략 문서(`awesome_domain_strategy_260922.md` 115행)는 "극도로 불규칙하나 reconstruction에 허용"으로 남겼습니다.
  - 그런데 같은 문서는 "행=웨이퍼, 열=추출 feature vector. 독립 샘플"인 Detecting Anomalies in Wafer Manufacturing을 D:tabular로 제외했습니다(154행).
  - 두 데이터 모두 개체별 특징 벡터입니다. 차이는 SECOM에 검사 시각이 있어 시간순 정렬이 가능하다는 점뿐입니다.
  - 따라서 현재 포함 근거는 "생산 순서 사건열"로 볼 때만 성립하며, 제외 기준과 엄밀히 일관적이지는 않습니다.
- 영향: 학습 872 윈도우(0.007%). 처리 여부는 판단이 필요합니다.

**ManyWells**
- 근거: HF README, GitHub 생성 코드(`notes/web_research.md` §15), `outputs/subgroup_checks.json`.

  | 하위 자료 | WEEKS | 행의 의미 | 우물 내부 lag-1 상관 | 기여 학습 윈도우 |
  |---|---|---|---|---|
  | sol-1 | 없음 | 행마다 조건을 무작위로 다시 뽑은 **독립 정상상태 시뮬레이션** | 5개 변수 모두 |r|<0.004 | 36,692 |
  | nsol-1 | 있음(주) | 주 단위로 경계조건이 변하는 정상상태 해. 초크는 행마다 무작위(lag-1 0.008) | PBH 0.86, FWAT 0.98 | 38,820 |
  | nscl-1 | 있음(주) | 폐루프 초크(lag-1 0.79) | 0.74–0.98 | 40,373 |

- WEEKS 간격: 1주가 91.6% / 98.2%입니다. 시뮬레이션 실패 시 인덱스를 건너뛰어 최대 50주 공백이 생깁니다.
- 세 하위 자료 모두 동역학 궤적(연속 시간 적분)이 아니라 정상상태 해의 나열입니다. 특히 sol-1의 행 순서에는 시간 의미가 없습니다.
- sol-1은 "행 = 독립 운전점"이므로 D:tabular 기준(Combined Cycle Power Plant의 "행=독립 운전 조건점")에 해당한다고 볼 수 있습니다.
- 모든 윈도우는 500행을 왼쪽 0으로 512행까지 채운 것입니다.

**Renewable power plants**
- 실제 기여 파일은 `renewable_capacity_timeseries.parquet` 하나입니다(file_filter). 발전소 목록 파일 8개는 읽지 않습니다.
- 1900-01-01–2020-12-02, 1일 간격 44,166행, 38개 국가×에너지원의 **누적 설비용량(MW)**입니다(DE_solar 단조 비감소).
- OPSD datapackage: "daily time series of cumulated installed capacity".
- 판정: 날짜별 누적 설비용량 시계열이 맞습니다. 다만 대부분 계단형이고, 1990년 이전에는 0 또는 상수입니다.

### B. 학습 비중이 큰 자료

**IMS**
- 3개 merged 파일은 각각 하나의 구간입니다.
- 행마다 타임스탬프가 스냅샷 시각이라 행 단위 간격은 파일로 잴 수 없습니다.
- 스냅샷 9,464개가 모두 20,480행이고 시작 위치가 512의 배수라, 윈도우가 스냅샷 경계를 넘지 않습니다.
- 문서: "1-second … snapshots … 20,480 points with the sampling rate set at 20 kHz". 20,480은 표본 수이고, 주기는 문서상 20 kHz입니다.
- 기록 간격: 600초가 97.9%이고, test 1은 300초가 145회입니다(readme는 처음 43개 파일이 5분 간격이라고 적음). 최대 6.2일 공백이 있습니다.
- test 3의 스냅샷 수는 6,324개로 readme의 4,448개와 다릅니다(미해결).

**NASA HIRF Battery**
- `t` 열은 0.005 간격으로 100%(2,650만 간격) 균일합니다.
- 단위 문서는 찾지 못했습니다(참조 문서 오프라인). "초라면 200 Hz"로만 기록했습니다.

**ODADS:** 합성 수열입니다(sequence_id, value). 물리 시간 단위가 없으며 Hz를 부여하지 않았습니다.

**PHM 2009 Gearbox**
- 시간 열이 없습니다.
- PHM Society apparatus 페이지: "66,666.67 Samples per Second (200 KHz/3)". 축 속도(Hz)는 주기로 쓰지 않았습니다.

**PHM 2018**
- `time` 열 간격: 4가 98.2%, 2가 0.9%, 6이 0.8%입니다.
- 구간(= Tool_Lot_runnum, 웨이퍼 1회 공정) 안 >40 공백은 1,968회이고, 그중 1,490회는 윈도우 범위 안에 있습니다.
- 주최측 문서는 단위를 익명화했습니다(fault 파일 설명에만 "e.g. seconds"). 따라서 "4 time-units"로 기록했습니다.
- `domain_config.yaml` 주석의 "run × recipe stage"와 실제 `segment_id`(Tool_Lot_runnum, 레시피 단계 여러 개 포함)가 다릅니다. 변환 코드는 서버에서 찾지 못했습니다.

**IndPenSim**
- `Time (h)` 간격은 100개 배치 모두 0.2시간(12분), 100%입니다.
- 공식 문서에는 간격 서술이 없습니다(공식 CSV 관찰과 일치).

**Panasonic 18650PF**
- 주행 사이클 파일은 0.1초입니다(파일 최빈값 0.095–0.102초). readme: "0.1 second time step".
- HPPC는 약 1초, C/20은 10–60초입니다. 긴 연속 파일은 0.1초와 느린 충전·휴지 로깅이 섞여 최대 49.8시간 공백이 있습니다.
- 프로토콜별로 행을 나눴습니다.

### C. KAMP(기여 14개)

- 워크북 = `evidence/reference_docs/ksic_domain_60datasets_261028.xlsx` KAMP 시트의 '수집 주기' 열(내부 정리본)입니다.
- KAMP 웹페이지에는 '수집 주기' 항목이 없습니다. 간격을 적은 것은 SEQ 27의 "15분 단위"뿐입니다(`notes/web_research.md` §24).

| KAMP | 워크북 | 실제 파일(구간 안) | 판정 |
|---|---|---|---|
| 1 사출성형 | 0.2초 | 한 행 = 사출 1회(shot) 요약값. 설비별 중앙값 34–66초(≈Cycle_Time), 중복 시각 161,375 | 사이클 단위, 불규칙 |
| 2 용해탱크 | 6초 | 분 단위 시각마다 정확히 10행(평균 6초, 개별 간격 미저장) | 문서와 일치하나 1분 미만 검증 불가 |
| 3 살균기 | 1분 | 60초 97.5%, 1,800초 2.0%, 중복 4,726 | 파일 검증 |
| 6 자원최적화 | 15분 | 한 행 = 1시간(3600초 99.5%). 15/30/45/60분 값이 열 4개로 저장됨 | 문서와 다름(형식) |
| 7 전해탈지 | 5초 | Lot 내부 5.0–5.1초(49,368), Lot 경계 중앙값 26.4초(25–28초, 693) | 기존 보고 재현 |
| 8 도금욕 | 5초 | Lot 내부 5.0–5.1초, 경계 중앙값 26.5초(25–28초) | 기존 보고 재현 |
| 9 배터리팩 QA | 1초 | 1초 92.0%, 5초 7.5%, 역전 59 | 파일 검증 |
| 10 열처리 | 1초 | 시간 열 없음('Unnamed: 0' + 센서 25개) | 문서상만 |
| 11 배터리팩 PdM | 약 3초(불규칙) | 중앙값 2.99초, 1.4초–28일 | 불규칙 |
| 12 화장품 | 30초 | 30.02–30.05초, 12.7시간 공백 1회(워크북에 기재된 공백) | 파일 검증 |
| 13 기계부품 | 1초 | 1초 99.1%(값 변화가 없으면 ffill) | 파일 검증 |
| 14 소성가공 QA | 5초 | 5초 100% | 파일 검증 |
| 15 소성가공 자원 | 불규칙 | 분 단위 시각, 120초 48%, 60초 23%, 180초 15% | 불규칙 |
| 16 표면처리 | 15초 | 900초(15분) 100% | 문서와 다름(워크북 오기 추정) |

KAMP 전체에 공통 주기는 없습니다.

### D. 기존 문서상 확인값 11개의 서버 대조

| ID | 데이터셋 | 문서 | 서버 파일 |
|---|---|---|---|
| 1 | N-CMAPSS | 1 Hz | 시간 열 없음. 1 Hz 문서는 DS02 한 판본만 다룸(우리 코퍼스는 9개 하위 자료) |
| 3 | GREEND | 1 Hz | 공칭 1초. [0.9,1.1)초 68.3%, [1.1,2)초 24.7%, 10배 초과 공백 716,959 → 불규칙(공칭 1 Hz) |
| 4 | XJTU-SY | 25.6 kHz | 시간 열 없음. 파일당 32,768행 = 1.28초. 기록 간격 1분(동봉 PDF) |
| 5 | Bosch CNC | 2 kHz | 시간 열 없음(h5도 배열만) |
| 7 | 3W | 1 Hz | 1초 100%. 실제 사례는 PI 시스템 선형 보간(문서). 2,228개 = 2.0.0판 |
| 10 | Gas dynamic | 100 Hz | 0.01초(시간 열 소수 2자리라 0 간격 2.7%) |
| 13 | Gas temp. | 3.5 Hz | 0.302–0.31초(중앙값 0.308초 ≈3.25 Hz). 문서 3.5 Hz(0.286초)보다 약간 느림 |
| 19 | Electricity | 15분 | 900초 100% |
| 24 | Household | 1분 | 60초 100% |
| 48 | Beijing | 1시간 | 3600초 100% |
| 54 | Air Quality | 1시간 | 3600초 100%(시각 결측 114행) |

N-CMAPSS 추가 정보:
- 공식 저장소에는 HDF5 10개(DS01–DS08d)가 있습니다(PHM21 challenge PDF). 서버에는 DS08d가 없습니다.
- 1 Hz를 가정하면 비행 길이 중앙값은 Fc=1 1.2시간, Fc=2 2.5시간, Fc=3 3.3–4.3시간이고, 비행 등급 순서와 단조롭게 일치합니다.
- 다만 DS02 외 하위 자료의 1 Hz를 명시한 문서는 찾지 못했습니다(Data 2021 논문 HTTP 403).

## 4. 그 밖의 데이터셋 요점

- **SACAC:** `Time`은 표본 번호(1,2,…)입니다. 루프별 동봉 txt의 주기는 1·2·5·10·12·20·30초 및 "non-constant (mean 12 s)"입니다. CSV의 timing_by_file에 파일별 문서 주기를 붙였습니다.
- **Control loop(GIMSCOP):** RAW와 SEL이 둘 다 기여합니다. SEL은 RAW에서 잘라 낸 구간이라 내용이 중복될 수 있습니다. 간격은 약 2.06초(75%)와 약 1.03초(21–25%)로, 제공처 표현대로 "non-constant sampling time"입니다.
- **Mining:** 시간당 180행(≈20초)이지만 타임스탬프는 시 단위만 저장되어 있습니다. 시간 단위 실험값은 180행 동안 반복됩니다.
- **Steel:** 15분 간격(98.9%)입니다. 자정 행 날짜가 다음 날로 넘어가지 않은 변환 오류로 역전 365회가 있으나, 행 순서는 정상입니다.
- **NASA Algae:** 수조 3개 × 변수 13개(long format) 블록 39개가 한 구간으로 이어집니다.
  - 온도·조도 블록은 5분 간격입니다. 나머지는 readme상 주 3회 또는 매일 측정입니다.
  - 윈도우가 변수 경계를 넘어 다른 물리량을 이어 붙입니다.
- **Genesis:** 50 ms 폴링(문서), 파일 중앙값 0.047초입니다. `Genesis_AnomalyLabels`와 `Genesis_StateMachineLabel`의 센서 값이 완전히 같아 중복으로 학습됩니다(각 150 윈도우).
- **ziya07 합성 데이터(Smart Manufacturing, Intelligent Manufacturing):** 전역 1분 격자에 설비가 무작위로 배정되어, 설비별 구간 안 간격은 1분–8.6시간으로 불규칙합니다(중앙값 35분).
- **Fatigue Crack:**
  - Lamb파 신호는 5×10⁻⁸ 간격입니다(초라면 20 MHz, 단위는 문서에 없음). 일부 파일은 시간 값이 반올림되어 0과 1×10⁻⁷이 번갈아 나옵니다.
  - T8의 하중 프로파일 파일(응력 시계열, 0.01 간격, 20,001행)이 함께 기여합니다.
- **C-MAPSS·Production Plant·ODADS:** 사이클 또는 표본 번호이며 Hz가 아닙니다.

## 5. 미확인 항목과 필요한 자료

| 항목 | 필요한 것 |
|---|---|
| HIRF `t` 단위 | NASA PCoE HIRF 참조 문서(현재 오프라인) 또는 원 `.mat` 메타데이터 |
| PHM 2018 `time` 단위 | 주최측 비공개 정보. 대회 Q&A나 수상팀 논문 확인 필요 |
| N-CMAPSS DS01, DS03–DS08c의 1 Hz | Arias Chao et al., *Data* 6(1):5 (2021) 전문(MDPI HTTP 403) 또는 공식 `data_set.zip` 안 문서 |
| IMS test 3 스냅샷 6,324 vs readme 4,448 | 원 다운로드의 폴더 구성(1st/2nd/3rd/4th_test) 대조 |
| KAMP 10 타임스탬프 | KAMP 원본 CSV 헤더(로그인 다운로드 필요) |
| IGBT 표본 주기 | 원 `.mat` 파일의 시간 벡터(서버 parquet에는 없음) |
| Fatigue Lamb파 시간 단위 | He et al. 2013 *Smart Mater. Struct.* 실험 장비 서술 |
| PHM 2009 원 채널과 보관 3열의 대응 | 원 데이터 헤더 또는 변환 기록 |
| One Year Degradation 파일 간 기록 간격 | 제공처 미기재(파일명의 시작 시각으로 추정만 가능) |
| ODADS 시간 단위 | Dambros et al. 2019 *IECR* 전문(유료) |
| Production Plant, Versatile, Pump, Extrusion, Solar, Intelligent Mfg. 주기 | 제공처 미기재. 파일 값만 있음 |
| Real-Time IoT-Driven Production System 출처 | Kaggle 페이지를 찾지 못함 |
| PHM 2018·NASA Battery parquet 변환 코드 | 서버에서 찾지 못함 |

## 6. 코퍼스 타당성 검토가 필요한 항목

자동으로 바꾸지 않았습니다. 근거와 영향만 적습니다.

| # | 항목 | 근거 | 영향(학습 / 검증 윈도우) |
|---|---|---|---|
| 1 | **NASA Battery B0025–B0028 열 밀림** | `2. BatteryAgingARC_25_26_27_28_P1`의 4개 파일은 충·방전 행에 임피던스 스키마 열 이름이 붙어 있음. `Sense_current_real` 열이 단조 증가하는 경과 시간 램프(충전 3.5초, 방전 11초 간격)이고, 상수 24(주변 온도)는 `Battery_impedance_real`에 들어 있음. 시간 램프가 신호 채널(구간의 0번 열)로 학습됨 | 시간 램프 612 / 120. 같은 파일의 나머지 채널 이름도 신뢰할 수 없음(합계 3,667 학습) |
| 2 | NASA Algae long-format 연결 | 변수·수조 블록 39개가 한 계열로 이어짐(경계 역전 38회) | 888 / 18 |
| 3 | ManyWells sol-1 | 행 = 독립 운전점, 순서에 시간 의미 없음 | 36,692 / 0 |
| 4 | SECOM | 개체별 특징 벡터. Wafer 데이터 제외 기준과 일관성 문제 | 872 / 436 |
| 5 | Genesis 중복 | 두 파일의 센서 값이 동일 | 150 / 일부 |
| 6 | Control loop SEL | RAW의 잘라 낸 구간과 중복 가능 | SEL 기여분(파일별 2–276) |
| 7 | KAMP 6 형식 | 15분 값 4개가 1시간 행의 열로 저장. 파일명이 'augumented' | 132 / 12 |
| 8 | Fatigue T8 하중 프로파일 | 센서 신호가 아닌 하중 이력 파일이 기여 | 1개 파일 |
| 9 | 큰 시간 공백을 가로지르는 윈도우 | 로더가 시간 공백에서 자르지 않음. 10배 최빈값 초과 공백이 윈도우 범위 안에 GREEND 714,985, Panasonic 10,186, Control loop 17,429, PHM 2018 1,490, Smart/Intelligent Mfg 각 42,312 등 | 데이터셋별 `n_gt10mode_in_windowed_rows` 열 |
| 10 | 문서 오기·형식 오류 | Steel 자정 날짜, `domain_config.yaml`의 PHM 2018 구간 주석, `final_retrain_v3/README.md`의 구 기준값 | 수치 영향 없음 |

## 7. 재실행

```bash
cd /mnt/workspace/jaechan_lee/project/corpus_audit_final_post/frequency_audit
PY="env PYTHONDONTWRITEBYTECODE=1 /mnt/workspace/jaechan_lee/project/nomax_env/bin/python -B"
$PY scripts/dump_schemas.py > notes/schemas.txt        # 스키마·앞부분(1분)
$PY scripts/timing_audit.py                             # 구간 재현 + 간격 집계(약 5분, RAM 수십 GB)
                                                        #   --only "<폴더명>" … : 일부만(_partial 출력)
$PY scripts/subgroup_checks.py                          # 하위 자료 검사(약 3분)
python3 scripts/build_summary.py                        # frequency_audit.csv 생성(pandas)
```

- 읽기 전용입니다. v3 로더 모듈은 바이트코드를 쓰지 않도록 import하고, 출력 경로가 `final_retrain_v3/`나 `/mnt/data/MFM_data/` 안이면 중단합니다.
- 경로는 환경변수 `AUDIT_CODE_DIR`, `AUDIT_REBUILD`, `AUDIT_OUT`로 바꿀 수 있습니다.
- 데이터셋별 시간 열 정의는 `scripts/timing_registry.py`, 판정 문구는 `scripts/build_summary.py`의 `CUR`/`SUB`에 있습니다(수작업 판단 위치).
- 검산 기준:
  - `outputs/problems.txt`가 비어 있어야 합니다.
  - `timing_by_file.csv`의 학습/검증 윈도우 합이 12,063,332 / 750,923이어야 합니다(`build_summary.py`가 학습 합계를 출력).
