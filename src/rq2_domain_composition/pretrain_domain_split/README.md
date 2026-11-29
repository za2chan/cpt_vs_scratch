# R/M/B 분야별 사전학습 train 1,000,000 / 그룹 단위 val 후보 분할 (2026-11-11)

원본 데이터, v3 코드·캐시, 기존 split은 수정하지 않았습니다. 모든 결과는 이 폴더 `outputs/` 아래에만 썼습니다. 모델 학습은 실행하지 않았습니다.

## 재현

```bash
cd /mnt/workspace/jaechan_lee/project/pretrain_domain_split
PY="env PYTHONDONTWRITEBYTECODE=1 /mnt/workspace/jaechan_lee/project/nomax_env/bin/python -B"
for k in IMS XJTU PHM09 BOSCH NASAMILL CNCMILL HIRF PAN18650 NASABATT KAMP9 KAMP11; do
  $PY scripts/01_index_windows.py $k > logs/01_$k.log 2>&1 &      # 윈도우별 출처+해시 (XJTU ~5분)
done; wait
$PY scripts/01c_phm09_tach.py          # PHM09 run별 회전수 단계(타코 채널)
$PY scripts/02_verify_against_v3.py    # v3 train+val 해시 다중집합과 대조
$PY scripts/03_downstream_overlap.py   # McMaster·Turning Chatter 원본과 내용 대조 (~15분)
$PY scripts/04_build_split.py          # 그룹표, val 그룹, train 정확히 1,000,000 선택
$PY scripts/05_verify_manifest.py      # manifest 재판독 검산
```

## 방법

- `01_index_windows.py`는 v3 로더(`final_retrain_v3/mfm/data/awesome_dataset.py`)를 수정 없이 import합니다. 설정은 v3 실행 설정과 같습니다(seq_len=stride=512, min_rows=512, max_missing_rate=0.3, min_series_std=1e-6). 단, val_split=0으로 두어 모든 유효 윈도우를 모읍니다.
  - 로더 함수 3개는 원본 소스에 기록용 줄만 추가해 다시 컴파일합니다. 기록하는 항목은 열 이름, group 키, 조각별로 남은 윈도우 인덱스입니다.
  - stride=seq_len이면 v3의 boundary skip이 0이므로, v3의 train+val이 곧 전체 유효 윈도우입니다.
- 윈도우 ID(`window_uid`)는 `dataset|file|seg_key|col|piece_start|w_idx` 형식입니다. 원본 행 위치는 `row_start = piece_start + 512·w_idx`입니다.
- 내용 해시는 `corpus_audit_final_post`의 64-bit 해시와 같습니다.
- 분할 단위는 `group_id`입니다(아래 표). 같은 그룹의 모든 채널·파일·세그먼트는 같은 쪽에 들어갑니다.
- train 후보에서 다음 윈도우를 제외했습니다.
  - val 윈도우와 내용이 같은 윈도우
  - train 내부에서 내용이 중복된 윈도우(첫 번째만 유지)
  - 다운스트림 원본과 일치한 윈도우(실제로는 0건)
- 위 후보에서 데이터셋별 후보 수에 비례해 할당하고(최대 나머지 방식), 데이터셋 안에서는 무작위 비복원 추출로 정확히 1,000,000개를 고릅니다. seed는 20261111+분야 순번입니다.

## 산출물

| 경로 | 내용 |
|---|---|
| `outputs/index/<DS>.parquet` | 전체 유효 윈도우 5,711,105개(KAMP-11 1,357개 포함)의 출처와 해시 |
| `outputs/check_v3_reproduction.csv` | v3 대조: 11개 데이터셋 모두 해시 다중집합 일치 |
| `outputs/downstream_overlap.csv` | McMaster·Turning Chatter 대조 결과(일치 0건) |
| `outputs/phm09_runs.csv` | PHM09 run별 타코 펄스 수와 회전수 단계 |
| `outputs/groups.csv` | 그룹별 윈도우·개체·run·파일·채널 수, val 여부와 사유 |
| `outputs/manifest/{R,M,B}_train.parquet` | **후보 manifest**: 분야별 train 1,000,000개 |
| `outputs/manifest/{R,M,B}_val.parquet` | 분야별 평가 윈도우(v1: 그룹 통째, v2: 일부 그룹은 등간격 부분집합; 내용 중복 제거 후) |
| `outputs/manifest/val_groups.csv` | val 그룹 ID 목록과 선정 사유 |
| `outputs/manifest/summary.json` | 분야별 집계, 중복 제거 수, 데이터셋 비중(전체 → 후보 → 선택 → val) |
| `outputs/manifest/verification.json` | 05 검산 결과(R/M/B 모두 pass) |

## v2 (2026-11-11, 리뷰 반영) — 현재 `outputs/manifest/`

v1은 `outputs/manifest_v1_20261111/`에 보존했습니다. v2의 변경 사항은 다음과 같습니다.

- **학습 제외 그룹과 평가 윈도우를 분리했습니다.**
  - `val_groups.csv`의 그룹은 전부 train에서 제외합니다(`windows_heldout`).
  - 그중 `{F}_val.parquet`에 있는 윈도우만 평가합니다(`windows_evaluated`). 나머지 윈도우는 쓰지 않습니다.
- **평가 윈도우를 고르는 방법(`EVAL_CAP`):** 그룹 안에서 (채널, 파일 번호, 행) 순으로 정렬한 뒤 등간격으로 추출합니다. 난수는 쓰지 않습니다.
- **R 추가 제외 그룹:**
  - `IMS:2nd`: 157,440개를 제외하고 6,000개를 평가합니다. 채널 4개 × 1,500개이며 시험 전체 기간에 걸쳐 있습니다.
  - `XJTU:Bearing3_5`: 40Hz10kN 조건입니다.
  - XJTU 베어링 3개는 각각 4,000개를 평가합니다.
- **B 추가 제외 그룹:** `HIRF:Set6:HIRF76`을 추가했습니다. HIRF5와 HIRF76은 각각 5,000개를 평가합니다.
- **v1과의 관계:**
  - v1의 val 그룹은 모두 유지됩니다(새 그룹은 난수를 쓰지 않고 마지막에 추가).
  - M은 v1과 완전히 같습니다(train 1,000,000개 동일).
- **평가 유형 열:** `val_kind` 열로 그룹 유형을 표시합니다(unseen_bearing / unseen_cell / new_flight 등). 학습 코드에서 데이터셋별 loss를 함께 기록할 때 쓸 수 있습니다.
- **수치 요약:**

| 분야 | train에서 제외한 그룹 | 제외 윈도우 | 평가 윈도우 | 고유 train 후보 | 여유 |
|---|---:|---:|---:|---:|---:|
| R | 14 | 191,864 | 25,800 | 3,283,658 | 2,283,658 |
| M | 33 | 19,966 | 19,966 | 1,044,538 | 44,538 |
| B | 13 | 36,293 | 20,885 | 1,029,124 | 29,124 |

- KAMP-11은 v3 재현 대조(11개)에만 포함됐고, B manifest에는 들어 있지 않습니다.
- Paderborn 원본은 서버에 없습니다. 현재 확인한 범위는 사전학습 train과 val의 분리까지입니다. Paderborn과의 내용 중복 검사는 원본을 확보한 뒤 별도로 기록해야 합니다.
