# MFM 연속 사전학습 코드 수정 내역 (As-is / To-be)

Oct 18, 2026 · @Jaechan

## 개요

원본 v3 no\_max 재현 번들(MFM 커밋 `b112432`)을 출발점으로, 최종 확정 데이터 문서(`awesome_domain_strategy.md`, 2026-09-22)에 맞춰 MOMENT small·base·large를 처음부터 다시 학습했다. 그 과정에서 바꾼 공통 항목 10개, post\_awesome 데이터 추가 학습, 도메인별 구간 분할 규칙을 정리한다.

- **As-is**: 원본 번들의 코드와 설정(`run_pretrain_v3_nomax.sh`).
- **To-be**: 현재 `/mnt/workspace/jaechan_lee/project/final_retrain`의 코드와 설정.
- **수정 이유**: 데이터를 직접 점검한 결과, MOMENT 논문과 리서치 코드(`moment-research`)의 처리 방식, 사용자 결정 중 근거가 된 것.

판단 기준은 두 가지였다. 서로 다른 엔티티나 끊긴 구간이 한 윈도우에 섞이지 않을 것, 그리고 가능한 한 MOMENT의 처리 방식과 맞출 것.

## 수정 항목 (최종 코퍼스 학습, `kamp_awesome_final_nomax_*`)

1번\~8번은 학습 데이터와 학습 방식을 바꾼 항목이고, 9번\~10번은 결과에 영향을 주지 않는 구조 항목이다. 도메인별 구간 분할 규칙은 이 표 바로 다음의 별도 표에 모았다.

| # 항목 | As-is | To-be | 수정 이유 |
| --- | --- | --- | --- |
| 1. 학습 제외(SKIP) 도메인 | 3월 기준 SKIP 21개. CMAPSS는 Turbofan의 중복본이라 제외 | 최종 확정 문서(9/22) 기준. 4/06 감사로 뺨 8개, hydraulic(평가용 held-out), Industrial IoT Synthetic을 더해 SKIP 29개. CMAPSS는 SKIP 해제 | 최종 확정 문서 반영. 평가 벤치마크(hydraulic)가 학습에 섞이지 않게 함. Industrial IoT Synthetic은 50만 행이 모두 다른 기계인 표 데이터로 확인됨 |
| 2. 시간·인덱스 커럼 | 숫자형 시간·인덱스 커럼이 채널로 들어감. 4/22 커럼 이름 변경으로 기존 제외 규칙이 무효가 된 곳도 있음(Production Plant `timestamp`, GREEND 887개 파일의 Unix 시간 등) | `exclude_cols`에 추가(GREEND·Production Plant timestamp, Beijing·CNC `No`, ManyWells lifetime, NASA\_1·NASA\_8 시간, year/month, machine\_id, Day\_Of\_Week, Renewable ID 등) | 계속 증가하는 값이나 인덱스는 신호로서 의미가 없음(사용자 결정). 이름 변경으로 깨진 규칙을 복구 |
| 3. 값이 너무 큰 윈도우 안전장치 | 없음 | float32로 계산한 표준편차가 inf/NaN인 윈도우는 버림(3W에서 113개) | 값이 float32 범위를 넘으면 정규화 단계에서 NaN loss가 생김. 원본 학습에서 NaN 때문에 약 200 step을 건너뛴 것과 관련 있을 수 있음 |
| 4. 결측 처리 | 결측 30% 미만 커럼은 공백 길이와 상관없이 선형 보간 후 ffill·bfill | 32행 미만 공백만 보간하고, 32행 이상 공백에서는 커럼을 끊어 앞뒤 구간을 따로 윈도우로 자름 | 긴 공백을 직선으로 채우면 가짜 신호를 학습함(GREEND 등 약 10만 윈도우). 경계를 넘지 않는다는 원칙과 일관. MOMENT는 cubic 보간을 쓰지만 긴 공백에서 값이 튀 위험이 있어 채택하지 않음 |
| 5. 최소 행 수 (min\_rows) | KAMP·Awesome 모두 1,000 | 둘 다 512 (`--min_rows 512`, `--awesome_min_rows 512`) | MOMENT는 길이가 seq\_len(512) 이상이면 사용. 512\~999행 구간이 윈도우를 만들 수 있는데도 버려지고 있었음(Awesome +3.8만, KAMP 파일 +1개) |
| 6. 짧은 시계열 패딩 (ManyWells) | 유정 하나가 500행이라 min\_rows에 걸려 0개 | 왼쪽을 0으로 채운 윈도우 1개로 만들고 패딩 위치는 input\_mask = 0(`pad_short`). 115,890개 | MOMENT 리서치 코드의 방식(`upsample_timeseries`, 왼쪽 0 패딩)과 같음. 전체의 1.6%라 ManyWells에만 적용(사용자 결정) |
| 7. 학습 루프의 마스킹·loss | input\_mask를 무시. 패딩된 패치도 가리고 loss에 포함 | 가릴 패치는 관측된 패치 중에서만 고르고, loss는 가려지고 관측된 위치에서만 계산 | MOMENT `pretrain.py`의 observed\_mask, `_mask_patch_view`와 같은 방식. mask가 전부 1이면 기존과 결과가 완전히 같음을 확인 |
| 8. 검증 셋 비율 | `--val_split 0.1` (검증 128만 개) | `--val_split 0.02` (검증 62만 개 = 전체 Awesome 윈도우의 5.5%, KAMP에도 적용) | 검증은 러닝커브 용도뿐(early stopping·체크포인트 선택 없음, MOMENT도 마찬가지). 약 66만 개를 학습으로 돌려받음. 비율을 1/5로 줄였는데 검증 수가 절반(49%)만 줄어든 이유: 구간(커럼 조각)마다 `max(1, int(윈도우 수 × 비율))`개를 떼므로, 윈도우가 10개 미만인 구간은 두 설정 모두 1개, 10\~49개인 구간은 0.02에서도 1개를 뗌. 짧은 구간이 많아 이 최소 1개가 누적됨(예: XJTU-SY 파일 1개의 채널 = 64 윈도우 → 0.1에서 6개, 0.02에서 1개) |
| 9. 도메인 규칙 위치 | SKIP·전치·분할 규칙은 `.py` 표, 커럼 규칙은 YAML, 문서에는 또 다른 사본이 있어 세 곳이 서로 어긋남 | 도메인별 규칙 전부를 `domain_config.yaml`에 모음(skip / transpose / segment / pad\_short). 분할을 먼저 하고 커럼 제외를 나중에 적용 | 이름 변경으로 규칙이 조용히 무효가 되는 문제가 실제로 발생함. 관리할 곳을 한 곳으로 줄임 |
| 10. 캐시 해시 | YAML 내용만 반영. `.py`의 SKIP·분할 규칙은 해시에 없음 | 전략 표, 로더 버전, 결측 공백 기준, 추가 데이터 폴더까지 포함 | 도메인 구성을 바꿔도 예전 캐시가 그대로 재사용될 위험이 있었음 |

## 도메인별 구간 분할 규칙

서로 다른 엔티티(엔진·기계·센서·국가 등)나 끊긴 구간이 한 윈도우에 섞이지 않도록, 도메인별로 구간을 먼저 나눈 뒤 그 안에서만 윈도우를 잘랐다. 각 도메인의 규칙은 `final_retrain/mfm/data/domain_config.yaml`의 해당 도메인 항목(`segment`, `exclude_cols`, `file_filter`)에 담겨 있다.

| 도메인 | As-is | To-be (YAML 규칙) | 수정 이유 |
| --- | --- | --- | --- |
| NASA\_21 (N-CMAPSS) | 설정이 옛 폴더 이름에 묶여 dev 필터가 무효. 파일 113개(test, RUL 정답 Y, 메타 A, 열화량 T 포함)가 각각 독립 시계열 | `segment: aligned_group`. X\_s·X\_v·W의 dev 파일만, 행이 정렬된 A 파일의 (unit, cycle) = 비행 1회 단위로 분할 | 정답·메타·test 분할 누출 차단, 엔진·비행 경계를 넘는 윈도우 제거 |
| CMAPSS | Turbofan 중복본이라 SKIP. 대표본 폴더는 디스크에 없어 C-MAPSS가 빠짐 | SKIP 해제. `group_col: 0`(unit), 0·1번 커럼(unit, cycle) 제외 | 대표본 대체. 엔진 대부분이 512행 미만이라 엔진 2대만 남음 |
| NASA\_3 Milling | 센서 6종·run이 이어 붙은 롱 포맷, 손상 run 포함 | `group_col: [case, run, sensor]`, `drop_keys: [[2, 1]]` | 센서·run 경계 분리(1,002개 구간). case 2 / run 1은 값이 최대 ±1e34 |
| Solar Power Generation | 인버터 22대의 기록이 행마다 섞임 | `group_col: [SOURCE_KEY]` | 윈도우의 97%가 여러 인버터를 섞고 있었음 |
| Intelligent / Smart Manufacturing | 기계 50대의 기록이 행마다 섞임 | `group_col: [Machine_ID]` / `[machine_id]` | 윈도우의 100%가 여러 기계를 섞고 있었음 |
| NASA\_5 Batteries | 충전·방전·임피던스 cycle이 이어 붙음. `t_sec`가 cycle마다 0으로 돌아감 | `group_col: [cycle_index, cycle_type]` | 윈도우의 약 31%가 cycle 경계를 넘었음. 남는 것은 주로 charge cycle |
| Renewable power plants | 설비 등록부(행 = 발전소) 파일도 시계열로 취급 | `file_filter: renewable_capacity_timeseries.parquet` | 등록부는 표 데이터. 윈도우의 89%가 서로 다른 발전소를 섞었음 |
| U.S. Crude Oil Imports | 출발지×도착지×유종 거래 기록을 하나의 시계열로 처리 | `group_col: [originName, destinationName, gradeName]` | 실제 시계열은 최대 181개월라 경계를 지키면 0개 |
| 짧은 엔티티를 이어 붙인 도메인 8개 | 국가·시계열 코드·시행·기계·팀·실험이 하나의 시계열로 이어짐 | Oil & Gas `[cty_name]`, OECD `[LOCATION]`, Business & Industry `[time_series_code]`, Robot `[trial_id]`, Real-Time IoT·IoT-Integrated `[machine_id]`, Garment `[department, team]`, NASA\_9 `[test_name]` | 서로 다른 엔티티가 섞이는 것을 막음. 대부분 512행 미만이라 0개(Real-Time IoT, IoT-Integrated, Business 일부만 남음) |
| Bosch CNC Machining (final\_post) | 학습에 없던 데이터 | `group_col: [segment_id]`, `exclude_cols`: machine·process·label·timeframe | 가공 run 1,702개가 파일에 이어 붙어 있음. good/bad 라벨 누출 차단 |
| PHM2018 Ion Mill Etching (final\_post) | 학습에 없던 데이터 | `group_col: [segment_id]`, `exclude_cols`: 시간·ID·recipe와 누적 사용량·타이머 카운터 | run이 recipe 단계별 구간으로 나뉘어 있음. 누적 카운터는 시간·인덱스 커럼 정책에 따라 제외 |

IndPenSim(배치), Oscillation(파형), PHM 2008·ManyWells(엔진·유정)는 원본에도 있던 분할 규칙을 YAML로 옮겨 그대로 쓴다.

## 추가 학습 (`kamp_awesome_final_post_nomax_*`)

위 항목과 도메인별 규칙을 모두 유지한 채 데이터 도메인 2개를 더해 MOMENT 가중치부터 처음부터 다시 학습했다(2026-10-18 완료, 세 모델 모두 NaN step 없음). 기존 51개 도메인의 윈도우 수는 그대로인 것을 확인했다.

| # 항목 | As-is | To-be | 수정 이유 |
| --- | --- | --- | --- |
| 22. post\_awesome\_dataset 추가 | 로더는 Awesome 폴더만 읽음. `post_awesome_dataset`의 데이터 5종은 최종 확정 문서에 없음(10/4 추가) | `--extra_awesome_dirs`로 추가 폴더도 읽음. **Bosch CNC**(segment\_id 단위 분할, good/bad 라벨·메타데이터 제외, 학습 102.8만)와 **PHM2018**(segment\_id 단위 분할, 메타데이터·누적 카운터 제외, 학습 24.8만) 추가. Siemens·CFRP는 경계 미확인, Superconductivity는 표 데이터라 skip. 캐시 `12209aba6fbe`, 에폭당 6,041 step | 제조 도메인 데이터를 보강. 12개 다운스트림 과제에 쓰이지 않아 평가 데이터 누출이 없음. 두 데이터의 효과를 따로 비교할 수 있도록 이어서 학습하지 않고 처음부터 재학습 |

## 검토했지만 바꾸지 않은 항목

| 항목 | 유지한 설정 | 유지한 이유 |
| --- | --- | --- |
| stride | 512 (윈도우끼리 겹치지 않음) | 우리 코퍼스는 MOMENT 학습 데이터(약 7,800만 스텝, stride 1)보다 실제 데이터가 약 68배 많음. 짧은 구간에만 stride를 줄이면 짧은 데이터가 과대표집됨 |
| 512행 초과 시계열의 보간 축소 | 적용하지 않고 512 단위로 자름 | MOMENT는 "시계열 하나 = 샘플 하나"인 분류·단기예측 데이터에만 쓰고, 긴 연속 기록은 잘라서 씀. 우리 데이터는 용도가 확인되지 않아, 원래 샘플링 주기를 유지하는 쪽을 택함 |
| 평소 간격의 100배 넘는 시간 공백 | 자르지 않음 (약 1만 윈도우 해당) | NaN이 없는 타임스탬프 공백이라 결측 처리와 성격이 다름. MOMENT도 처리하지 않음. 따로 결정하지 않음 |
| 도메인별 샘플링 가중치 | 없음 (전체 균일 셔플) | 원본 MFM과 MOMENT 모두 균일 셔플. 문서의 XJTU-SY 가중치 권고는 추후 검토 대상 |
| 나머지 하이퍼파라미터 | epochs 2, early stopping 없음, lr 1e-5, cosine(warmup 2%, 최저 30%), batch 2048, mask ratio 0.3, bf16, seed 42 | 원본 v3와 동일하게 두어 데이터 변경 효과만 남김 |

## 결과와 산출물

최종 코퍼스 학습은 세 모델 모두 NaN으로 건너뛴 step 없이 끝났다. 검증 셋 구성이 원본과 달라, 검증 loss는 원본(0.40 / 0.39 / 0.37)과 직접 비교할 수 없다.

| 실행 | Awesome 학습 / 검증 윈도우 | 에폭당 step | 검증 loss 에폭 2 (small / base / large) | 학습 시간 (small / base / large) |
| --- | --- | --- | --- | --- |
| 원본 v3 (3월 데이터) | 11,537,586 / 1,487,775 | 5,790 | 0.3945 / 0.3836 / 0.3673 | 148 / 386 / 1,155분 |
| 최종 코퍼스 (`final`) | 10,757,962 / 622,802 | 5,418 | 0.2310 / 0.2247 / 0.2153 | 77 / 172 / 442분 |
| 최종 + post\_awesome (`final_post`) | 12,033,925 / 733,297 | 6,041 | 0.2567 / 0.2500 / 0.2408 | 90 / 188 / 489분 |

- 코드: `/mnt/workspace/jaechan_lee/project/final_retrain` (도메인 규칙은 `mfm/data/domain_config.yaml`, 실행은 `run_pretrain_final.sh`)
- 체크포인트: `final_retrain/checkpoints/kamp_awesome_final_nomax_{small,base,large}`, `kamp_awesome_final_post_nomax_{small,base,large}`
- 공용 캐시: `/mnt/data/MFM_data/_cache/awesome_windows/` (`a60049873b1a` = final, `12209aba6fbe` = final\_post), 설명은 `_cache/README.md`
- 참고한 자료: [MOMENT 논문 (arXiv 2402.03885)](https://arxiv.org/html/2402.03885v3), [moment-research 코드](https://github.com/moment-timeseries-foundation-model/moment-research) (커밋 3ab637e)
