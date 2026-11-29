# Full update vs LoRA CPT (M20 코퍼스) — 실험 안내

연구 질문: 고정된 제조 시계열 코퍼스(M20)에서 추가 사전학습(CPT)의 업데이트 방식(Full / LoRA)과 rank(8 / 64)가 다운스트림 전이 성능(frozen encoder + linear probe)과 학습 비용에 어떤 영향을 주는가.
참고: Biderman et al., *LoRA Learns Less and Forgets Less* (arXiv:2405.09673). alpha=2r, dropout 0.05는 이 논문을 따른 시작값이며 MOMENT에서 조정한 값이 아니다.

**첫 실험 범위 (2026-10-22 결정): MOMENT-large × {Original, Full, LoRA r=8, LoRA r=64}, seed 42/43/44, 서버 3대.**
rank는 논문(Llama-2-7B)의 16·256을 그대로 쓰지 않고, LoRA를 붙이는 행렬의 크기 기준으로 정했다. large의 대상 행렬(1024×1024, 1024×2816)은 작은 쪽 차원이 모두 1024라서 r=8은 0.78%, r=64는 6.25%의 상대 rank(r/min(m,n))다. 6.25%는 Llama-2-7B attention의 r=256과 같다. 최적값이라는 뜻은 아니다. r=256(상대 25%)은 "r=64가 Full보다 부족하고 LR·수렴으로 설명되지 않을 때"의 후속 조건으로만 남긴다. 다른 크기로 넓힐 때는 같은 절대 rank라도 상대 rank가 다르다는 점을 함께 보고한다.

## 1. 기존 실험 점검 (파일·로그에서 확인한 값)

| 항목 | 값 | 근거 |
|---|---|---|
| CPT 진입점 | `pilot.runner` → `pilot/ssl.py:run_ssl_job` → `MOMENTBackend.joint_pretrain` | 코드 |
| 설정 | `configs/pilot_v3_corpus.yaml` (`manufacturing.*`). 기존 B는 v1(`pilot_v1_last.yaml`)에서 학습되었고, CPT 관련 값은 같음 | `runs/m20_tapt_two_targets_*/effective_config.yaml` |
| 원본 체크포인트 | HF `AutonLab/MOMENT-1-{small,base,large}` (로컬 HF cache) | `ssl_metrics.json: public_backbone_hash` |
| 모델 구조 | T5 v1.1 encoder, 블록당 `SelfAttention.{q,k,v,o}` + gated-GELU FFN `DenseReluDense.{wi_0,wi_1,wo}`, 모두 bias 없음. small 8블록 d=512 (q/k/v 384×512, FFN 1024), base 12블록 d=768 (FFN 2048), large 24블록 d=1024 (FFN 2816) | `named_modules()` |
| 코퍼스 | M20 (M01–M20). unique train windows 1,566,188, val 131,816. seq 512, stride 512, min_rows 512, max_missing 0.3, val_split 0.02. 패딩 window 0개 | `cache/m_corpus/m20_seq512_5e770832…/corpus.json` |
| domain_config | `final_retrain/mfm/data/domain_config.yaml` (sha256 91e709ac…, 백업과 해시 비교) | `ssl_metrics.json` |
| 샘플링 | `size_proportional` (epoch마다 전체 윈도 순열, seed = run seed) | config / `exposures_per_dataset` |
| 목표 | masked patch reconstruction, mask 0.3, patch 8, `pre_normalize` (series별 정규화 후 masked & observed 위치 MSE) | config / 코드 |
| Optimizer | AdamW lr 1e-5, wd 0.01 (bias·norm 제외), clip 1.0 | config |
| Scheduler | `cosine` = CosineAnnealingLR(T_max=T, eta_min=0.3·lr), **warmup 없음** (`warmup_ratio`는 사용되지 않음) | `ssl_metrics.json: warmup_note` |
| GPU / batch | 1× H200 NVL, micro = global = 2048, accumulation 1, world size 1 | `ssl_metrics.json`, `environment.json` |
| 예산 T | 2 epoch × floor(1,566,188/2048) = **1,528 updates**, sample exposures 3,129,344, skip 0 | `ssl_metrics.json` |
| Precision | bf16 autocast, GradScaler 없음 | 코드 |
| Gradient checkpointing | momentfm이 블록 단위로 켬(use_reentrant=True). `joint_pretrain`의 `gradient_checkpointing=False`는 transformers 4.57에서 T5Stack 속성만 바꾸므로 **기존 B는 checkpointing이 켜진 상태로 학습됨** | 실제 모델 속성 확인 |
| 체크포인트 | 기존 B: last model 1개 (`ssl/B/checkpoint.pth`), 중간 체크포인트 없음, resume 기능 없음 | 파일 목록 |
| 기존 B 비용 (seed 42–44) | small 10.0 min / 10.8 GiB, base 23.0 min / 20.9 GiB, large 60.1 min / 36.5 GiB (train time / peak **allocated**). reserved memory는 기록되지 않음 | `ssl_metrics.json` |
| 기존 B val loss | random mask 평균(legacy 정의)으로 끝에서 한 번만 측정됨. v2(small seed42)에서만 fixed-mask 곡선 있음 | `ssl_metrics.json`, `m20_tapt_v2_small_seed42` |
| LR 탐색 | Full lr 1e-5는 nomax 설정을 그대로 가져온 값. **탐색 기록 없음** | README·TODO·config |
| 다운스트림 진입점 | `pilot/downstream.py:run_downstream_job` (LP = `_fine_tune_cached`, encoder·embedder freeze, linear head) | 코드 |
| Samyang | 시간순 80/10/10, train 2,205 / val 277 / test 275 windows, context 512 / horizon 6, scaler는 train 구간에 fit. 지표 MAE·RMSE(원 단위) | `splits/samyang.json` |
| Turning | u run 제외 81 run → test 17 run, 나머지를 70/30으로 train 44 / val 20 run. windows 82,981 / 27,780 / 26,923, 3클래스. 지표 window macro-F1 | `splits/turning_chatter.json` |
| LP 예산 | lr 1e-3, 최대 30 epoch (Samyang 240, Turning 19,440 updates), 조기 종료 없음, batch 256 / 128 | `resolved_budget.json` |
| LP 평가 주기·선택 | Samyang: 처음 2 epoch 매 update, 이후 4 update마다. Turning: 처음 2 epoch 80 update마다, 이후 400마다. 선택 = val 최고(Samyang val MAE normalized, Turning val macro-F1). test는 선택 head와 last head 모두 기록 | config / `metrics.json` |
| Head 초기화 | target별 `head_init/<t>.pt` (run seed로 1회 생성, 모든 조건 공유) | v3 run dir |
| Seed | 42, 43, 44. run seed = CPT seed = probe seed (짝지어진 설계) | run dir 이름 |
| 코퍼스–평가 중복 방지 | manifest의 `forbidden_path_substrings`(Turning, SAMYANG 등)로 preflight에서 경로 검사. Turning은 domain_config에서 held-out. **경로 기반이며 내용 기반 중복 검사는 아님** | `configs/m_only_20.yaml` |

### 재사용 판단

| 결과 | 재사용 | 이유 |
|---|---|---|
| Original LP (`m20_vs_full_v3_*/downstream/*/A_linear_probe`) | 예 (0% 지점) | 같은 split hash·head init·LP 설정. 새 probe는 v3와 split hash 및 budget이 같은지 확인한 뒤 실행 |
| 기존 Full CPT LP (`B_m20_linear_probe`) | 예 (Full 100%) | 체크포인트 = v1 B (같은 코퍼스 key·T·batch·lr·schedule·mask·seed를 `check_against_existing_full`에서 확인) |
| 기존 Full의 25/50% 지점 | 없음 | 중간 체크포인트를 저장하지 않음 → `full_rerun` 필요 |
| 기존 Full의 시간·reserved memory·fixed-mask val | 부분 | allocated peak와 train time만 있음. reserved와 fixed-mask val은 `full_rerun`에서 측정 |
| v3 Full-FT 결과 | 보조로만 | 주 분석(LP)에 섞지 않음 |
| 코드 동일성 | 간접 확인 | v3 이후 `mfm/`, `pilot/downstream.py`는 바뀌지 않음(mtime). `pilot/targets.py`는 10-21에 수정됨(label_eff) → split hash 일치를 실행할 때마다 검사. 선택적으로 `--conds original,full_v1` 재현 실행 가능 |

## 2. 조건과 공정성

| 조건 | 업데이트 대상 | lr | 비고 |
|---|---|---|---|
| original | – | – | v3 A 재사용 (0%) |
| full_v1 | 전체 파라미터 | 1e-5 | 기존 B 재사용 (100%) |
| full_rerun | 전체 파라미터 | 1e-5 | T=1,528 기준 cosine으로 학습하고 **50%(step 764)에서 정지** → 25/50% 체크포인트. 100%는 full_v1 |
| lora8 | 블록당 7개 Linear의 LoRA (r=8, alpha=16, dropout 0.05) | large에서 탐색 (임시값 2e-4) | 순수 LoRA |
| lora64 | 같은 대상 모듈 (r=64, alpha=128, dropout 0.05) | large에서 탐색 (임시값 2e-4) | 순수 LoRA |

**Full을 50%에서 멈춰도 되는 이유.** 학습률은 T 기준 스케줄로 정해지고 어디서 멈추는지와 무관하다. 그래서 step 764까지의 가중치는 끝까지 돌린 실행과 같다(GPU 비결정성 제외). small seed 42에서 batch 2048로 50 step을 재실행하자 기존 B의 step별 loss와 **비트 단위로 같았다**(최대 차이 0.0). 실제 실행에서는 `trajectory_check_vs_existing_full`이 처음 764 step의 loss를 기존 B와 비교해 기록한다(마지막 100 step 평균의 상대 차이 < 1%면 `same_trajectory`). 따라서 Full의 25/50/100% 중 25/50%는 재실행, 100%는 기존 체크포인트에서 나온다.

모든 CPT 조건에서 같게 둔 것: 원본 체크포인트, M20 코퍼스·전처리·sampler (seed가 같으면 데이터 순서도 같음), T = 1,528 updates, global batch 2048, mask·loss·유효값 마스킹, cosine (warmup 없음, eta_min 0.3), AdamW wd 0.01, clip 1.0, bf16, 블록 checkpointing, 체크포인트 위치(25/50/100% = step 382/764/1528), 선택 규칙(last).
- 패치 마스크는 global CUDA RNG에서 뽑는다(기존 B와 같음). LoRA 초기화는 별도 CPU generator를 써서 RNG를 소비하지 않으므로 첫 step의 마스크는 Full과 같다. 이후에는 LoRA dropout이 CUDA RNG를 추가로 소비하므로 마스크 순서가 Full과 달라진다(분포는 같음).
- 노출량은 sample 수와 함께 관측 시점 수, loss 위치 수, 패치 수(`counters`)로 기록한다. M20에는 패딩 window가 없어 sample당 512 시점·64 패치다.

**해석 범위.** Full은 패치 임베딩·LayerNorm·relative bias·복원 head까지 갱신하고, LoRA는 attention/FFN Linear의 저랭크 갱신만 한다. 따라서 Full 대 LoRA의 차이는 업데이트 방식 전체의 차이다. 순수한 rank 효과로 해석할 수 있는 비교는 **lora8 대 lora64**(같은 대상, 같은 고정 집합)뿐이다.

**학습률과 탐색 예산.** Full의 1e-5는 탐색하지 않은 값이다. 두 가지 안이 있다.
- main: LoRA만 {1e-4, 2e-4, 5e-4}로 탐색한다(rank별 3회, large, seed 42, 전체 T). 보고할 때 "LoRA는 3개 LR로 탐색, Full은 탐색하지 않음"으로 적고 동일 탐색 예산이라고 쓰지 않는다.
- equal: `FULL=1`로 Full도 {5e-6, 1e-5, 2e-5}로 탐색한다.
- 선택은 `python -m pilot.lora_cpt lr-pick`으로 한다. 기준은 T 시점의 fixed-mask M val 복원 손실뿐이고 다운스트림 test는 쓰지 않는다. 최적값이 grid 끝에 걸리면 경고를 출력한다.

## 3. LoRA 구현 (`pilot/lora.py`)

- `peft`가 설치돼 있지 않아 직접 구현했다(공유 환경은 바꾸지 않음): `y = Wx + (alpha/r)·B·A·dropout(x)`, A ~ kaiming_uniform(a=√5), B = 0 (PEFT 기본 초기화와 같음). rsLoRA, DoRA, quantization은 넣지 않았다.
- 대상: `^encoder\.block\.\d+\.layer\.0\.SelfAttention\.(q|k|v|o)$`, `^encoder\.block\.\d+\.layer\.1\.DenseReluDense\.(wi_0|wi_1|wo)$`. 매칭 개수(7 × 블록 수)와 nn.Linear 여부를 검사한다.
- 고정(순수 LoRA): `patch_embedding.value_embedding`, `patch_embedding.mask_embedding`, `relative_attention_bias`, 모든 T5LayerNorm과 `final_layer_norm`, `embed_tokens`(MOMENT forward에서 쓰이지 않음; Full에서도 gradient 0으로 변하지 않음을 확인), 복원 head. hybrid 설정은 필요한 구현상 이유가 없어 만들지 않았다(`lora.extra_trainable: []`).
- 다운스트림에는 `W + (alpha/r)BA`를 병합한 체크포인트(원래 key 구성)를 넘긴다. 고정된 원본 + 고정된 LoRA와 수학적으로 같다. adapter 파일도 따로 저장한다.

파라미터 (`python -m pilot.lora_cpt report --sizes large` → `analysis/lora_cpt/param_report_large_*.json`). large 원본 341,248,520개(쓰이지 않는 `embed_tokens` 32.9M 포함), 대상 행렬 168개의 dense 합 308,281,344개:

| 조건 | 학습 파라미터 | 대상 행렬 대비 | r / min(m,n) |
|---|---:|---:|---:|
| LoRA r=8 | 3,784,704 | 1.2% | 0.78% |
| LoRA r=64 | 30,277,632 | 9.8% | 6.25% |
| (참고) r=256 | 121,110,528 | 39.3% | 25% |
| (참고, small) r=256 | 16,777,216 | 88.9% | 67% (q/k/v/o는 LoRA 쪽이 dense보다 1.17배 많음) |

## 4. 실행 명령 (서버 3대, 공유 `/mnt/workspace`)

```bash
cd /mnt/workspace/jaechan_lee/project/dapt_mfm
export PYTHONPATH=$PWD
PY=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python

# 검증 (아무 서버에서 한 번)
$PY tests/lora_checks.py --gpu 0
$PY -m pilot.lora_cpt smoke --model_size small --seed 42 --gpu 0
$PY tests/lora_checks.py --gpu 0 --smoke_dir runs/_smoke/lora_cpt_m20_v1_small_seed42

# Phase A — 세 서버에서 동시에 (서로 의존 없음). server i → seed 42+i, LR 탐색 6회 중 2회
nohup bash scripts/lora_large_phase.sh A 0 <gpu> &      # server 1
nohup bash scripts/lora_large_phase.sh A 1 <gpu> &      # server 2
nohup bash scripts/lora_large_phase.sh A 2 <gpu> &      # server 3
#   (equal 탐색 예산: FULL=1 bash scripts/lora_large_phase.sh A ...  → Full LR 3회가 더해짐)

# A가 세 서버 모두 끝난 뒤
$PY -m pilot.lora_cpt lr-pick          # rank별 최적 LR → configs/lora_cpt_m20.yaml의 lora8/lora64 lr 수정, 'PROVISIONAL' 삭제

# Phase B — 세 서버에서 동시에. server i: seed 42+i의 LoRA-8, LoRA-64 CPT → LP (25/50/100%)
nohup bash scripts/lora_large_phase.sh B 0 <gpu> &
nohup bash scripts/lora_large_phase.sh B 1 <gpu> &
nohup bash scripts/lora_large_phase.sh B 2 <gpu> &

# 집계 / 가중치 분석
$PY -m pilot.lora_cpt collect --sizes large       # analysis/lora_cpt/{results_long.csv,results.json,summary.csv,summary.md,lr_search.csv}
$PY scripts/weight_delta_svd.py --model_size large  # 기존 Full CPT seed 42–44 (이미 실행됨)
$PY scripts/weight_delta_svd.py --model_size large --ckpt runs/lora_cpt_m20_v1_large_seed42/cpt/lora64/checkpoint_step1528.pth --tag lora64_s42
```

- 작업마다 출력 폴더가 다르다. CPT 작업은 작업 폴더 lock을, probe는 seed 폴더 lock을 잡는다. 같은 작업을 두 서버에서 동시에 돌리면 실행을 거부한다.
- LR을 정하기 전에는 Phase B가 실행되지 않는다(`PROVISIONAL` 검사). 일부러 우회하려면 `ALLOW_PROVISIONAL_LR=1`을 준다.
- 중단된 CPT는 같은 명령으로 다시 실행하면 `resume.pt`에서 이어서 학습한다. 설정이 바뀌면(fingerprint 불일치) 실행하지 않는다. LR을 바꾼 뒤 이미 끝난 LoRA 결과가 있다면 `experiment_name`을 바꾼다.
- 진행 상황은 `logs/lora_cpt_queue.txt`와 `logs/lora_*.log`에서 확인한다.

## 5. 예상 실행량 (large, H200 1장씩 × 3서버; 기존 로그 기반 추정)

| 단계 | 서버마다 하는 일 | 서버당 시간 |
|---|---|---:|
| A | LR 탐색 2회(약 65분씩) + Full 50%(약 35분) + 그 LP 2개(Turning 약 16분씩, Samyang 1분 미만) | 약 3.3시간 |
| (LR 선택) | `lr-pick` | 수 분 |
| B | LoRA-8, LoRA-64 CPT(약 130분) + LP 6개 × 2타깃(약 100분) | 약 3.9시간 |
| **합계 (벽시계)** | | **약 7–7.5시간 (약 22 GPU-시간)** |

- LoRA CPT 시간은 아직 실측하지 않았고, Full 실측(60.1분 + 평가)과 같다고 가정했다. A 단계 첫 LR 탐색 실행이 끝나면 실측값이 `cpt_metrics.json`에 남는다.
- equal 탐색 예산(`FULL=1`)이면 Full LR 탐색 3회가 더해져 A가 약 1시간 늘어난다.
- 디스크: large 병합 체크포인트 약 1.3 GiB × (LoRA 6개 + Full 2개) × 3 seed = 약 31 GiB, LR 탐색 최종 체크포인트 6개 = 약 8 GiB, adapter는 r=64에서 개당 약 116 MiB.

## 6. 해석상의 한계

- 25/50% 지점은 T에 맞춘 한 번의 cosine schedule 위의 체크포인트다. 그 예산에서 학습률 감쇠를 마친 독립 실험과 같지 않다.
- Full의 25/50%는 재실행에서, 100%는 기존 체크포인트에서 나온다. 같은 궤적임은 step별 loss 비교(`trajectory_check_vs_existing_full`)로 확인하며, 서버가 다르면 GPU 비결정성 수준의 차이가 생길 수 있다.
- Samyang은 test window가 275개뿐이라 val로 고른 헤드의 위치에 따라 seed 간 변동이 크다(large Original MAE: 선택 헤드 6.83, 마지막 헤드 7.22). 두 값을 함께 본다.
- Samyang 아웃라이어 규칙(윈도우에 outlier가 1행이라도 있으면 제외)은 이번 실험에서 바꾸지 않는다. ≤20% 허용이면 윈도우가 2,757개에서 61,742개로 늘지만, 분할 경계와 val·test가 바뀌어 기존 Samyang 결과를 모두 다시 돌려야 한다. 늘어나는 윈도우도 현재 경계 기준 train 57,709 / val 0 / test 1,276으로 치우쳐 있다. 예측 구간에 outlier가 든 윈도우(9,465개)의 처리 방침도 정해야 한다. 별도 후속 작업으로 둔다.
- seed마다 CPT seed와 probe seed가 같아서(v3 설계) seed 분산에는 두 무작위성이 섞여 있다. CPT seed만 따로 반복하는 설계는 하지 않았다.
- full_v1과 full_rerun은 같은 설정의 두 실행이다(GPU 비결정성). 100%에서 두 값의 차이는 CPT 재실행에 따른 변동의 참고치다.
- full_v1의 비용 값은 v1 기록이다. reserved memory가 없고, val loss의 정의(random mask)가 fixed-mask와 다르다.
- LoRA LR을 small에서 고른 뒤 base/large에 그대로 쓰는 것은 가정이다. LoRA만 탐색했다면 탐색 예산이 같은 비교가 아니다.
- SVD 분석(`scripts/weight_delta_svd.py`)은 가중치 업데이트 ΔW에 대한 분석이다(임베딩 공분산 분석이 아님). 높은 rank가 관찰돼도 LoRA 성능 저하의 인과적 증거가 아니다.
- 병합 체크포인트와 비병합 LoRA의 출력 차이: fp64에서 4e-14, fp32에서 상대 1.2e-4다. 다운스트림 인코더는 bf16 autocast로 돌기 때문에 그 반올림이 더 크다.
- LoRA A/B에도 AdamW weight decay 0.01이 적용된다(Full과 같은 optimizer 규칙).
