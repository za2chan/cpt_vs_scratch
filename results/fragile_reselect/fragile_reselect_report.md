# Fragile head-selection re-selection (Table-7) — 2026-12-09

## 1. 보정 규칙 (사전 정의, 모든 인코더 공통)
- 기존 Table-7 튜닝(`cpt-vs-scratch-eval-tuned-v3-table7`, lr 9 × bs 2, tune seed 42 1회)에서 선택된 (lr, bs) trial의 `best_epoch ≤ 1`이면 **불안정 선택(fragile)**.
- fragile이면 같은 18개 그리드를 tune seed 42/43/44로 학습하고 **평균 val 최고** 설정을 다시 골라 head seed 42–46(5개)으로 test를 다시 낸다. 안정 선택은 기존 값을 그대로 쓴다.
- 구현: `src/rq1_large/early_0_2k/coal_multiseed_tune.py`를 그대로 사용. 변경은 `--task` 인자 추가만(분류: `nout = meta['num_classes']`, 지표 `macro_f1`; 예측: `p['horizons'][task]`, `mse`). 기본값 coal에서 출력 키는 기존과 동일.
- 모든 seed(42 포함)를 이 스크립트로 새로 돌렸고, 기존 seed 42 튜닝 기록은 재사용하지 않았다.

## 2. 대상 선정
1. `results/rq1_large/tuning_diag/tuning_selection_all.csv`에서 Table-7 5개 태스크 행(1,283행)을 골랐다.
2. `model.json → protocol.version == cpt-vs-scratch-eval-tuned-v3-table7`인 행 443개에 대해 원래 `tuning/<task>/tuning.json`에서 선택 trial(seed 42)의 `best_epoch`를 다시 읽었다. 진단 CSV의 `fragile`과 **불일치 0건**, fragile **11건**(예상 목록과 동일).
3. `model.json`에 protocol 블록이 없는 Small 계열(`eval_tuned/results/fb14112cabd84c55`, winfilter, huber, eval_tuned_ep10gpu, probe_0_2k, rq2_data_scaling_probe, layer_reuse_pilot)은 `tuning.json`의 그리드가 Table-7 그리드(18점)와 같은지로 프로토콜을 판정했다. 이 중 fragile은 **`P1_reuse_embed_s0_N128000` coal 1건뿐**이고, Small 기준 세트(`fb14112…`)는 0건이다.
   - P1은 평가 코드(`layer_reuse_pilot/eval_layer_reuse.py`)가 `eval_tuned/protocol.json`(Table-7 v3)을 그대로 쓰고 그리드도 같아서 **포함**했다. 단, 원 평가는 head seed 3개(42–44)였고 새 값은 스크립트 프로토콜대로 5개다.
4. 제외: 이전 프로토콜(`2e7e391dcb089c1e`, bs 없는 그리드) 107행, Large 0→2k(`/workspace/.../large_cpt_lr3e-4_early_*`, 별도 처리됨) 21행, Table-7이 아닌 태스크.
5. 체크포인트는 `provenance.checkpoint`에서 가져왔고 12개 모두 NFS에 존재함을 확인했다.

## 3. 재현 시험
`vanilla_large` coal: **0.42778±0.00078, 선택 1e-5/128, seed 42 규칙 선택도 1e-5/128** → 기준(0.4278±0.0008, 1e-5/128)과 일치. 통과 후 나머지 11개 실행.

## 4. 기존 vs 새 값 (`fragile_reselect_all.csv`)
| group | label | task | 기존 선택 (best_ep) | 기존 test | 새 선택 | 새 test | seed 42 재실행 선택 |
|---|---|---|---|---|---|---|---|
| large_cpt_64k | `large_cpt_lr1e-5_s0_N64000` | coal_fired_boiler | 0.005/128 (1) | 0.4202±0.0072 (n=5) | 5e-05/128 | 0.4051±0.0022 | 5e-05/128 |
| large_cpt_64k | `large_cpt_lr1e-5_s0_N32000` | coal_fired_boiler | 0.005/128 (1) | 0.4243±0.0076 (n=5) | 5e-05/128 | 0.4118±0.0016 | 5e-05/128 |
| large_cpt_64k | `large_cpt_lr1e-5_s0_N8000` | coal_fired_boiler | 0.01/256 (1) | 0.4274±0.0121 (n=5) | 5e-05/128 | 0.4114±0.0015 | 5e-05/128 |
| large_cpt_64k | `large_cpt_lr1e-5_s0_N4000` | coal_fired_boiler | 0.01/256 (1) | 0.4308±0.0122 (n=5) | 5e-05/128 | 0.4134±0.0013 | 5e-05/128 |
| large_cpt_64k | `large_cpt_lr1e-5_s0_N16000` | coal_fired_boiler | 0.01/256 (1) | 0.4298±0.0123 (n=5) | 5e-05/128 | 0.4107±0.0017 | 5e-05/128 |
| large_cpt_64k | `large_cpt_lr1e-5_s0_N2000` | coal_fired_boiler | 0.005/128 (1) | 0.4243±0.0102 (n=5) | 5e-05/128 | 0.4111±0.0029 | 5e-05/128 |
| large_rq2 | `large_rq2_B_cpt_lr3e-4_s0_N32000` | coal_fired_boiler | 0.005/128 (1) | 0.4264±0.0085 (n=5) | 5e-05/128 | 0.4149±0.0024 | 0.005/128 |
| large_rq2 | `large_rq2_B_cpt_lr3e-4_s0_N16000` | coal_fired_boiler | 0.005/128 (1) | 0.4243±0.0107 (n=5) | 5e-05/128 | 0.4052±0.0046 | 0.005/128 |
| large_rq2 | `large_rq2_M_cpt_lr3e-4_s0_N32000` | hydraulic_system | 0.05/128 (1) | 0.9832±0.0045 (n=5) | 0.01/64 | 0.9862±0.0019 | 0.05/128 |
| v3_eval | `v3_large` | coal_fired_boiler | 0.005/128 (1) | 0.4251±0.0101 (n=5) | 5e-05/128 | 0.4137±0.0013 | 5e-05/128 |
| v3_eval | `vanilla_large` | coal_fired_boiler | 0.01/256 (1) | 0.4678±0.0195 (n=5) | 1e-05/128 | 0.4278±0.0008 | 1e-05/128 |
| layer_reuse_pilot | `P1_reuse_embed_s0_N128000` | coal_fired_boiler | 0.005/128 (1) | 0.4336±0.0054 (n=3) | 0.0005/128 | 0.4226±0.0071 | 0.0005/128 |

- 12건 모두 새 선택은 tune seed 3개에서 안정적인 낮은 lr(대부분 5e-5/128)이다. head seed 간 SD는 11건에서 2–25배 작아졌고, P1_reuse만 0.0054(3 seeds) → 0.0071(5 seeds)로 커졌다. coal 평균은 0.011–0.040 좋아졌고, hydraulic(M_cpt N32000)은 +0.0031 F1.
- **seed 42 단독 규칙을 이 코드로 다시 돌리면** 12건 중 3건(rq2 B_cpt N16000/N32000 coal, M_cpt N32000 hydraulic)만 기존의 fragile 선택을 재현했다. 나머지 9건은 seed 42만으로도 안정 설정을 골랐다. 즉 fragile 선택은 같은 seed에서도 재현되지 않는 수준의 노이즈였다.

## 5. 결론 변화
### 5.1 vanilla 대비 v3 (Large, coal)
| | vanilla_large | v3_large | v3 gain (rel) | gain 95% CI | 판정 |
|---|---|---|---|---|---|
| 기존 | 0.4678 | 0.4251 | +9.14% | [0.0264, 0.0591] | WIN |
| 보정 | 0.4278 | 0.4137 | **+3.30%** | [0.0120, 0.0162] | **WIN (유지)** |

head seed별 paired 차이와 t 95% CI(기존 행을 같은 식으로 정확히 재현한 뒤 적용). v3 우위는 유지되지만 크기는 9.1% → 3.3%로 줄어든다. 보정 파일: `comparison_vs_vanilla_fragile_reselected.csv`, `v3_scaling_summary_fragile_reselected.csv`.

### 5.2 Public Large A0 pooled z (vs Small A0)
`load_small_reference()`와 같은 식(Small SD_seed = A1/A2의 N별 seed SD 분산 평균의 제곱근, A0_small = A1_mean − sign·A1_vs_A0 @N2000). Small 기준값은 불안정 선택 0건이라 바뀌지 않는다.
- coal z: −8.51 → **−0.97**
- 6-task pooled z: −2.45 → **−1.19** (예상 −1.19와 일치)

### 5.3 Large 곡선의 coal z / pooled z
| label | coal z 기존 → 새 | hydraulic z 기존 → 새 | pooled 6-task z 기존 → 새 |
|---|---|---|---|
| `large_cpt_lr1e-5_s0_N2000` | -0.33 → **+2.16** | +3.28 → +3.28 | +0.91 → **+1.33** |
| `large_cpt_lr1e-5_s0_N4000` | -1.54 → **+1.73** | +0.94 → +0.94 | +0.46 → **+1.00** |
| `large_cpt_lr1e-5_s0_N8000` | -0.91 → **+2.11** | +3.52 → +3.52 | +0.89 → **+1.39** |
| `large_cpt_lr1e-5_s0_N16000` | -1.36 → **+2.24** | +4.64 → +4.64 | +0.80 → **+1.40** |
| `large_cpt_lr1e-5_s0_N32000` | -0.32 → **+2.03** | +6.51 → +6.51 | +1.59 → **+1.98** |
| `large_cpt_lr1e-5_s0_N64000` | +0.44 → **+3.30** | +2.14 → +2.14 | +0.71 → **+1.19** |
| `large_rq2_B_cpt_lr3e-4_s0_N16000` | -0.33 → **+3.26** | +6.38 → +6.38 | +0.93 → **+1.53** |
| `large_rq2_B_cpt_lr3e-4_s0_N32000` | -0.72 → **+1.45** | +6.10 → +6.10 | +0.97 → **+1.33** |
| `large_rq2_M_cpt_lr3e-4_s0_N32000` | +1.10 → **+1.10** | +5.23 → +7.24 | +1.16 → **+1.50** |

- large_cpt **lr1e-5** 곡선은 coal z가 전 구간에서 음수(−1.5~+0.4)에서 **+1.7~+3.3**으로 바뀌고 N에 거의 무관하게 평평해진다(0.405–0.413). 기존의 "lr1e-5는 coal에서 A0 근처/이하" 해석은 선택 노이즈의 결과였다.
- large_rq2 **B_cpt** N16000/N32000의 coal z도 음수에서 +3.26/+1.45로 바뀌어, B 코퍼스 곡선의 N8k 이후 coal 하락(−0.3~−0.7)은 N8000 하나만 남는다(N8000은 안정 선택이라 재평가하지 않음).
- lr3e-4 CPT 곡선(s0)과 그 밖의 인코더는 fragile 0건이라 값이 바뀌지 않는다.
- 위 pooled z는 unified 표(`rq1/rq2_large_per_checkpoint_7tasks.csv`)의 값으로 계산했다. TC 등 다른 태스크는 표에 있는 그대로이며, **변화량(새 − 기존)은 coal/hydraulic z 변화의 1/6**이다.

## 6. 산출물
- `fragile_reselect_all.csv` — 인코더별 기존/새 선택·test, seed 42 재실행 선택
- `*_fragile_reselected.csv` — 기존 요약표 복사본에서 대상 값만 교체(`reselected`/`reselected_note` 열). 원본은 수정하지 않음.
  - `rq1_large_per_checkpoint_7tasks_…`, `rq2_large_per_checkpoint_7tasks_…`, `v3_scaling_summary_…`, `comparison_vs_vanilla_…`, `layer_reuse_pilot_N128000_…`(raw coal만 교체, `*_norm`·`mean_norm_*`는 **재계산하지 않음**)
- `corrected_tables_changes.csv`, `z_impact_large_curves.csv`, `conclusions.json`
- `raw/` — 각 인코더의 `summary.json`, `tuning_trials.json`, 샤드별 요약, 실행 로그; `jobs/` — jobs JSON, env, 실행 스크립트; `targets.json`
- 분석 스크립트: `src/tools/fragile_reselect_analyze.py`

## 7. 한계
- **안정 선택은 재평가하지 않았다.** 근거: Large 0→2k s0의 coal 12개 사례(`early_0_2k_s0_report.md` §2)에서 멀티시드 재선택은 8개가 같은 설정, 4개가 bs만 다른 설정이었고 test 차이 ≤ 0.0032, coal z 차이 ≤ 0.60이었다. 안정 선택에 남는 bs 선택 노이즈는 이 정도 크기다.
- 재선택된 값은 tune seed 3개 평균 규칙, 나머지는 seed 42 단일 규칙이라 규칙이 섞여 있다. 위 근거로 그 차이는 z 0.6 이내로 본다.
- P1_reuse는 원래 head seed 3개, 새 값은 5개다. layer_reuse 표의 정규화 열은 재계산하지 않았다.
- 실행 환경: server01, H200(ixGPU 가상화), 2 샤드 병렬. 재현 시험 외 11개는 2026-12-09 02:58–03:41 KST.
