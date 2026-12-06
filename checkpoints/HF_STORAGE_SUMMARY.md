# HuggingFace Checkpoint Backup Storage Summary

- Generated: **2026-12-06 20:41 KST**
- Scope: 순수 모델 가중치(`model_N*.pth`)만 집계 (옵티마이저 상태 `*.pt`, `head.pth`, 중복 `model_N000000.pth` 제외)
- `v3` (`final_retrain_v3`)는 이미 백업 완료로 별도 표기 (`tier=already_backed_up`).

## 1. 그룹별 용량 요약

| Tier | Group | Files | Size (GiB) | Notes |
|---|---|---:|---:|---|
| `already_backed_up` | `v3_already_backed_up` | 3 | 1.85 | 이미 백업 완료 (`postech-lst/mfm-moment-post-nomax-v2-*`) |
| `core` | `large_data_scaling_125` | 12 | 15.48 | Large 12.5% 데이터 스케일링 (`CPT`/`Scratch`, 1k–32k) |
| `core` | `rq1_large` | 32 | 41.29 | Large CPT (`lr1e-5`, `lr3e-4` 2k–128k) + Large Scratch (`lr3e-4`, s0–s2) |
| `core` | `rq1_small_lr1e-3` | 46 | 6.50 | Small 65-domain 메인 (`A1`/`A2`, s0–s2, 2k–128k) |
| `core` | `rq1_small_lr1e-4` | 21 | 2.97 | Small 65-domain LR 민감도 (`A1`, s0–s2, 2k–128k) |
| `core` | `rq2_data_scaling_probe` | 24 | 3.39 | Small 고정 마스크 (`1/8`, `Full`) + `1/8` 64k 연장 |
| `core` | `rq2_small` | 174 | 24.57 | Small 도메인 구성 (`M/B/MB` 3-seed + `R/RM/RB/RMB` 1-seed, 1k–64k) |
| `core` | `small_data_scaling_125` | 36 | 5.08 | Small 12.5% 데이터 스케일링 3-seed (`A1`/`A2`, 1k–32k) |
| `large_rq2` | `large_rq2` | 36 | 46.45 | Large 도메인 구성 완료분 (`B`/`MB`/`M` × `CPT`/`Scratch`, 1k–32k) |
| `optional_aux` | `aux_huber_pilot` | 8 | 1.13 | 선택 보조 실험 |
| `optional_aux` | `aux_layer_reuse_pilot` | 18 | 2.54 | 선택 보조 실험 |
| `optional_aux` | `aux_rho1_filter` | 7 | 0.99 | 선택 보조 실험 |
| `optional_aux` | `aux_rq2_lr_probe` | 3 | 0.42 | 선택 보조 실험 |
| `optional_aux` | `aux_rq2_pilot4k` | 18 | 2.54 | 선택 보조 실험 |
| `optional_aux` | `aux_small_pilot` | 12 | 1.69 | 선택 보조 실험 |
| `optional_aux` | `aux_winfilter` | 18 | 2.54 | 선택 보조 실험 |

## 2. 합계 및 예상 필요 공간

- **Core 메인 전 예산 (`core`)**: **345 files / 99.29 GiB**
- **Core + Large RQ2 (`core` + `large_rq2`)**: **381 files / 145.74 GiB**
- **선택 보조 실험 (`optional_aux`)까지 전부 포함 시**: **+84 files / +11.86 GiB** → 총 **465 files / 157.61 GiB**

## 3. 업로드 실행 방법 (확인 후 실행)
```bash
# 1) 매니페스트 갱신
python3 src/tools/build_hf_manifest.py --workers 16

# 2) Dry-run 확인 (기본값 — 실제 업로드 안 함)
/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/upload_to_hf.py --repo-id postech-lst/mfg-tsfm-checkpoints --tier core large_rq2

# 3) 실제 고속 배치 업로드 (Private repo 자동 생성, 이미 올라간 동일 경로는 자동 스킵)
HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface /mnt/workspace/jaechan_lee/project/nomax_env/bin/python \
  src/tools/upload_to_hf.py --repo-id postech-lst/mfg-tsfm-checkpoints --tier core large_rq2 --execute
```
