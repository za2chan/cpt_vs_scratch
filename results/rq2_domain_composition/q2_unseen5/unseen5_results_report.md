# Q2 Unseen-5 실험 결과 리포트: Best-so-far (BSF) 성능곡선 & 4-패널 Z-score

> **기준 시점**: 2026-11-29 02:41 KST  
> **BSF 정의** (`cpt_vs_scratch/src/rq1_large/plot_small_vs_large_best_so_far.py`와 동일):  
> - **종합 곡선(Global Single-Checkpoint BSF)**: 예산 `N`까지 3-시드 평균 5-태스크 종합 점수(`Mean Rel. Gain vs. A0` / `Mean Z-score vs. A0`)의 누적 최댓값 (`cummax`)  
> - **태스크별 곡선(Per-Task BSF)**: 예산 `N`까지 각 태스크 3-시드 평균 `Rel. Gain vs. A0 (%)`의 누적 최댓값 (`cummax`)  
> **생성 스크립트**: `../../scripts/45_q2_unseen5_export_and_plot.py`

---

## 1. M / B / MB / Full (65-도메인) 4-패널 Best-so-far Z-score 플롯

![Unseen-5 4-Panel Best-so-far Z-score](figures/q2_unseen5_4panel_zscore_bsf.png)

---

## 2. Unseen-5 Best-so-far 종합 및 태스크별 성능곡선 (65-도메인 A1/A2 오버레이)

![Q2 Unseen-5 Best-so-far Performance Curves](figures/q2_unseen5_performance_curves.png)

---

## 3. Best-so-far Z-score 통합 비교 및 CPT–Scratch 수렴 곡선

![Unseen-5 Best-so-far Aggregate Dynamics](figures/q2_unseen5_aggregate_convergence.png)

---

## 4. Best-so-far 종합 정량 요약표 (Global Single-Checkpoint BSF, 3-Seed Mean)

| 인코더 | `1k` (Rel% / Z) | `2k` | `4k` | `8k` | `16k` | `32k` | `64k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B_CPT`** | `-1.10` / `+0.25` | `-0.51` / `+0.37` | **`+0.42`** / **`+0.69`** | **`+0.42`** / `+0.69` | **`+1.63`** / **`+0.93`** | **`+2.08`** / **`+1.20`** | **`+2.15`** / **`+1.20`** |
| **`65-dom A1 (CPT)`** | — | `-2.85` / `-0.24` | `-1.47` / `+0.14` | `-0.23` / `+0.64` | `+0.74` / `+0.91` | `+1.09` / `+1.06` | `+1.09` / `+1.06` |
| **`B_Scratch`** | `-12.20` / `-5.64` | `-4.58` / `-1.72` | `-1.79` / `-0.89` | `+0.17` / **`+0.74`** | `+0.17` / `+0.74` | `+0.32` / `+0.78` | `+0.32` / `+0.78` |
| **`MB_Scratch`** | `-8.37` / `-2.59` | `-7.23` / `-2.13` | `-7.23` / `-1.66` | `-4.40` / `-0.68` | `-1.57` / `+0.26` | `-0.50` / `+0.53` | `+0.20` / `+0.86` |
| **`65-dom A2 (Scr)`** | — | `-4.87` / `-1.72` | `-2.96` / `-0.47` | `-2.96` / `-0.29` | `-2.43` / `+0.27` | `-0.11` / `+0.72` | `+0.17` / `+0.95` |
| **`MB_CPT`** | `-2.51` / `-0.05` | `-1.99` / `+0.22` | `-1.99` / `+0.22` | `-1.44` / `+0.22` | `-0.91` / `+0.22` | `-0.91` / `+0.22` | `-0.63` / `+0.62` |
| **`M_CPT`** | `-3.50` / `-0.43` | `-3.48` / `-0.43` | `-3.48` / `-0.43` | `-3.48` / `-0.43` | `-3.48` / `-0.43` | `-3.48` / `-0.43` | `-2.96` / `+0.06` |
| **`M_Scratch`** | `-9.31` / `-3.64` | `-7.11` / `-1.85` | `-5.31` / `-1.01` | `-5.31` / `-1.01` | `-5.31` / `-1.01` | `-5.15` / `-0.54` | `-3.38` / `-0.04` |

---

## 5. 저장된 산출물 위치

### 논문용 벡터 PDF & PNG
- **4-패널 Z-score (`M / B / MB / Full`)**: `figures/q2_unseen5_4panel_zscore_bsf.pdf` / `.png`
- **종합 + 5태스크 BSF 곡선**: `figures/q2_unseen5_performance_curves.pdf` / `.png`
- **Z-score 통합 & CPT–Scratch 수렴**: `figures/q2_unseen5_aggregate_convergence.pdf` / `.png`

### 집계 CSV (`bsf_mean`, `bsf_rel_gain_vs_a0_pct`, `bsf_z_vs_a0` 포함)
- `q2_unseen5_3seed_summary.csv` (미러: `/mnt/workspace/jaechan_lee/cpt_vs_scratch/results/unified/rq2_unseen5_3seed_summary.csv`)
- `q2_unseen5_per_checkpoint.csv` (미러: `/mnt/workspace/jaechan_lee/cpt_vs_scratch/results/unified/rq2_unseen5_per_checkpoint.csv`)
