# MOMENT-Small Partial Layer-Reuse (Spectrum) Pilot Notes

## 1. Experimental Setup & Structural Decisions
- **Model**: `AutonLab/MOMENT-1-small` (HF rev `411e288`, `L = 8` T5 encoder blocks).
- **Conditions (all `seed=0`, `peak_lr=1e-3`, `batch_size=2048`, 32K WSD steps)**:
  - `P0` (`scratch`): existing `A2_s0_lr1e-3` 32K checkpoint (0% active params reused).
  - `P1` (`reuse_embed`): `patch_embedding.*` reused (4,608 / 18,891,976 active params = 0.024%); all encoder blocks, `final_layer_norm`, and `head` reinitialized with exact `A2` scratch init.
  - `P2` (`reuse_lower_half`): `patch_embedding.*` + `encoder.block.0..3` reused (9,446,080 / 18,891,976 active params = 50.00%); `encoder.block.4..7`, `final_layer_norm`, and `head` reinitialized.
  - `P3` (`full`): existing `A1_s0_lr1e-3` 32K checkpoint (100% reused).
- **T5 `relative_attention_bias` handling**: In HF T5, `encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight` `(32, 6)` resides exclusively in block 0 and is shared across all 8 layers. Consequently, it is **reinitialized in P1** and **reused in P2**.
- **Unused T5 `encoder.embed_tokens.weight`**: The `(32128, 512)` NLP token embedding matrix (16,449,536 params) is unused during MOMENT forward passes (`inputs_embeds` bypasses token lookup). Reuse percentages are reported primarily on **active parameters (18,891,976)**, with total parameters (35,341,512) also logged in `layer_reuse_pilot.csv`.

## 2. Monotonicity (`P0 ≤ P1 ≤ P2 ≤ P3`)
- **Monotonic tasks**: 1 / 7 (`['tep']`)
- **Non-monotonic tasks**: 6 / 7 (`['sk_chemical', 'hydraulic_system', 'turning_chatter_fw', 'samyang', 'coal_fired_boiler', 'mcmaster_soc']`)
- **Near-zero denominator tasks** (excluded from normalized mean, rel tol=0.002): `['hydraulic_system']`
- **Single-seed tasks where P3 ≤ P0** (`seed=0` only): `['sk_chemical', 'hydraulic_system']`

## 3. Where Does the CPT Gain Concentrate?
- Mean normalized gain across `P3 > P0` tasks (5 tasks):
  - `P0 → P1` (patch embedding only): `+0.466`
  - `P1 → P2` (+ lower half blocks 0–3 & rel pos bias): `-0.459`
  - `P2 → P3` (+ upper half blocks 4–7 & final norm): `+0.993`
- **Largest single-stage contribution**: Upper half blocks 4–7 + final norm (P2→P3)

## 4. Summary Table (32K, `seed=0`)

|  | active_reuse_pct | final_val_loss | tep | sk_chemical | hydraulic_system | turning_chatter_fw | samyang | coal_fired_boiler | mcmaster_soc | mean_norm_all_valid | mean_norm_pos_cpt_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla | 100.0000 | nan | 0.9974 | 0.4697 | 0.9752 | 0.7230 | 0.8542 | 0.4226 | 3.4510 | -0.3276 | 0.2971 |
| P0 | 0.0000 | 0.2285 | 0.9945 | 0.4442 | 0.9825 | 0.6491 | 0.8410 | 0.4127 | 3.5638 | 0.0000 | 0.0000 |
| P1 | 0.0244 | 0.2286 | 0.9984 | 0.4552 | 0.9828 | 0.7303 | 0.8626 | 0.4076 | 3.5828 | 0.1405 | 0.4665 |
| P2 | 50.0005 | 0.2284 | 0.9985 | 0.4305 | 0.9843 | 0.7329 | 0.8758 | 0.4132 | 3.7206 | 0.3153 | 0.0071 |
| P3 | 100.0000 | 0.2259 | 0.9988 | 0.4368 | 0.9820 | 0.7100 | 0.7849 | 0.4051 | 3.4645 | 1.0000 | 1.0000 |

## 5. Limitations
- **Single seed (`seed=0`)**: This appendix pilot uses 1 training seed (`seed=0`) matching the primary run, so per-task fluctuations (especially on noisy single-seed tasks like `sk_chemical` or `turning_chatter_fw`) should be interpreted cautiously.
- **Scope**: Only `P1` and `P2` were newly trained; layer-by-layer sweeps (`k=1..7`) or upper-only reuse are left as future work.
