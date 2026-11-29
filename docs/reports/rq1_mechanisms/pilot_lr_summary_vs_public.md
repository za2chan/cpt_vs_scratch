# Small Pilot A1 (seed 0, 11,780 steps) vs Public MOMENT-1-small (7 Tasks)

- Baseline `Public Small` = `vanilla_small` (`final_retrain_v3_eval/results/summary.csv`).
- Reference `v3_small` = cosine LR `1e-5`, 11,780 steps (5 head seeds on Table 7).
- Marker `✓` = strictly better than `Public Small`.

| Task | Dir | Public Small | v3_small (cos 1e-5) | LR `1e-5` | LR `3e-5` | LR `1e-4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| tep | ↑ | 0.9976 | 0.9963 | 0.9970 | 0.9954 | 0.9943 |
| sk_chemical | ↑ | 0.4702 | 0.4250 | 0.3997 | 0.4080 | 0.3991 |
| hydraulic_system | ↑ | 0.9752 | 0.9757 ✓ | **0.9794** ✓ | **0.9777** ✓ | **0.9850** ✓ |
| turning_chatter | ↑ | 0.6975 | 0.6850 | 0.6846 | 0.6685 | 0.6894 |
| samyang | ↓ | 0.8579 | 0.8263 ✓ | **0.8092** ✓ | 0.8968 | 0.9093 |
| coal_fired_boiler | ↓ | 0.4227 | 0.4151 ✓ | **0.4017** ✓ | **0.3979** ✓ | **0.4094** ✓ |
| mcmaster | ↓ | 3.4510 | 3.5085 | 3.5401 | 3.5152 | 3.5820 |
| **Wins vs Public Small** | — | — | **3/7** | **3/7** | **2/7** | **2/7** |
