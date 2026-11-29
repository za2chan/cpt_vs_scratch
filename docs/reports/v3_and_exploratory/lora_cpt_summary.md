# Full vs LoRA CPT (M20) — linear probe

Mean ± sample std over seeds (cpt seed = probe seed). Test metric of the val-selected head (v3 rule); last head in the next column. Samyang: MAE (original units, lower is better); Turning: window macro-F1 (higher is better).

## samyang

| size | condition | CPT % | n | test (selected) | test (last) | M val recon | CPT train min | peak alloc / reserved GiB | trainable params |
|---|---|---:|---:|---|---|---|---:|---|---:|
| large | original | 0 | 3 | 6.8250 ± 0.1617 | 7.2201 ± 0.0317 | – | – | – / – | 0 |
| large | full_v1 | 100 | 3 | 7.0129 ± 0.1865 | 7.1995 ± 0.0189 | – | 60.1 | 36.5 / – | 341,248,520 |
| large | full_rerun | 25 | 3 | 7.0687 ± 0.1435 | 7.4242 ± 0.0240 | 0.3985 | 30.2 | 36.5 / 39.6 | 341,248,520 |
| large | full_rerun | 50 | 3 | 7.0430 ± 0.1750 | 7.3158 ± 0.0153 | 0.3955 | 30.2 | 36.5 / 39.6 | 341,248,520 |
| large | full_tuned | 25 | 3 | 6.8111 ± 0.2740 | 6.9039 ± 0.1218 | 0.3801 | 60.4 | 36.5 / 39.6 | 341,248,520 |
| large | full_tuned | 50 | 3 | 6.9099 ± 0.2591 | 6.9322 ± 0.0813 | 0.3759 | 60.4 | 36.5 / 39.6 | 341,248,520 |
| large | full_tuned | 100 | 3 | 6.8225 ± 0.2119 | 6.9061 ± 0.0758 | 0.3683 | 60.4 | 36.5 / 39.6 | 341,248,520 |
| large | lora8 | 25 | 3 | 6.7679 ± 0.1012 | 6.8914 ± 0.0573 | 0.3889 | 78.0 | 32.4 / 36.2 | 3,784,704 |
| large | lora8 | 50 | 3 | 6.7402 ± 0.2588 | 6.7770 ± 0.0987 | 0.3791 | 78.0 | 32.4 / 36.2 | 3,784,704 |
| large | lora8 | 100 | 3 | 6.9408 ± 0.0680 | 6.9118 ± 0.0595 | 0.3766 | 78.0 | 32.4 / 36.2 | 3,784,704 |
| large | lora64 | 25 | 3 | 6.9415 ± 0.2629 | 6.9775 ± 0.3550 | 0.3843 | 77.9 | 32.8 / 36.8 | 30,277,632 |
| large | lora64 | 50 | 3 | 6.7537 ± 0.1650 | 6.8291 ± 0.0833 | 0.3769 | 77.9 | 32.8 / 36.8 | 30,277,632 |
| large | lora64 | 100 | 3 | 6.8508 ± 0.0874 | 6.9430 ± 0.0531 | 0.3711 | 77.9 | 32.8 / 36.8 | 30,277,632 |

## turning_chatter

| size | condition | CPT % | n | test (selected) | test (last) | M val recon | CPT train min | peak alloc / reserved GiB | trainable params |
|---|---|---:|---:|---|---|---|---:|---|---:|
| large | original | 0 | 3 | 0.6152 ± 0.0081 | 0.6139 ± 0.0035 | – | – | – / – | 0 |
| large | full_v1 | 100 | 3 | 0.5897 ± 0.0272 | 0.6404 ± 0.0031 | – | 60.1 | 36.5 / – | 341,248,520 |
| large | full_rerun | 25 | 3 | 0.5990 ± 0.0332 | 0.6218 ± 0.0002 | 0.3985 | 30.2 | 36.5 / 39.6 | 341,248,520 |
| large | full_rerun | 50 | 3 | 0.5860 ± 0.0257 | 0.6362 ± 0.0020 | 0.3955 | 30.2 | 36.5 / 39.6 | 341,248,520 |
| large | full_tuned | 25 | 3 | 0.6309 ± 0.0073 | 0.6299 ± 0.0082 | 0.3801 | 60.4 | 36.5 / 39.6 | 341,248,520 |
| large | full_tuned | 50 | 3 | 0.6214 ± 0.0056 | 0.6221 ± 0.0037 | 0.3759 | 60.4 | 36.5 / 39.6 | 341,248,520 |
| large | full_tuned | 100 | 3 | 0.5946 ± 0.0162 | 0.5982 ± 0.0140 | 0.3683 | 60.4 | 36.5 / 39.6 | 341,248,520 |
| large | lora8 | 25 | 3 | 0.6325 ± 0.0113 | 0.6317 ± 0.0079 | 0.3889 | 78.0 | 32.4 / 36.2 | 3,784,704 |
| large | lora8 | 50 | 3 | 0.6208 ± 0.0070 | 0.6218 ± 0.0135 | 0.3791 | 78.0 | 32.4 / 36.2 | 3,784,704 |
| large | lora8 | 100 | 3 | 0.6090 ± 0.0193 | 0.6054 ± 0.0190 | 0.3766 | 78.0 | 32.4 / 36.2 | 3,784,704 |
| large | lora64 | 25 | 3 | 0.6331 ± 0.0038 | 0.6312 ± 0.0048 | 0.3843 | 77.9 | 32.8 / 36.8 | 30,277,632 |
| large | lora64 | 50 | 3 | 0.6158 ± 0.0056 | 0.6129 ± 0.0060 | 0.3769 | 77.9 | 32.8 / 36.8 | 30,277,632 |
| large | lora64 | 100 | 3 | 0.6059 ± 0.0077 | 0.6101 ± 0.0065 | 0.3711 | 77.9 | 32.8 / 36.8 | 30,277,632 |

## LR search (validation reconstruction loss at T; no downstream metric used)

| size | run | lr | val recon @T | train loss last100 |
|---|---|---:|---:|---:|
| large | full_rerun_lr0.0001 | 0.0001 | 0.37300 | 0.27482 |
| large | full_rerun_lr0.0003 | 0.0003 | 0.36706 | 0.26395 |
| large | full_rerun_lr0.001 | 0.001 | 0.37287 | 0.26678 |
| large | full_rerun_lr3e-05 | 3e-05 | 0.38074 | 0.29516 |
| large | lora64_lr0.0001 | 0.0001 | 0.38296 | 0.29923 |
| large | lora64_lr0.0002 | 0.0002 | 0.37781 | 0.28571 |
| large | lora64_lr0.0005 | 0.0005 | 0.37342 | 0.27106 |
| large | lora64_lr0.001 | 0.001 | 0.37022 | 0.26736 |
| large | lora64_lr0.002 | 0.002 | 0.37502 | 0.27054 |
| large | lora8_lr0.0001 | 0.0001 | 0.39444 | 0.32568 |
| large | lora8_lr0.0002 | 0.0002 | 0.38776 | 0.31110 |
| large | lora8_lr0.0005 | 0.0005 | 0.38251 | 0.29441 |
| large | lora8_lr0.001 | 0.001 | 0.37847 | 0.28276 |
| large | lora8_lr0.002 | 0.002 | 0.37621 | 0.27825 |
| large | lora8_lr0.004 | 0.004 | 0.37619 | 0.27825 |

## Interpretation limits

- Full (full_v1 / full_rerun) vs LoRA differ in the whole update scheme (all parameters incl. patch embedding, norms, head vs low-rank updates of 7 Linears per block). Only LoRA vs LoRA of different rank (same targets, same frozen set) isolates rank.
- 25% / 50% points are checkpoints of one cosine schedule over T; they are not runs that completed their own learning-rate decay at that budget.
- LR: Full uses the inherited 1e-5 (no search on record). If LoRA LRs were selected by lr_search and Full was not searched, the comparison is not search-budget matched.
- cpt_seed == probe_seed in every row (v3 design); seed variation mixes CPT and probe randomness.
- full_v1 cost fields come from the v1 run: no reserved memory, val loss with random masks (not comparable to val_recon_loss_fixed_mask).
