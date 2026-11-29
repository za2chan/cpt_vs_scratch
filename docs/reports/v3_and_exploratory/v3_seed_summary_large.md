# v3 seed analysis — large (seeds 42, 43, 44)

Selected checkpoint unless noted. Samyang: test MAE, original units (lower is better). Turning: window-level macro-F1 (higher is better); run-level = majority vote per test run (17 runs).
Δ is oriented so that positive = the first condition is better. CI: 95% paired bootstrap of the seed-averaged Δ over test units (Turning: runs, Samyang: blocks of 24 windows), 2000 draws. `+k/n` = seeds with positive Δ.

## large (seeds [42, 43, 44])

### samyang / linear_probe

| condition | test (selected) | test (last) |
|---|---|---|
| A | 6.825±0.162 | 7.220±0.032 |
| B_m20 | 7.013±0.186 | 7.200±0.019 |
| B_full | 6.354±0.230 | 6.384±0.002 |
| C | 6.920±0.485 | 6.981±0.011 |
| D_m20 | 6.599±0.137 | 6.811±0.033 |
| D_full | 6.356±0.084 | 6.510±0.053 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.188 (0.050) | 0/3 | [-0.392, +0.120] |
| B_full − A | full-corpus pretraining | +0.471 (0.069) | 3/3 | [+0.204, +0.821] * |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.659 (0.066) | 3/3 | [+0.364, +1.009] * |
| C − A | TAPT from P | -0.095 (0.342) | 1/3 | [-0.692, +0.541] |
| D_m20 − C | M20 pretraining before TAPT | +0.321 (0.350) | 2/3 | [-0.100, +0.833] |
| D_full − C | full pretraining before TAPT | +0.564 (0.434) | 3/3 | [-0.043, +1.247] |
| D_full − D_m20 | full vs M20 (after TAPT) | +0.243 (0.092) | 3/3 | [-0.022, +0.493] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.414 (0.049) | 3/3 | [+0.105, +0.720] * |
| D_full − B_full | TAPT from B_full | -0.002 (0.159) | 2/3 | [-0.358, +0.273] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 300 | TAPT 600 | TAPT 1200 | TAPT 2400 | selected |
|---|---|---|---|---|---|
| C | 7.248±0.037 | 6.421±0.149 | 6.330±0.135 | 6.986±0.428 | 6.920±0.485 |
| D_m20 | 7.166±0.017 | 7.153±0.071 | 6.922±0.391 | 7.149±0.094 | 6.599±0.137 |
| D_full | 6.701±0.282 | 6.727±0.367 | 6.610±0.034 | 6.951±0.329 | 6.356±0.084 |

### samyang / full_finetune

| condition | test (selected) | test (last) |
|---|---|---|
| A | 6.555±0.184 | 6.474±0.232 |
| B_m20 | 7.005±0.090 | 7.015±0.122 |
| B_full | 6.506±0.117 | 6.221±0.097 |
| C | 6.276±0.124 | 6.345±0.139 |
| D_m20 | 6.804±0.123 | 6.660±0.028 |
| D_full | 6.709±0.149 | 6.292±0.247 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.449 (0.095) | 0/3 | [-1.008, +0.061] |
| B_full − A | full-corpus pretraining | +0.049 (0.199) | 2/3 | [-0.593, +0.843] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.499 (0.125) | 3/3 | [-0.169, +1.301] |
| C − A | TAPT from P | +0.280 (0.230) | 3/3 | [-0.245, +0.778] |
| D_m20 − C | M20 pretraining before TAPT | -0.528 (0.171) | 0/3 | [-1.014, +0.005] |
| D_full − C | full pretraining before TAPT | -0.433 (0.171) | 0/3 | [-1.149, +0.306] |
| D_full − D_m20 | full vs M20 (after TAPT) | +0.095 (0.270) | 2/3 | [-0.461, +0.685] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.201 (0.214) | 3/3 | [-0.149, +0.515] |
| D_full − B_full | TAPT from B_full | -0.203 (0.140) | 0/3 | [-0.577, +0.051] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 2400 | selected |
|---|---|---|
| C | 6.925±0.379 | 6.276±0.124 |
| D_m20 | 6.722±0.447 | 6.804±0.123 |
| D_full | 7.168±0.122 | 6.709±0.149 |

### turning_chatter / linear_probe

| condition | test (selected) | test (last) | run-level acc | run-level macro-F1 |
|---|---|---|---|---|
| A | 0.615±0.008 | 0.614±0.004 | 0.804±0.034 | 0.760±0.059 |
| B_m20 | 0.590±0.027 | 0.640±0.003 | 0.784±0.034 | 0.726±0.059 |
| B_full | 0.626±0.004 | 0.622±0.006 | 0.824±0.000 | 0.794±0.000 |
| C | 0.590±0.032 | 0.614±0.012 | 0.784±0.034 | 0.726±0.059 |
| D_m20 | 0.614±0.026 | 0.638±0.012 | 0.804±0.068 | 0.752±0.104 |
| D_full | 0.606±0.028 | 0.654±0.012 | 0.843±0.034 | 0.820±0.045 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.026 (0.035) | 1/3 | [-0.047, +0.008] |
| B_full − A | full-corpus pretraining | +0.011 (0.004) | 3/3 | [-0.026, +0.046] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.036 (0.031) | 3/3 | [-0.008, +0.065] |
| C − A | TAPT from P | -0.025 (0.025) | 1/3 | [-0.056, +0.022] |
| D_m20 − C | M20 pretraining before TAPT | +0.023 (0.039) | 2/3 | [+0.001, +0.044] * |
| D_full − C | full pretraining before TAPT | +0.016 (0.060) | 2/3 | [-0.014, +0.037] |
| D_full − D_m20 | full vs M20 (after TAPT) | -0.008 (0.037) | 1/3 | [-0.048, +0.022] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.024 (0.047) | 2/3 | [-0.003, +0.064] |
| D_full − B_full | TAPT from B_full | -0.020 (0.031) | 0/3 | [-0.069, +0.045] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 300 | TAPT 600 | TAPT 1200 | TAPT 2400 | selected |
|---|---|---|---|---|---|
| C | 0.578±0.033 | 0.586±0.034 | 0.577±0.038 | 0.590±0.032 | 0.590±0.032 |
| D_m20 | 0.613±0.015 | 0.617±0.003 | 0.615±0.010 | 0.613±0.027 | 0.614±0.026 |
| D_full | 0.622±0.007 | 0.595±0.046 | 0.602±0.025 | 0.606±0.028 | 0.606±0.028 |

### turning_chatter / full_finetune

| condition | test (selected) | test (last) | run-level acc | run-level macro-F1 |
|---|---|---|---|---|
| A | 0.593±0.027 | 0.600±0.036 | 0.784±0.034 | 0.703±0.061 |
| B_m20 | 0.573±0.055 | 0.620±0.022 | 0.784±0.034 | 0.702±0.047 |
| B_full | 0.644±0.041 | 0.647±0.031 | 0.824±0.000 | 0.788±0.014 |
| C | 0.613±0.019 | 0.618±0.037 | 0.843±0.034 | 0.796±0.039 |
| D_m20 | 0.577±0.026 | 0.633±0.020 | 0.765±0.059 | 0.651±0.139 |
| D_full | 0.596±0.025 | 0.657±0.021 | 0.784±0.034 | 0.727±0.040 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.020 (0.051) | 1/3 | [-0.080, +0.055] |
| B_full − A | full-corpus pretraining | +0.051 (0.068) | 2/3 | [+0.010, +0.103] * |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.070 (0.072) | 3/3 | [-0.029, +0.119] |
| C − A | TAPT from P | +0.020 (0.035) | 2/3 | [-0.008, +0.073] |
| D_m20 − C | M20 pretraining before TAPT | -0.036 (0.021) | 0/3 | [-0.114, +0.034] |
| D_full − C | full pretraining before TAPT | -0.017 (0.025) | 1/3 | [-0.064, +0.038] |
| D_full − D_m20 | full vs M20 (after TAPT) | +0.019 (0.006) | 3/3 | [-0.035, +0.094] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.004 (0.032) | 2/3 | [-0.039, +0.027] |
| D_full − B_full | TAPT from B_full | -0.048 (0.061) | 1/3 | [-0.107, +0.027] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 2400 | selected |
|---|---|---|
| C | 0.613±0.019 | 0.613±0.019 |
| D_m20 | 0.580±0.029 | 0.577±0.026 |
| D_full | 0.596±0.025 | 0.596±0.025 |

`*` = 95% CI excludes 0. The CI covers test-sample uncertainty of the seed-averaged effect; seed-to-seed variation is shown separately (seed std, sign count). B_full differs from B_m20 in corpus size, composition and number of updates.