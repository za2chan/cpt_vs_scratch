# v3 seed analysis — small, base (seeds 42, 43, 44)

Selected checkpoint unless noted. Samyang: test MAE, original units (lower is better). Turning: window-level macro-F1 (higher is better); run-level = majority vote per test run (17 runs).
Δ is oriented so that positive = the first condition is better. CI: 95% paired bootstrap of the seed-averaged Δ over test units (Turning: runs, Samyang: blocks of 24 windows), 2000 draws. `+k/n` = seeds with positive Δ.

## small (seeds [42, 43, 44])

### samyang / linear_probe

| condition | test (selected) | test (last) |
|---|---|---|
| A | 6.464±0.164 | 6.678±0.024 |
| B_m20 | 6.472±0.077 | 6.546±0.014 |
| B_full | 6.318±0.021 | 6.365±0.030 |
| C | 6.268±0.134 | 6.431±0.064 |
| D_m20 | 6.554±0.126 | 6.639±0.022 |
| D_full | 6.284±0.039 | 6.291±0.035 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.008 (0.240) | 1/3 | [-0.311, +0.305] |
| B_full − A | full-corpus pretraining | +0.146 (0.184) | 2/3 | [-0.406, +0.698] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.154 (0.059) | 3/3 | [-0.167, +0.459] |
| C − A | TAPT from P | +0.196 (0.106) | 3/3 | [-0.108, +0.537] |
| D_m20 − C | M20 pretraining before TAPT | -0.286 (0.131) | 0/3 | [-0.944, +0.260] |
| D_full − C | full pretraining before TAPT | -0.017 (0.128) | 2/3 | [-0.670, +0.526] |
| D_full − D_m20 | full vs M20 (after TAPT) | +0.269 (0.088) | 3/3 | [+0.083, +0.463] * |
| D_m20 − B_m20 | TAPT from B_m20 | -0.082 (0.122) | 1/3 | [-0.345, +0.114] |
| D_full − B_full | TAPT from B_full | +0.033 (0.041) | 2/3 | [-0.186, +0.206] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 300 | TAPT 600 | TAPT 1200 | TAPT 2400 | selected |
|---|---|---|---|---|---|
| C | 6.204±0.151 | 6.383±0.132 | 6.376±0.111 | 6.379±0.089 | 6.268±0.134 |
| D_m20 | 6.540±0.229 | 6.535±0.091 | 6.533±0.056 | 6.540±0.054 | 6.554±0.126 |
| D_full | 6.315±0.063 | 6.306±0.061 | 6.477±0.184 | 6.583±0.160 | 6.284±0.039 |

### samyang / full_finetune

| condition | test (selected) | test (last) |
|---|---|---|
| A | 6.623±0.250 | 6.623±0.250 |
| B_m20 | 6.689±0.130 | 6.659±0.116 |
| B_full | 6.679±0.220 | 6.638±0.212 |
| C | 6.557±0.172 | 6.546±0.159 |
| D_m20 | 6.790±0.102 | 6.784±0.098 |
| D_full | 6.800±0.234 | 6.729±0.234 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.066 (0.120) | 1/3 | [-0.290, +0.126] |
| B_full − A | full-corpus pretraining | -0.056 (0.051) | 1/3 | [-0.317, +0.206] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.010 (0.098) | 2/3 | [-0.262, +0.355] |
| C − A | TAPT from P | +0.067 (0.096) | 2/3 | [-0.092, +0.212] |
| D_m20 − C | M20 pretraining before TAPT | -0.234 (0.079) | 0/3 | [-0.478, -0.046] * |
| D_full − C | full pretraining before TAPT | -0.244 (0.065) | 0/3 | [-0.519, +0.023] |
| D_full − D_m20 | full vs M20 (after TAPT) | -0.010 (0.135) | 1/3 | [-0.271, +0.313] |
| D_m20 − B_m20 | TAPT from B_m20 | -0.101 (0.029) | 0/3 | [-0.327, +0.075] |
| D_full − B_full | TAPT from B_full | -0.122 (0.015) | 0/3 | [-0.263, +0.011] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 2400 | selected |
|---|---|---|
| C | 6.918±0.200 | 6.557±0.172 |
| D_m20 | 6.949±0.233 | 6.790±0.102 |
| D_full | 7.043±0.534 | 6.800±0.234 |

### turning_chatter / linear_probe

| condition | test (selected) | test (last) | run-level acc | run-level macro-F1 |
|---|---|---|---|---|
| A | 0.561±0.004 | 0.557±0.003 | 0.706±0.000 | 0.531±0.014 |
| B_m20 | 0.557±0.001 | 0.558±0.004 | 0.765±0.000 | 0.684±0.013 |
| B_full | 0.568±0.008 | 0.564±0.006 | 0.765±0.000 | 0.669±0.000 |
| C | 0.566±0.006 | 0.569±0.004 | 0.745±0.034 | 0.606±0.085 |
| D_m20 | 0.549±0.008 | 0.543±0.003 | 0.765±0.000 | 0.665±0.008 |
| D_full | 0.534±0.005 | 0.534±0.009 | 0.725±0.034 | 0.628±0.056 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.004 (0.005) | 1/3 | [-0.025, +0.027] |
| B_full − A | full-corpus pretraining | +0.007 (0.006) | 3/3 | [-0.060, +0.051] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.011 (0.008) | 3/3 | [-0.047, +0.046] |
| C − A | TAPT from P | +0.004 (0.009) | 2/3 | [-0.038, +0.063] |
| D_m20 − C | M20 pretraining before TAPT | -0.017 (0.005) | 0/3 | [-0.069, +0.021] |
| D_full − C | full pretraining before TAPT | -0.031 (0.002) | 0/3 | [-0.117, +0.053] |
| D_full − D_m20 | full vs M20 (after TAPT) | -0.015 (0.003) | 0/3 | [-0.063, +0.037] |
| D_m20 − B_m20 | TAPT from B_m20 | -0.008 (0.008) | 1/3 | [-0.052, +0.035] |
| D_full − B_full | TAPT from B_full | -0.034 (0.005) | 0/3 | [-0.061, +0.004] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 300 | TAPT 600 | TAPT 1200 | TAPT 2400 | selected |
|---|---|---|---|---|---|
| C | 0.586±0.001 | 0.581±0.005 | 0.580±0.004 | 0.566±0.006 | 0.566±0.006 |
| D_m20 | 0.550±0.001 | 0.556±0.004 | 0.552±0.007 | 0.549±0.008 | 0.549±0.008 |
| D_full | 0.520±0.003 | 0.513±0.003 | 0.523±0.002 | 0.534±0.005 | 0.534±0.005 |

### turning_chatter / full_finetune

| condition | test (selected) | test (last) | run-level acc | run-level macro-F1 |
|---|---|---|---|---|
| A | 0.619±0.010 | 0.619±0.012 | 0.843±0.034 | 0.802±0.028 |
| B_m20 | 0.598±0.008 | 0.603±0.018 | 0.843±0.034 | 0.782±0.045 |
| B_full | 0.596±0.036 | 0.602±0.015 | 0.804±0.034 | 0.750±0.060 |
| C | 0.569±0.054 | 0.594±0.013 | 0.824±0.102 | 0.749±0.148 |
| D_m20 | 0.617±0.031 | 0.612±0.018 | 0.804±0.034 | 0.738±0.058 |
| D_full | 0.613±0.004 | 0.594±0.007 | 0.824±0.000 | 0.771±0.014 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.021 (0.014) | 0/3 | [-0.043, +0.022] |
| B_full − A | full-corpus pretraining | -0.023 (0.044) | 1/3 | [-0.047, +0.003] |
| B_full − B_m20 | full vs M20 (no TAPT) | -0.003 (0.030) | 2/3 | [-0.050, +0.029] |
| C − A | TAPT from P | -0.050 (0.063) | 0/3 | [-0.103, +0.014] |
| D_m20 − C | M20 pretraining before TAPT | +0.048 (0.080) | 2/3 | [-0.006, +0.088] |
| D_full − C | full pretraining before TAPT | +0.043 (0.055) | 3/3 | [-0.015, +0.092] |
| D_full − D_m20 | full vs M20 (after TAPT) | -0.005 (0.033) | 1/3 | [-0.029, +0.019] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.019 (0.039) | 2/3 | [-0.039, +0.045] |
| D_full − B_full | TAPT from B_full | +0.017 (0.036) | 2/3 | [-0.016, +0.044] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 2400 | selected |
|---|---|---|
| C | 0.569±0.054 | 0.569±0.054 |
| D_m20 | 0.617±0.031 | 0.617±0.031 |
| D_full | 0.613±0.004 | 0.613±0.004 |

## base (seeds [42, 43, 44])

### samyang / linear_probe

| condition | test (selected) | test (last) |
|---|---|---|
| A | 6.579±0.103 | 6.692±0.015 |
| B_m20 | 6.711±0.187 | 6.876±0.015 |
| B_full | 6.671±0.123 | 6.703±0.001 |
| C | 6.540±0.063 | 7.022±0.039 |
| D_m20 | 6.812±0.056 | 6.907±0.032 |
| D_full | 6.469±0.017 | 6.519±0.044 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.132 (0.203) | 1/3 | [-0.520, +0.287] |
| B_full − A | full-corpus pretraining | -0.092 (0.203) | 2/3 | [-0.611, +0.251] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.040 (0.131) | 1/3 | [-0.318, +0.280] |
| C − A | TAPT from P | +0.039 (0.165) | 2/3 | [-0.388, +0.536] |
| D_m20 − C | M20 pretraining before TAPT | -0.272 (0.086) | 0/3 | [-0.973, +0.265] |
| D_full − C | full pretraining before TAPT | +0.071 (0.072) | 3/3 | [-0.455, +0.497] |
| D_full − D_m20 | full vs M20 (after TAPT) | +0.343 (0.072) | 3/3 | [-0.143, +0.844] |
| D_m20 − B_m20 | TAPT from B_m20 | -0.102 (0.132) | 0/3 | [-0.403, +0.059] |
| D_full − B_full | TAPT from B_full | +0.202 (0.139) | 3/3 | [-0.110, +0.506] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 300 | TAPT 600 | TAPT 1200 | TAPT 2400 | selected |
|---|---|---|---|---|---|
| C | 6.580±0.085 | 6.715±0.142 | 6.618±0.055 | 6.511±0.084 | 6.540±0.063 |
| D_m20 | 6.731±0.051 | 6.628±0.048 | 6.576±0.043 | 6.713±0.045 | 6.812±0.056 |
| D_full | 6.481±0.111 | 6.599±0.254 | 6.824±0.167 | 6.801±0.118 | 6.469±0.017 |

### samyang / full_finetune

| condition | test (selected) | test (last) |
|---|---|---|
| A | 6.118±0.101 | 6.111±0.120 |
| B_m20 | 6.373±0.164 | 6.267±0.108 |
| B_full | 6.305±0.265 | 6.256±0.276 |
| C | 6.490±0.172 | 6.450±0.189 |
| D_m20 | 6.338±0.046 | 6.188±0.102 |
| D_full | 6.231±0.321 | 6.188±0.367 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.255 (0.205) | 0/3 | [-0.575, -0.035] * |
| B_full − A | full-corpus pretraining | -0.187 (0.212) | 1/3 | [-0.569, +0.152] |
| B_full − B_m20 | full vs M20 (no TAPT) | +0.068 (0.203) | 2/3 | [-0.288, +0.521] |
| C − A | TAPT from P | -0.372 (0.170) | 0/3 | [-0.655, -0.163] * |
| D_m20 − C | M20 pretraining before TAPT | +0.151 (0.175) | 3/3 | [-0.093, +0.435] |
| D_full − C | full pretraining before TAPT | +0.258 (0.157) | 3/3 | [-0.233, +0.782] |
| D_full − D_m20 | full vs M20 (after TAPT) | +0.107 (0.331) | 2/3 | [-0.245, +0.475] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.034 (0.146) | 2/3 | [-0.148, +0.244] |
| D_full − B_full | TAPT from B_full | +0.074 (0.081) | 3/3 | [-0.101, +0.279] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 2400 | selected |
|---|---|---|
| C | 6.342±0.068 | 6.490±0.172 |
| D_m20 | 6.215±0.181 | 6.338±0.046 |
| D_full | 6.735±0.175 | 6.231±0.321 |

### turning_chatter / linear_probe

| condition | test (selected) | test (last) | run-level acc | run-level macro-F1 |
|---|---|---|---|---|
| A | 0.587±0.012 | 0.581±0.010 | 0.706±0.000 | 0.539±0.014 |
| B_m20 | 0.604±0.007 | 0.591±0.005 | 0.824±0.000 | 0.794±0.000 |
| B_full | 0.585±0.007 | 0.574±0.007 | 0.784±0.034 | 0.726±0.059 |
| C | 0.591±0.005 | 0.590±0.005 | 0.765±0.000 | 0.669±0.000 |
| D_m20 | 0.609±0.001 | 0.614±0.005 | 0.843±0.034 | 0.820±0.045 |
| D_full | 0.591±0.009 | 0.590±0.015 | 0.784±0.034 | 0.703±0.060 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | +0.018 (0.014) | 3/3 | [-0.019, +0.053] |
| B_full − A | full-corpus pretraining | -0.001 (0.017) | 1/3 | [-0.074, +0.026] |
| B_full − B_m20 | full vs M20 (no TAPT) | -0.019 (0.005) | 0/3 | [-0.079, +0.009] |
| C − A | TAPT from P | +0.005 (0.008) | 2/3 | [-0.041, +0.037] |
| D_m20 − C | M20 pretraining before TAPT | +0.017 (0.004) | 3/3 | [-0.016, +0.045] |
| D_full − C | full pretraining before TAPT | -0.001 (0.005) | 1/3 | [-0.059, +0.025] |
| D_full − D_m20 | full vs M20 (after TAPT) | -0.018 (0.008) | 0/3 | [-0.046, -0.001] * |
| D_m20 − B_m20 | TAPT from B_m20 | +0.004 (0.007) | 3/3 | [-0.039, +0.023] |
| D_full − B_full | TAPT from B_full | +0.005 (0.011) | 2/3 | [-0.030, +0.031] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 300 | TAPT 600 | TAPT 1200 | TAPT 2400 | selected |
|---|---|---|---|---|---|
| C | 0.617±0.009 | 0.606±0.007 | 0.591±0.008 | 0.591±0.005 | 0.591±0.005 |
| D_m20 | 0.600±0.015 | 0.603±0.012 | 0.607±0.002 | 0.609±0.001 | 0.609±0.001 |
| D_full | 0.584±0.007 | 0.583±0.006 | 0.593±0.007 | 0.591±0.009 | 0.591±0.009 |

### turning_chatter / full_finetune

| condition | test (selected) | test (last) | run-level acc | run-level macro-F1 |
|---|---|---|---|---|
| A | 0.603±0.023 | 0.602±0.045 | 0.824±0.000 | 0.776±0.017 |
| B_m20 | 0.602±0.025 | 0.641±0.017 | 0.843±0.034 | 0.807±0.064 |
| B_full | 0.587±0.032 | 0.591±0.015 | 0.824±0.000 | 0.776±0.017 |
| C | 0.583±0.080 | 0.628±0.005 | 0.804±0.090 | 0.737±0.144 |
| D_m20 | 0.610±0.014 | 0.619±0.028 | 0.784±0.068 | 0.717±0.068 |
| D_full | 0.552±0.081 | 0.606±0.018 | 0.784±0.090 | 0.686±0.134 |

| comparison | meaning | Δ mean (seed std) | seeds + | 95% CI (bootstrap) |
|---|---|---|---|---|
| B_m20 − A | M20 pretraining | -0.001 (0.003) | 1/3 | [-0.032, +0.034] |
| B_full − A | full-corpus pretraining | -0.017 (0.018) | 0/3 | [-0.053, +0.015] |
| B_full − B_m20 | full vs M20 (no TAPT) | -0.016 (0.015) | 0/3 | [-0.068, +0.021] |
| C − A | TAPT from P | -0.020 (0.066) | 2/3 | [-0.072, +0.032] |
| D_m20 − C | M20 pretraining before TAPT | +0.027 (0.067) | 1/3 | [-0.036, +0.089] |
| D_full − C | full pretraining before TAPT | -0.031 (0.012) | 0/3 | [-0.089, +0.014] |
| D_full − D_m20 | full vs M20 (after TAPT) | -0.058 (0.068) | 0/3 | [-0.160, +0.040] |
| D_m20 − B_m20 | TAPT from B_m20 | +0.008 (0.017) | 2/3 | [-0.037, +0.039] |
| D_full − B_full | TAPT from B_full | -0.035 (0.085) | 1/3 | [-0.107, +0.050] |

TAPT checkpoint → test (mean±std over seeds):

| start | TAPT 2400 | selected |
|---|---|---|
| C | 0.583±0.080 | 0.583±0.080 |
| D_m20 | 0.610±0.014 | 0.610±0.014 |
| D_full | 0.552±0.081 | 0.552±0.081 |

`*` = 95% CI excludes 0. The CI covers test-sample uncertainty of the seed-averaged effect; seed-to-seed variation is shown separately (seed std, sign count). B_full differs from B_m20 in corpus size, composition and number of updates.