# Paper tables — final pretraining corpus v3 (`final_retrain_v3`, loader v6)

Corpus of the v3 retraining (kamp_awesome_final_v3_nomax_*): one loader and one rule set for every source (Awesome, KAMP, additional public datasets). The numbers equal `final_retrain_v3/expected_corpus.json`, which the v3 preflight checks dataset by dataset before training. Unchanged datasets carry the audited records of the trained run (bit-exact vs its cache); changed datasets were rebuilt with the v3 loader. Dataset = one top-level folder; counts are univariate windows of 512 steps.

## Table A. Final corpus summary (main text)

| Collection route | Datasets with ≥1 training window | Training windows | Validation windows | Validation ratio | Share of training windows |
|---|---:|---:|---:|---:|---:|
| Awesome | 49 | 10,485,732 | 616,484 | 5.55% | 86.9% |
| KAMP | 14 | 306,651 | 24,223 | 7.32% | 2.5% |
| Additional public datasets | 2 | 1,270,949 | 110,216 | 7.98% | 10.5% |
| **Total** | **65** | **12,063,332** | **750,923** | **5.86%** | 100% |

| Quantity | Value |
|---|---|
| Window length / stride | 512 / 512 (non-overlapping) |
| Cap on windows per dataset | none (`--max_windows_per_domain -1`) |
| Largest single dataset | NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery) — 2,548,627 (21.1%) |
| Top-5 / top-10 / top-15 datasets | 64.1% / 87.6% / 94.7% |
| Left-padded training windows | 115,885 (0.96%); validation 0 |
| Passes over training windows | 2 epochs × 5,890 steps × 2,048 = 24,125,440 samples drawn (612 windows left out per epoch by `drop_last`) |
| Unique training windows | 12,063,332 |
| Datasets allowed by configuration but contributing 0 windows | 14 (Appendix Table D) |

## Table B. Per-dataset contribution (appendix)

Channels = cleaned channels per contributing segment (range over segments). Segments = entity/run/flight/batch units after splitting (one file when no split rule).

Ch. range: S = files of the dataset have different column sets (schema); C = same columns, but per-segment cleaning (all-NaN, ≥ 30% missing, constant / binary columns) removes different columns in different segments. Details: `overlap/channel_range_reasons.csv`.

| # | Dataset | Folder / ID | Route | Files | Segments | Channels | Ch. range | Train | Val | Train share | Padded train | KSIC (workbook) |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | N-CMAPSS (NASA Turbofan Engine Degradation Simulation-2) | `NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery)` | Awesome | 27 | 13,605 | 4–14 | S | 2,548,627 | 145,120 | 21.13% |  | C31 기타 운송장비* |
| 2 | IMS Bearings (NASA) | `NASA_4_Bearings` | Awesome | 3 | 3 | 4–8 | S | 1,822,024 | 37,176 | 15.10% |  | C29 기타 기계/장비 |
| 3 | GREEND | `GREEND` | Awesome | 2,636 | 2,636 | 1–9 | S+C | 1,167,762 | 42,248 | 9.68% |  | C28 전기장비 |
| 4 | XJTU-SY Bearing | `XJTU-SY Bearing Datasets` | Awesome | 9,216 | 9,216 | 2 |  | 1,161,216 | 18,432 | 9.63% |  | C29 기타 기계/장비 |
| 5 | Bosch CNC Machining | `Bosch CNC Machining` | Additional public datasets | 44 | 1,702 | 3 |  | 1,027,986 | 18,207 | 8.52% |  | C29 기타 기계/장비* |
| 6 | NASA HIRF Battery | `NASA_15_High-Intensity Radiated Field (HIRF) Battery` | Awesome | 53 | 53 | 17 |  | 863,192 | 17,153 | 7.16% |  | C31 기타 운송장비 |
| 7 | 3W | `3W` | Awesome | 2,228 | 2,228 | 1–11 | C | 834,388 | 17,576 | 6.92% |  | C19 석유 제품 |
| 8 | Oscillation Detection Artificial Dataset (ODADS) | `Oscillation detection artificial dataset` | Awesome | 2 | 110,236 | 1 |  | 459,641 | 93,968 | 3.81% |  | C29 기타 기계/장비 |
| 9 | Gearbox Fault Detection (PHM 2009) | `Gearbox Fault Detection` | Awesome | 560 | 560 | 3 |  | 428,280 | 8,394 | 3.55% |  | C29 기타 기계/장비 |
| 10 | Gas sensor array under dynamic gas mixtures | `Gas sensor array under dynamic gas mixtures` | Awesome | 2 | 2 | 16 |  | 256,848 | 5,232 | 2.13% |  | C27 정밀/광학기기 |
| 11 | PHM 2018 Ion Mill Etching | `PHM2018 Ion Mill Etching` | Additional public datasets | 20 | 19,266 | 2–13 | C | 242,963 | 92,009 | 2.01% |  | C26 전자/통신장비* |
| 12 | IndPenSim | `IndPenSim – Industrial Penicillin Fermentation Simulator Dataset` | Awesome | 1 | 100 | 2220 |  | 222,000 | 199,704 | 1.84% |  | C21 의약품 |
| 13 | Gas sensor array temperature modulation | `Gas sensor array temperature modulation` | Awesome | 13 | 13 | 18 |  | 132,039 | 2,570 | 1.09% |  | C27 정밀/광학기기 |
| 14 | KAMP-10 열처리 예지보전 AI 데이터셋 | `KAMP/10_열처리 예지보전 AI 데이터셋` | KAMP | 1 | 1 | 24 |  | 130,532 | 2,645 | 1.08% |  | C25 금속가공 |
| 15 | KAMP-9 전자부품(배터리팩) 품질보증 AI 데이터셋 | `KAMP/9_전자부품(배터리팩) 품질보증 AI 데이터셋` | KAMP | 109 | 109 | 18–227 | C | 122,006 | 20,159 | 1.01% |  | C28 전기장비 |
| 16 | ManyWells | `ManyWells` | Awesome | 3 | 6,000 | 17–21 | S+C | 115,885 | 0 | 0.96% | 115,885 | C19 석유 제품 |
| 17 | Panasonic 18650PF Li-ion Battery | `Panasonic 18650PF Li-ion Battery Data` | Awesome | 76 | 76 | 2–7 | C | 87,952 | 1,628 | 0.73% |  | C28 전기장비 |
| 18 | Plastic Extrusion Defects | `Plastic Extrusion Defects` | Awesome | 1 | 1 | 264 |  | 85,345 | 1,580 | 0.71% |  | C22 고무/플라스틱 |
| 19 | Electricity Load Diagrams 2011-2014 | `Electricity Load Diagrams 2011-2014` | Awesome | 1 | 1 | 370 |  | 79,848 | 1,516 | 0.66% |  | C28 전기장비 |
| 20 | NASA Battery (aging) | `NASA_5_Batteries` | Awesome | 34 | 3,001 | 3–6 | S+C | 44,204 | 13,426 | 0.37% |  | C28 전기장비 |
| 21 | KAMP-1 사출성형기 AI 데이터셋 | `KAMP/1_사출성형기AI데이터셋` | KAMP | 1 | 12 | 26–27 | C | 34,453 | 659 | 0.29% |  | C22 고무/플라스틱 |
| 22 | Quality Prediction in a Mining Process | `Quality Prediction in a Mining Process` | Awesome | 1 | 1 | 23 |  | 31,354 | 623 | 0.26% |  | C20 화학제품 |
| 23 | GIMSCOP SISO control loops | `Control loop datasets` | Awesome | 92 | 92 | 1–4 | C | 25,544 | 542 | 0.21% |  | C29 기타 기계/장비 |
| 24 | Individual Household Electric Power Consumption | `Individual Household Electric Power Consumption` | Awesome | 1 | 1 | 7 |  | 25,217 | 475 | 0.21% |  | C28 전기장비* |
| 25 | Pump sensor data | `Pump sensor data` | Awesome | 1 | 1 | 50 |  | 20,842 | 398 | 0.17% |  | C29 기타 기계/장비 |
| 26 | Robot Arm Position Accuracy Degradation | `Degradation Measurement of Robot Arm Position Accuracy` | Awesome | 18 | 18 | 70–72 | C | 19,111 | 1,279 | 0.16% |  | C29 기타 기계/장비 |
| 27 | NASA Milling | `NASA_3_Milling` | Awesome | 1 | 996 | 1 |  | 15,658 | 996 | 0.13% |  | C29 기타 기계/장비 |
| 28 | One Year Industrial Component Degradation | `One Year Industrial Component Degradation` | Awesome | 519 | 519 | 7–8 | C | 10,998 | 3,666 | 0.09% |  | C10 식료품 |
| 29 | KAMP-13 기계부품 품질보증 AI 데이터셋 | `KAMP/13_기계부품 품질보증 AI 데이터셋` | KAMP | 1 | 1 | 10 |  | 10,265 | 319 | 0.09% |  | C25 금속가공 |
| 30 | Production Plant Data for Condition Monitoring | `Production Plant Data for Condition Monitoring` | Awesome | 10 | 10 | 23–25 | C | 9,980 | 248 | 0.08% |  | C29 기타 기계/장비 |
| 31 | KAMP-2 용해탱크 AI 데이터셋 | `KAMP/2_용해탱크AI데이터셋` | KAMP | 1 | 1 | 3 |  | 4,797 | 96 | 0.04% |  | C10 식료품 |
| 32 | NASA IGBT Accelerated Aging | `NASA_8_Insulated-Gate Bipolar Transistor (IGBT) Accelerated Aging` | Awesome | 6 | 6 | 1 |  | 3,468 | 66 | 0.03% |  | C26 전자/통신장비 |
| 33 | SACAC industrial PID data | `SACAC` | Awesome | 55 | 55 | 1–72 | S+C | 2,247 | 204 | 0.02% |  | C29 기타 기계/장비 |
| 34 | Multi-stage continuous-flow manufacturing process | `Multi-stage continuous-flow manufacturing process` | Awesome | 1 | 1 | 81 |  | 1,873 | 81 | 0.02% |  | C29 기타 기계/장비 |
| 35 | KAMP-11 전자부품(배터리팩) 예지보전 AI 데이터셋 | `KAMP/11_전자부품(배터리팩) 예지보전 AI 데이터셋` | KAMP | 4 | 4 | 4–5 | C | 1,320 | 37 | 0.01% |  | C28 전기장비 |
| 36 | CNC Mill Tool Wear | `CNC Mill Tool Wear` | Awesome | 17 | 17 | 40–41 | C | 1,188 | 471 | 0.01% |  | C29 기타 기계/장비 |
| 37 | NASA Fatigue Crack Growth in Aluminum Lap Joint | `NASA_18_Fatigue Crack Growth in Aluminum Lap Joint` | Awesome | 95 | 95 | 1–2 | S | 1,166 | 189 | 0.01% |  | C25 금속가공 |
| 38 | KAMP-12 화장품 품질보증 AI 데이터셋 | `KAMP/12_화장품 품질보증 AI 데이터셋` | KAMP | 1 | 1 | 11 |  | 1,054 | 20 | 0.01% |  | C20 화학제품 |
| 39 | Intelligent Manufacturing Dataset | `Intelligent Manufacturing Dataset` | Awesome | 1 | 50 | 8 |  | 888 | 400 | 0.01% |  | C26 전자/통신장비 |
| 40 | NASA Algae Raceway | `NASA_1_Algae Raceway` | Awesome | 1 | 1 | 1 |  | 888 | 18 | 0.01% |  | C10 식료품 |
| 41 | Solar Power Generation | `Solar Power Generation Data` | Awesome | 4 | 46 | 3–4 | S | 878 | 182 | 0.01% |  | C28 전기장비 |
| 42 | SECOM | `SECOM` | Awesome | 1 | 1 | 436 |  | 872 | 436 | 0.01% |  | C26 전자/통신장비 |
| 43 | KAMP-3 살균기 AI 데이터셋 | `KAMP/3_살균기AI데이터셋` | KAMP | 1 | 1 | 2 |  | 806 | 16 | 0.01% |  | C10 식료품 |
| 44 | Renewable power plants | `Renewable power plants` | Awesome | 1 | 1 | 38 |  | 777 | 37 | 0.01% |  | C28 전기장비 |
| 45 | Smart Manufacturing IoT-Cloud Monitoring | `Smart Manufacturing IoT-Cloud Monitoring Dataset` | Awesome | 1 | 50 | 6–7 | C | 692 | 311 | 0.01% |  | C29 기타 기계/장비 |
| 46 | Genesis Pick-and-Place Demonstrator | `Genesis Pick-and-Place Demonstrator Dataset` | Awesome | 5 | 5 | 5–8 | S | 608 | 34 | 0.01% |  | C29 기타 기계/장비 |
| 47 | KAMP-14 소성가공 품질보증 AI 데이터셋 | `KAMP/14_소성가공 품질보증 AI 데이터셋` | KAMP | 1 | 1 | 17 |  | 517 | 17 | 0.00% |  | C25 금속가공 |
| 48 | Beijing PM2.5 | `Beijing PM2.5 Data` | Awesome | 1 | 1 | 7 |  | 485 | 17 | 0.00% |  | C27 정밀/광학기기* |
| 49 | Steel Industry Energy Consumption | `Steel Industry datasets` | Awesome | 1 | 1 | 7 |  | 469 | 7 | 0.00% |  | C24 1차 금속 |
| 50 | Wind Turbine SCADA | `Wind Turbine Scada Dataset` | Awesome | 1 | 1 | 4 |  | 388 | 4 | 0.00% |  | C28 전기장비 |
| 51 | Versatile Production System | `Versatile Production System` | Awesome | 3 | 3 | 1–13 | S | 281 | 17 | 0.00% |  | C29 기타 기계/장비 |
| 52 | KAMP-16 표면처리 자원 최적화 AI 데이터셋 | `KAMP/16_표면처리 자원최적화 AI 데이터셋` | KAMP | 1 | 1 | 6 |  | 276 | 6 | 0.00% |  | C25 금속가공 |
| 53 | KAMP-15 소성가공 자원최적화 AI 데이터셋 | `KAMP/15_소성가공 자원최적화 AI 데이터셋` | KAMP | 6 | 6 | 1 |  | 262 | 6 | 0.00% |  | C25 금속가공 |
| 54 | Air Quality | `Air Quality` | Awesome | 1 | 1 | 13 |  | 206 | 13 | 0.00% |  | C27 정밀/광학기기* |
| 55 | Business and Industry Reports | `Business and Industry Reports` | Awesome | 1 | 168 | 1 |  | 168 | 2 | 0.00% |  | C29 기타 기계/장비† |
| 56 | KAMP-6 자원 최적화 AI 데이터셋 | `KAMP/6_자원최적화AI데이터셋` | KAMP | 1 | 1 | 12 |  | 132 | 12 | 0.00% |  | C29 기타 기계/장비 |
| 57 | KAMP-8 품질 이상탐지,진단(도금욕) AI 데이터셋 | `KAMP/8_품질 이상탐지 진단(도금욕) AI 데이터셋` | KAMP | 33 | 33 | 4 |  | 132 | 132 | 0.00% |  | C25 금속가공 |
| 58 | KAMP-7 품질 이상탐지,진단(전해탈지) AI 데이터셋 | `KAMP/7_품질 이상탐지 진단(전해탈지) AI 데이터셋` | KAMP | 33 | 33 | 3 |  | 99 | 99 | 0.00% |  | C25 금속가공 |
| 59 | SML2010 | `sml2010` | Awesome | 2 | 2 | 18 |  | 88 | 36 | 0.00% |  | C28 전기장비* |
| 60 | C-MAPSS (NASA turbofan run-to-failure simulation) | `CMAPSS Jet Engine Simulated Data` | Awesome | 2 | 2 | 18–21 | C | 39 | 0 | 0.00% |  | C31 기타 운송장비* |
| 61 | Real-Time IoT-Driven Production System | `Real-Time IoT-Driven Production System Dataset` | Awesome | 1 | 4 | 9 |  | 36 | 0 | 0.00% |  | C29 기타 기계/장비 |
| 62 | Oil well | `Oil well` | Awesome | 1 | 1 | 8 |  | 32 | 8 | 0.00% |  | C19 석유 제품 |
| 63 | IoT-Integrated Predictive Maintenance | `IoT-Integrated Predictive Maintenance Dataset` | Awesome | 1 | 3 | 7 |  | 21 | 0 | 0.00% |  | C29 기타 기계/장비 |
| 64 | Brent Oil Prices | `Brent Oil Prices` | Awesome | 1 | 1 | 1 |  | 16 | 1 | 0.00% |  | C19 석유 제품* |
| 65 | Industrial IoT Fault Detection | `Industrial IoT Fault Detection Dataset` | Awesome | 1 | 1 | 3 |  | 3 | 0 | 0.00% |  | C29 기타 기계/장비 |

Notes: (a) C-MAPSS = the `CMAPSS Jet Engine Simulated Data` copy (2 engines ≥ 512 cycles). (b) 12,256,461 of 12,814,255 training + validation windows are distinct by content (identical windows are mostly constant or two-valued stretches and repeated flight-condition traces in N-CMAPSS).

## Table G. Sources of the contributing datasets (appendix)

Official title, DOI and URL as given by the original provider (checked against the local files; `evidence/source_check/source_verification.csv`). Kaggle re-uploads are cited through their original source.

| Dataset | Official title (provider) | DOI | URL | Match |
|---|---|---|---|---|
| N-CMAPSS (NASA Turbofan Engine Degradation Simulation-2) | Turbofan Engine Degradation Simulation-2 (NASA PCoE data set #17); citation title "Aircraft Engine Run-to-Failure Dataset under real flight conditions" |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| IMS Bearings (NASA) | Bearings (NASA PCoE data set #4); citation title "Bearing Data Set" (IMS, University of Cincinnati) |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| GREEND | GREEND - An energy dataset of households in Austria and Italy |  | https://sourceforge.net/projects/greend/files/ | confirmed |
| XJTU-SY Bearing | XJTU-SY Bearing Datasets (XJTU-SY滚动轴承加速寿命实验数据集) |  | https://biaowang.tech/xjtu-sy-bearing-datasets/ | confirmed |
| Bosch CNC Machining | CNC Machining Data (boschresearch/CNC_Machining: "data set for process monitoring on CNC machines") | 10.1016/j.procir.2022.04.022 (paper) | https://github.com/boschresearch/CNC_Machining | confirmed |
| NASA HIRF Battery | High-Intensity Radiated Field (HIRF) Battery (NASA PCoE data set #15); citation title "HIRF Battery Data Set" |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| 3W | 3W Dataset (Petrobras 3W Project) | 10.1038/s41597-026-07225-z (v2.x paper); 10.1016/j.petrol.2019.106223 (v1.x paper) | https://github.com/petrobras/3W | confirmed |
| Oscillation Detection Artificial Dataset (ODADS) | Oscillation detection artificial dataset (ODADS) |  | https://www.ufrgs.br/gimscop/repository/sisoviewer/datasets/ | confirmed |
| Gearbox Fault Detection (PHM 2009) | Gearbox Fault Detection Dataset, PHM Data Challenge 2009 |  | https://c3.ndc.nasa.gov/dashlink/resources/997/ | confirmed |
| Gas sensor array under dynamic gas mixtures | Gas sensor array under dynamic gas mixtures | 10.24432/C5WP4C | https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures | confirmed |
| PHM 2018 Ion Mill Etching | PHM Data Challenge 2018 (ion mill etching tool fault prediction; PHM Society 2018 Conference) |  | https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2018-b/phm-data-challenge-6/ | confirmed |
| IndPenSim | Data for: Modern day monitoring and control challenges outlined on an industrial-scale benchmark fermentation process | 10.17632/pdnjz7zz5x.2 | https://data.mendeley.com/datasets/pdnjz7zz5x/2 | confirmed |
| Gas sensor array temperature modulation | Gas sensor array temperature modulation | 10.24432/C5S302 | https://archive.ics.uci.edu/dataset/487/gas+sensor+array+temperature+modulation | confirmed |
| KAMP-10 열처리 예지보전 AI 데이터셋 | 열처리 예지보전 AI 데이터셋 (열처리 설비 예지보전을 위한 열처리 공정 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=43 | confirmed |
| KAMP-9 전자부품(배터리팩) 품질보증 AI 데이터셋 | 전자부품(배터리팩) 품질보증 AI 데이터셋 (전기차용 배터리팩 품질 향상을 위한 배터리팩 충·방전 시험기 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=58 | confirmed |
| ManyWells | ManyWells: simulation of multiphase flow in thousands of wells (ManyWells datasets) | 10.1016/j.geoen.2025.214226 (paper) | https://huggingface.co/datasets/solution-seeker-as/manywells | confirmed |
| Panasonic 18650PF Li-ion Battery | Panasonic 18650PF Li-ion Battery Data | 10.17632/wykht8y7tg.1 | https://data.mendeley.com/datasets/wykht8y7tg/1 | confirmed |
| Plastic Extrusion Defects | Find a defect in the production (Kaggle; subtitle: Description of the extrusion process and the main problems) |  | https://www.kaggle.com/datasets/podsyp/find-a-defect-in-the-production-extrusion-line | confirmed |
| Electricity Load Diagrams 2011-2014 | ElectricityLoadDiagrams20112014 | 10.24432/C58C86 | https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 | confirmed |
| NASA Battery (aging) | Batteries (NASA PCoE data set #5); citation title "Battery Data Set" |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| KAMP-1 사출성형기 AI 데이터셋 | 사출성형기 AI 데이터셋 (사출 성형 최적 조건 분석을 위한 사출성형기 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=4 | confirmed |
| Quality Prediction in a Mining Process | Quality Prediction in a Mining Process |  | https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process | confirmed |
| GIMSCOP SISO control loops | Industrial datasets SISO-RAW / SISO-SEL / SISO-SAMP (GIMSCOP/UFRGS SISO Viewer datasets) | 10.1016/j.compchemeng.2020.107198 (paper, as cited by SISO Viewer) | https://www.ufrgs.br/gimscop/repository/sisoviewer/datasets/ | confirmed |
| Individual Household Electric Power Consumption | Individual Household Electric Power Consumption | 10.24432/C58K54 | https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption | confirmed |
| Pump sensor data | pump_sensor_data (subtitle: Pump sensor data for predictive maintenance) |  | https://www.kaggle.com/datasets/nphantawee/pump-sensor-data | confirmed |
| Robot Arm Position Accuracy Degradation | Degradation Measurement of Robot Arm Position Accuracy | 10.18434/M31962 | https://doi.org/10.18434/M31962 | confirmed |
| NASA Milling | Milling (NASA PCoE data set #3); citation title "Milling Data Set" |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| One Year Industrial Component Degradation | One Year Industrial Component Degradation |  | https://www.kaggle.com/datasets/inIT-OWL/one-year-industrial-component-degradation | confirmed |
| KAMP-13 기계부품 품질보증 AI 데이터셋 | 기계부품 품질보증 AI 데이터셋 (냉간단조 설비의 품질을 예측하기 위한 냉간단조기 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=59 | confirmed |
| Production Plant Data for Condition Monitoring | Production Plant Data for Condition Monitoring |  | https://www.kaggle.com/datasets/inIT-OWL/production-plant-data-for-condition-monitoring | confirmed |
| KAMP-2 용해탱크 AI 데이터셋 | 용해탱크 AI 데이터셋 (식품 가공 공정에서의 품질 예측을 위한 원재료 공급설비(용해탱크) 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=8 | confirmed |
| NASA IGBT Accelerated Aging | Insulated-Gate Bipolar Transistor (IGBT) Accelerated Aging (NASA PCoE data set #8); citation title "IGBT Accelerated Aging Data Set" |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| SACAC industrial PID data | SACAC Data Repositories (industrial PID control-loop data repository, South African Council for Automation and Control) | 10.1016/j.ifacol.2018.06.173 (repository paper) | https://sacac.org.za/resources/ | confirmed |
| Multi-stage continuous-flow manufacturing process | Multi-stage continuous-flow manufacturing process |  | https://www.kaggle.com/datasets/supergus/multistage-continuousflow-manufacturing-process | confirmed |
| KAMP-11 전자부품(배터리팩) 예지보전 AI 데이터셋 | 전자부품(배터리팩) 예지보전 AI 데이터셋 (전기차용 배터리모듈 용접 불량 분석을 위한 레이저 용접기 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=57 | confirmed |
| CNC Mill Tool Wear | CNC Mill Tool Wear |  | https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill | confirmed |
| NASA Fatigue Crack Growth in Aluminum Lap Joint | Fatigue Crack Growth in Aluminum Lap Joint (NASA PCoE data set #18; PHM 2019 Data Challenge data) |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| KAMP-12 화장품 품질보증 AI 데이터셋 | 화장품 품질보증 AI 데이터셋 (최적 공정조건 도출을 위한 혼합탱크 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=42 | confirmed |
| Intelligent Manufacturing Dataset | Intelligent Manufacturing Dataset |  | https://www.kaggle.com/datasets/ziya07/intelligent-manufacturing-dataset | confirmed |
| NASA Algae Raceway | Algae Raceway (NASA PCoE data set #1); citation title "Algae Raceway Data Set" |  | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ | confirmed |
| Solar Power Generation | Solar Power Generation Data |  | https://www.kaggle.com/datasets/anikannal/solar-power-generation-data | confirmed |
| SECOM | SECOM | 10.24432/C54305 | https://archive.ics.uci.edu/dataset/179/secom | confirmed |
| KAMP-3 살균기 AI 데이터셋 | 살균기 AI 데이터셋 (식품 살균 공정에서의 품질 예측을 위한 살균기 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=10 | confirmed |
| Renewable power plants | Data Package Renewable power plants (Open Power System Data) | 10.25832/renewable_power_plants/2020-08-25 | https://data.open-power-system-data.org/renewable_power_plants/2020-08-25 | confirmed |
| Smart Manufacturing IoT-Cloud Monitoring | Smart Manufacturing IoT-Cloud Monitoring Dataset |  | https://www.kaggle.com/datasets/ziya07/smart-manufacturing-iot-cloud-monitoring-dataset | confirmed |
| Genesis Pick-and-Place Demonstrator | Genesis demonstrator data for machine learning |  | https://www.kaggle.com/datasets/inIT-OWL/genesis-demonstrator-data-for-machine-learning | confirmed |
| KAMP-14 소성가공 품질보증 AI 데이터셋 | 소성가공 품질보증 AI 데이터셋 (압출성형 품질보증 분석을 위한 압출성형기 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=49 | confirmed |
| Beijing PM2.5 | Beijing PM2.5 | 10.24432/C5JS49 | https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data | confirmed |
| Steel Industry Energy Consumption | Steel Industry datasets (Kaggle; subtitle: Analyzing Energy Consumption and Environmental Impact in the Steel Industry) |  | https://www.kaggle.com/datasets/ayushparwal2026/steel-industry-datasets | confirmed |
| Wind Turbine SCADA | Wind Turbine Scada Dataset (subtitle: 2018 Scada Data of a Wind Turbine in Turkey) |  | https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset | confirmed |
| Versatile Production System | Versatile Production System |  | https://www.kaggle.com/datasets/inIT-OWL/versatileproductionsystem | confirmed |
| KAMP-16 표면처리 자원 최적화 AI 데이터셋 | 표면처리 자원 최적화 AI 데이터셋 (최적 투입 인원 도출을 위한 공정, 유통 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=41 | confirmed |
| KAMP-15 소성가공 자원최적화 AI 데이터셋 | 소성가공 자원최적화 AI 데이터셋 (생산 부품에 따라 변동되는 에너지 소모량 예측을 위한 전류 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=46 | confirmed |
| Air Quality | Air Quality | 10.24432/C59K5F | https://archive.ics.uci.edu/dataset/360/air+quality | confirmed |
| Business and Industry Reports | Business and Industry Reports (subtitle: 7,000 economics time series for 1956-2017) |  | https://www.kaggle.com/datasets/census/business-and-industry-reports | confirmed |
| KAMP-6 자원 최적화 AI 데이터셋 | 자원 최적화 AI 데이터셋 (에너지(전력) 사용량 예측을 위한 생산 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=27 | confirmed |
| KAMP-8 품질 이상탐지,진단(도금욕) AI 데이터셋 | 품질 이상탐지,진단(도금욕) AI 데이터셋 (도금 공정에서의 품질 예측을 위한 도금 공정 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=21 | confirmed |
| KAMP-7 품질 이상탐지,진단(전해탈지) AI 데이터셋 | 품질 이상탐지,진단(전해탈지) AI 데이터셋 (품질 예측을 위한 전해탈지 공정 데이터) |  | https://www.kamp-ai.kr/aidataDetail?DATASET_SEQ=20 | confirmed |
| SML2010 | SML2010 | 10.24432/C5RS3S | https://archive.ics.uci.edu/dataset/274/sml2010 | confirmed |
| C-MAPSS (NASA turbofan run-to-failure simulation) | CMAPSS Jet Engine Simulated Data |  | https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data | confirmed |
| Real-Time IoT-Driven Production System | Real-Time IoT-Driven Production System Dataset |  | https://www.kaggle.com/datasets/programmer3/real-time-iot-driven-production-system-dataset | confirmed |
| Oil well | Oil well (subtitle: Oil well operation parameters (2013-2021)) |  | https://www.kaggle.com/datasets/ruslanzalevskikh/oil-well | confirmed |
| IoT-Integrated Predictive Maintenance | IoT-Integrated Predictive Maintenance Dataset |  | https://www.kaggle.com/datasets/ziya07/iot-integrated-predictive-maintenance-dataset | confirmed |
| Brent Oil Prices | Brent Oil Prices (Kaggle; from U.S. EIA "Europe Brent Spot Price FOB (Dollars per Barrel)") |  | https://www.kaggle.com/datasets/mabusalah/brent-oil-prices | confirmed |
| Industrial IoT Fault Detection | Industrial IoT Fault Detection Dataset |  | https://www.kaggle.com/datasets/ziya07/industrial-iot-fault-detection-dataset | confirmed |

## Table C. Held-out and excluded datasets (appendix)

| Folder / ID | Route | Decision | Reason class | Detail | Duplicate / relation |
|---|---|---|---|---|---|
| AI4I 2020 Predictive Maintenance Dataset | Awesome | excluded | D:tabular | machine snapshots (yaml skip comment 2026-04-06) |  |
| APS Failure at Scania Trucks | Awesome | excluded | D:tabular | rows are trucks |  |
| AssetOpsBench | Awesome | excluded | D:no_usable_channel | yaml: D: tabular — <1 usable channel |  |
| Athabasca Oil Sands Dataset (McMurray Formation) | Awesome | excluded | D:tabular | row axis is depth (spatial-depth geological database) |  |
| Bosch Production Line Performance | Awesome | excluded | D:tabular | rows are parts (per-station measurements) | not a duplicate of Bosch CNC Machining |
| CFRP Automatic Fiber Placement | Additional public datasets | excluded | boundary_unverified | yaml: anomaly-benchmark export (X/y npz) ~5k windows; boundaries unverified |  |
| Combined Cycle Power Plant | Awesome | excluded | D:tabular | independent operating points |  |
| Condition Based Maintenance of Naval Propulsion Plants | Awesome | excluded | D:tabular | steady-state simulations |  |
| Data-driven prediction of battery cycle life before capacity degradation | Awesome | excluded | D:format | parquet files are 594 unidentified arrays (about 0.06% of the 1.04 M referenced arrays) of the .mat HDF5 #refs# group; values and order match the source but cell, cycle and variable are unknown and time axes are mixed in; excluded until re-extracted |  |
| Detecting Anomalies in Wafer Manufacturing | Awesome | excluded | D:tabular | per-wafer feature vectors |  |
| Diesel Engine Faults Features | Awesome | excluded | D:tabular | extracted FFT features |  |
| Electrical Grid Stability Simulated Data | Awesome | excluded | D:tabular | independent scenarios |  |
| Gas Sensor Array Drift at Different Concentrations | Awesome | excluded | D:tabular | yaml: D: tabular — extracted feature table; not in DOWNSTREAM_TASKS.md | distinct from 'Gas sensor array under dynamic gas mixtures' and 'Gas sensor array temperature modulation' (both used) |
| Green House Gas Produce by Different Industry | Awesome | excluded | D:format | 13 yearly columns << seq_len |  |
| Industrial IoT Dataset (Synthetic) | Awesome | excluded | D:tabular | yaml: rows are distinct machines with no time order (2026-10-16 audit) |  |
| Maintenance Action Recommendation | Awesome | excluded | D:tabular | event-log classification |  |
| Manufacturing cost | Awesome | excluded | D:tabular | cost-quantity relationship |  |
| NASA_12_Capacitor Electrical Stress | Awesome | excluded | D:format | time axis is column-direction |  |
| Siemens Four-Tank Batch | Additional public datasets | excluded | boundary_unverified | yaml: anomaly-benchmark export (X/y npz) with anonymised channels and no batch-boundary column |  |
| Superconductivity | Additional public datasets | excluded | D:tabular | yaml: tabular materials data (features -> critical_temp) |  |
| Appliances Energy Prediction | Awesome | held_out | holdout_benchmark | downstream forecasting task 5 |  |
| BATADAL Water SCADA Cyber-Attack Dataset | Awesome | held_out | holdout_benchmark | downstream anomaly-detection task 10 |  |
| Coal-Fired Boiler Zhejiang | Awesome | held_out | holdout_benchmark | downstream forecasting task 7 |  |
| Condition monitoring of hydraulic systems | Awesome | held_out | holdout_benchmark | downstream classification task 3 (skip added 2026-09-22) |  |
| High Storage System Anomaly Detection | Awesome | held_out | holdout_benchmark | downstream anomaly-detection task 9 |  |
| Plant Fault Detection | Awesome | held_out | holdout_benchmark | downstream anomaly-detection task 11 |  |
| Power Consumption of Tetouan City | Awesome | held_out | holdout_benchmark | downstream forecasting task 6 |  |
| Tennessee Eastman Process Simulation Dataset | Awesome | held_out | holdout_benchmark | downstream classification task 1 | TE family member (with the Additional TE entry); same file names as downstream_task/classification/TEP/data |
| Turning Dataset for Chatter Diagnosis | Awesome | held_out | holdout_benchmark | downstream classification task 2 |  |

## Table D. Allowed by configuration, 0 windows after the final split (appendix)

| Folder / ID | Route | Reason (from rebuild records) |
|---|---|---|
| 3D Printer | Awesome | 1 file(s) read; 1 segment(s) after split, all shorter than 512 rows (max 50); no pad_short rule |
| Chemical Production India 2013 to 2020 | Awesome | 1 file(s) read; 1 segment(s) after split, all shorter than 512 rows (max 92); no pad_short rule |
| ECO dataset | Awesome | 2 file(s) read; no usable numeric column after cleaning |
| KAMP/4_장비이상조기탐지AI데이터셋 | KAMP | nan |
| KAMP/5_공정운영최적화AI데이터셋 | KAMP | nan |
| Manufacturing Defects | Awesome | 1 file(s) read; 1 segment(s) after split, all shorter than 512 rows (max 320); no pad_short rule |
| NASA_14_Capacitor Electrical Stress-2 | Awesome | 3 file(s) read; 3 segment(s) after split, all shorter than 512 rows (max 11); no pad_short rule |
| NASA_9_Trebuchet | Awesome | 32 file(s) read; 58 segment(s) after split, all shorter than 512 rows (max 55); no pad_short rule |
| OECD Data - Crude Oil Production | Awesome | 1 file(s) read; 82 segment(s) after split, all shorter than 512 rows (max 58); no pad_short rule |
| Oil and Gas | Awesome | 1 file(s) read; 187 segment(s) after split, all shorter than 512 rows (max 83); no pad_short rule |
| PHM 2008 Challenge | Awesome | 3 file(s) read; 871 segment(s) after split, all shorter than 512 rows (max 364); no pad_short rule |
| Productivity Prediction of Garment Employees | Awesome | 1 file(s) read; 36 segment(s) after split, all shorter than 512 rows (max 59); no pad_short rule |
| Robot Execution Failures | Awesome | 5 file(s) read; 463 segment(s) after split, all shorter than 512 rows (max 15); no pad_short rule |
| U.S. Crude Oil Imports | Awesome | 1 file(s) read; 13379 segment(s) after split, all shorter than 512 rows (max 362); no pad_short rule |

## Table F. KSIC division-C coverage of the final contributing datasets

KSIC = Korean Standard Industrial Classification, 10th revision, section C (manufacturing), two-digit divisions. Source: the KSIC workbook's 도메인 column (name-mapped to codes; reproduces the original Figure 2 counts), replaced for 10 datasets by the 2026-10-28 review (`scripts/ksic_review.csv`; * review, † user decision). All 68 contributing datasets are given a section-C division.

| KSIC | Division (workbook label) | Datasets | of which reviewed | Training windows | Share |
|---|---|---:|---:|---:|---:|
| C10 | 식료품 | 4 | 0 | 17,489 | 0.1% |
| C19 | 석유 제품 | 4 | 1 | 950,321 | 7.9% |
| C20 | 화학제품 | 2 | 0 | 32,408 | 0.3% |
| C21 | 의약품 | 1 | 0 | 222,000 | 1.8% |
| C22 | 고무/플라스틱 | 2 | 0 | 119,798 | 1.0% |
| C24 | 1차 금속 | 1 | 0 | 469 | 0.0% |
| C25 | 금속가공 | 8 | 0 | 143,249 | 1.2% |
| C26 | 전자/통신장비 | 4 | 1 | 248,191 | 2.1% |
| C27 | 정밀/광학기기 | 4 | 2 | 389,578 | 3.2% |
| C28 | 전기장비 | 11 | 2 | 1,530,440 | 12.7% |
| C29 | 기타 기계/장비 | 21 | 2 | 4,997,531 | 41.4% |
| C31 | 기타 운송장비 | 3 | 2 | 3,411,858 | 28.3% |
| **Total** | | **65** | **10** | **12,063,332** | 100% |

Distinct KSIC divisions: 12 of 25.

Reviewed assignments: `NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery)` → C31 (review; workbook C28); `Bosch CNC Machining` → C29 (review; workbook none); `PHM2018 Ion Mill Etching` → C26 (review; workbook none); `Individual Household Electric Power Consumption` → C28 (review; workbook C28); `Beijing PM2.5 Data` → C27 (review; workbook C33); `Air Quality` → C27 (review; workbook C33); `Business and Industry Reports` → C29 (user decision; workbook C33); `sml2010` → C28 (review; workbook C28); `CMAPSS Jet Engine Simulated Data` → C31 (review; workbook C28); `Brent Oil Prices` → C19 (review; workbook C19)

## Table E. Final preprocessing settings (identical for every source: Awesome, KAMP, additional public datasets)

| Step | Rule |
|---|---|
| File selection | all `*.parquet` of a dataset folder, minus per-dataset `file_filter` / `exclude_files` (summary tables, label-only files, metadata, derived copies) and duplicate exports (`skip_if_sibling`); `skip: true` datasets are not read |
| Column exclusion | per-dataset `exclude_cols` / `exclude_patterns`: time and calendar fields, row indices, IDs and lot numbers, labels and inspection results, status / alarm / error codes, cumulative counters; columns named `Unnamed*`, `index` or blank; split keys after splitting; object columns unless ≥ 50% parse as numbers after stripping surrounding brackets |
| Entity / run split | per-dataset `segment` rule (entity column, time reset, row-aligned key file, or lot when every lot restarts the process), applied before column exclusion and cleaning |
| Missing values | per segment: drop all-NaN columns and columns with ≥ 30% missing; NaN runs < 32 rows linearly interpolated (edge runs extended); NaN runs ≥ 32 rows (incl. leading/trailing) cut the column, each NaN-free piece windowed separately, pieces < 512 rows dropped |
| Constant and binary columns | per segment: columns with ≤ 2 distinct observed values are dropped (the loader also drops columns with std < 1e-6; on the v3 corpus every such column is constant/binary or yields no window, so the two formulations give the identical corpus — `outputs_v3/overlap/column_std_rule.csv.gz`) |
| Minimum length / width | segment ≥ 512 rows, ≥ 1 channel |
| Windows | per channel, length 512, stride 512 from the piece start; tail remainder < 512 discarded |
| Short series | ManyWells only (`pad_short min_len 256`): 500-row wells → one left-zero-padded window per channel (12 pad steps), input_mask = 0 on the padding |
| Window checks | NaN/±Inf → 0; drop windows with non-finite float32 std, then windows with std < 1e-6 (padded windows: std over observed steps) |
| Train / validation split | per column piece, after all cleaning: if ≥ 2 windows, the last `max(1, int(n·0.02))` → validation; a single window → training; padded windows → training |
| Masking / loss | masked patches drawn among fully observed patches; loss on masked ∩ observed positions; normalisation over observed positions; interpolated positions count as observed |
| Validation use | per-epoch loss only; no early stopping; final checkpoint after epoch 2 |
