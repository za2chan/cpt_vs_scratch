# post_nomax 학습 코퍼스 데이터셋 목록

- 학습 런: `kamp_awesome_final_post_nomax_{small,base,large}` (2026-10-18 04:05 UTC 시작)
- 근거: `project/final_post_train.log`, `final_retrain/preflight.py`, `final_retrain/mfm/data/domain_config.yaml`
- 윈도우: seq_len=512, stride=512, min_rows=512

## 요약

| 구분 | 수 | Train 윈도우 |
|---|---:|---:|
| 포함 – Awesome 도메인 | 53 | 12,033,925 |
| 포함 – KAMP 폴더 | 15 | 339,251 |
| **포함 합계** | | **12,373,176** |
| 제외 – 평가용 held-out 벤치마크 | 9 | |
| 제외 – 시계열 아님(tabular/형식) | 17 | |
| 제외 – 기타(벤치마크 export 등) | 2 | |
| 제외 – 학습 대상이나 윈도우 0개 | 11 | |
| **제외 합계** | **39** | |

## 1. 포함 – Awesome (53개 도메인)

| No | 도메인 | 소스 | 파일 수 | Train 윈도우 | 비중 |
|---:|---|---|---:|---:|---:|
| 1 | NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery) | awesome | 27 | 2,548,627 | 21.2% |
| 2 | NASA_4_Bearings | awesome | 3 | 1,822,024 | 15.1% |
| 3 | GREEND | awesome | 2,641 | 1,336,534 | 11.1% |
| 4 | XJTU-SY Bearing Datasets | awesome | 9,216 | 1,161,216 | 9.6% |
| 5 | Bosch CNC Machining | post_awesome | 44 | 1,027,986 | 8.5% |
| 6 | NASA_15_High-Intensity Radiated Field (HIRF) Battery | awesome | 53 | 863,192 | 7.2% |
| 7 | 3W | awesome | 2,228 | 834,431 | 6.9% |
| 8 | Oscillation detection artificial dataset | awesome | 2 | 459,641 | 3.8% |
| 9 | Gearbox Fault Detection | awesome | 560 | 428,280 | 3.6% |
| 10 | Gas sensor array under dynamic gas mixtures | awesome | 2 | 262,706 | 2.2% |
| 11 | PHM2018 Ion Mill Etching | post_awesome | 20 | 247,977 | 2.1% |
| 12 | IndPenSim – Industrial Penicillin Fermentation Simulator Dataset | awesome | 1 | 222,100 | 1.8% |
| 13 | Panasonic 18650PF Li-ion Battery Data | awesome | 151 | 175,362 | 1.5% |
| 14 | Gas sensor array temperature modulation | awesome | 13 | 134,432 | 1.1% |
| 15 | ManyWells | awesome | 3 | 115,890 | 1.0% |
| 16 | Plastic Extrusion Defects | awesome | 1 | 95,941 | 0.8% |
| 17 | Electricity Load Diagrams 2011-2014 | awesome | 1 | 79,848 | 0.7% |
| 18 | NASA_5_Batteries | awesome | 34 | 44,231 | 0.4% |
| 19 | Quality Prediction in a Mining Process | awesome | 1 | 31,354 | 0.3% |
| 20 | Control loop datasets | awesome | 92 | 25,544 | 0.2% |
| 21 | Individual Household Electric Power Consumption | awesome | 1 | 25,217 | 0.2% |
| 22 | Pump sensor data | awesome | 1 | 21,264 | 0.2% |
| 23 | NASA_3_Milling | awesome | 1 | 15,658 | 0.1% |
| 24 | Degradation Measurement of Robot Arm Position Accuracy | awesome | 18 | 12,891 | 0.1% |
| 25 | One Year Industrial Component Degradation | awesome | 519 | 11,082 | 0.1% |
| 26 | Production Plant Data for Condition Monitoring | awesome | 10 | 9,980 | 0.1% |
| 27 | NASA_8_Insulated-Gate Bipolar Transistor (IGBT) Accelerated Aging | awesome | 6 | 3,468 | 0.0% |
| 28 | SACAC | awesome | 55 | 2,255 | 0.0% |
| 29 | Multi-stage continuous-flow manufacturing process | awesome | 1 | 1,922 | 0.0% |
| 30 | Genesis Pick-and-Place Demonstrator Dataset | awesome | 5 | 1,694 | 0.0% |
| 31 | CNC Mill Tool Wear | awesome | 17 | 1,213 | 0.0% |
| 32 | NASA_18_Fatigue Crack Growth in Aluminum Lap Joint | awesome | 95 | 1,166 | 0.0% |
| 33 | Versatile Production System | awesome | 9 | 1,081 | 0.0% |
| 34 | Intelligent Manufacturing Dataset | awesome | 1 | 888 | 0.0% |
| 35 | NASA_1_Algae Raceway | awesome | 1 | 888 | 0.0% |
| 36 | SECOM | awesome | 1 | 878 | 0.0% |
| 37 | Solar Power Generation Data | awesome | 4 | 878 | 0.0% |
| 38 | Renewable power plants | awesome | 1 | 778 | 0.0% |
| 39 | Smart Manufacturing IoT-Cloud Monitoring Dataset | awesome | 1 | 777 | 0.0% |
| 40 | Data-driven prediction of battery cycle life before capacity degradation | awesome | 580 | 597 | 0.0% |
| 41 | Beijing PM2.5 Data | awesome | 1 | 485 | 0.0% |
| 42 | Steel Industry datasets | awesome | 1 | 469 | 0.0% |
| 43 | Wind Turbine Scada Dataset | awesome | 1 | 388 | 0.0% |
| 44 | Air Quality | awesome | 1 | 206 | 0.0% |
| 45 | Business and Industry Reports | awesome | 1 | 168 | 0.0% |
| 46 | sml2010 | awesome | 2 | 88 | 0.0% |
| 47 | ECO dataset | awesome | 2 | 80 | 0.0% |
| 48 | CMAPSS Jet Engine Simulated Data | awesome | 2 | 42 | 0.0% |
| 49 | Real-Time IoT-Driven Production System Dataset | awesome | 1 | 36 | 0.0% |
| 50 | Oil well | awesome | 1 | 32 | 0.0% |
| 51 | IoT-Integrated Predictive Maintenance Dataset | awesome | 1 | 21 | 0.0% |
| 52 | Brent Oil Prices | awesome | 1 | 16 | 0.0% |
| 53 | Industrial IoT Fault Detection Dataset | awesome | 1 | 3 | 0.0% |

## 2. 포함 – KAMP

| No | 폴더 | 파일 수 | Train 윈도우 | Val 윈도우 |
|---:|---|---:|---:|---:|
| 1 | 10_열처리 예지보전 AI 데이터셋 | 1 | 130,532 | 2,645 |
| 2 | 9_전자부품(배터리팩) 품질보증 AI 데이터셋 | 109 | 126,132 | 20,589 |
| 3 | 1_사출성형기AI데이터셋 | 3 | 42,133 | 897 |
| 4 | 13_기계부품 품질보증 AI 데이터셋 | 2 | 27,878 | 572 |
| 5 | 2_용해탱크AI데이터셋 | 1 | 7,995 | 160 |
| 6 | 11_전자부품(배터리팩) 예지보전 AI 데이터셋 | 4 | 1,590 | 48 |
| 7 | 12_화장품 품질보증 AI 데이터셋 | 1 | 1,054 | 20 |
| 8 | 4·5·7·8번 폴더 (kemp-abh-sensor-*, 파일명 동일하여 로그상 구분 불가) | 132 | 594 | 495 |
| 9 | 14_소성가공 품질보증 AI 데이터셋 | 1 | 519 | 18 |
| 10 | 16_표면처리 자원최적화 AI 데이터셋 | 1 | 322 | 7 |
| 11 | 15_소성가공 자원최적화 AI 데이터셋 | 1 | 308 | 7 |
| 12 | 6_자원최적화AI데이터셋 | 1 | 194 | 18 |

- 3_살균기AI데이터셋(pasteurizer.parquet)은 윈도우 0개.
- 4·5·7·8번 폴더는 파일명이 같아 로그만으로는 폴더별로 나눌 수 없음.

## 3. 제외 (39개 도메인)

| No | 도메인 | 소스 | 제외 분류 | 근거 | 상세 사유 |
|---:|---|---|---|---|---|
| 1 | Appliances Energy Prediction | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out FC benchmark |
| 2 | BATADAL Water SCADA Cyber-Attack Dataset | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out AD benchmark |
| 3 | Coal-Fired Boiler Zhejiang | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out FC benchmark |
| 4 | Condition monitoring of hydraulic systems | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out benchmark (2026-09-22) |
| 5 | High Storage System Anomaly Detection | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out AD benchmark |
| 6 | Plant Fault Detection | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out AD benchmark |
| 7 | Power Consumption of Tetouan City | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out FC benchmark |
| 8 | Tennessee Eastman Process Simulation Dataset | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out benchmark |
| 9 | Turning Dataset for Chatter Diagnosis | awesome | 평가용 held-out 벤치마크 | domain_config.yaml skip: true | held-out CLS benchmark |
| 10 | AI4I 2020 Predictive Maintenance Dataset | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — machine snapshots (2026-04-06) |
| 11 | APS Failure at Scania Trucks | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — rows are trucks |
| 12 | AssetOpsBench | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — <1 usable channel |
| 13 | Athabasca Oil Sands Dataset (McMurray Formation) | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — spatial-depth geological database |
| 14 | Bosch Production Line Performance | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — rows are parts |
| 15 | Combined Cycle Power Plant | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — independent operating points |
| 16 | Condition Based Maintenance of Naval Propulsion Plants | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — steady-state simulations |
| 17 | Detecting Anomalies in Wafer Manufacturing | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — per-wafer feature vectors (2026-04-06) |
| 18 | Diesel Engine Faults Features | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — extracted FFT features (2026-04-06) |
| 19 | Electrical Grid Stability Simulated Data | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — independent scenarios |
| 20 | Gas Sensor Array Drift at Different Concentrations | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — extracted feature table |
| 21 | Green House Gas Produce by Different Industry | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: format — 13 yearly cols << seq_len (2026-04-06) |
| 22 | Industrial IoT Dataset (Synthetic) | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — 500k rows = 500k distinct machines, no time order (2026-10-16 audit) |
| 23 | Maintenance Action Recommendation | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — event-log classification (2026-04-06) |
| 24 | Manufacturing cost | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: tabular — cost-quantity relationship (2026-04-06) |
| 25 | NASA_12_Capacitor Electrical Stress | awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | D: format — time axis is col-direction (2026-04-06) |
| 26 | Superconductivity | post_awesome | 시계열 아님(tabular/형식) | domain_config.yaml skip: true | tabular materials data (features → critical_temp), not a time series |
| 27 | CFRP Automatic Fiber Placement | post_awesome | 기타(벤치마크 export 등) | domain_config.yaml skip: true | anomaly-benchmark export (X/y npz), ~5k windows; boundaries unverified |
| 28 | Siemens Four-Tank Batch | post_awesome | 기타(벤치마크 export 등) | domain_config.yaml skip: true | anomaly-benchmark export (X/y npz), anonymised channels, no batch-boundary column yet |
| 29 | 3D Printer | awesome | 학습 대상이나 윈도우 0개 | awesome_min_rows=512 미달 | 행 수 부족: 50행 |
| 30 | Chemical Production India 2013 to 2020 | awesome | 학습 대상이나 윈도우 0개 | awesome_min_rows=512 미달 | 행 수 부족: 92행(월별) |
| 31 | Manufacturing Defects | awesome | 학습 대상이나 윈도우 0개 | awesome_min_rows=512 미달 | 행 수 부족: defects.parquet 320행 |
| 32 | NASA_14_Capacitor Electrical Stress-2 | awesome | 학습 대상이나 윈도우 0개 | awesome_min_rows=512 미달 | 행 수 부족: 파일당 11행 |
| 33 | NASA_9_Trebuchet | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |
| 34 | OECD Data - Crude Oil Production | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |
| 35 | Oil and Gas | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |
| 36 | PHM 2008 Challenge | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |
| 37 | Productivity Prediction of Garment Employees | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |
| 38 | Robot Execution Failures | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |
| 39 | U.S. Crude Oil Imports | awesome | 학습 대상이나 윈도우 0개 | preflight EXPECTED_EMPTY | 경계(엔티티/그룹) 분할 후 모든 시계열이 512행 미만 |

### 참고: DATA_ROOT에 있지만 이번 학습에 연결되지 않은 디렉터리

- `Timeseries-PILE`
- `SK_Chemical&ACENE`
- `SK_Energy`
- `SDM UIPA 2차 데이터 공유_260312`
- `downstream_task`

(data_source=`kamp+awesome`)
