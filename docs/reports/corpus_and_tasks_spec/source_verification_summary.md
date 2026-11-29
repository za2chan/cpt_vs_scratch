# Source verification summary

Output table: `source_verification.csv`, 108 rows (one per local folder). Rows were appended in batches of 10 in this order: train_contributing (Awesome, then Additional public datasets, then KAMP), then held_out, then zero_windows/excluded in input order.

`KAMP/3_살균기AI데이터셋` is recorded with status `train_contributing`, as instructed. The input CSV still says `zero_windows` for it.

## Counts per match_status

| match_status | all | train_contributing (69) | held_out (9) | zero_windows (10) | excluded (19) |
|---|---|---|---|---|---|
| confirmed | 105 | 69 | 9 | 10 | 17 |
| provider_found_identity_unclear | 1 | 0 | 0 | 1 (NASA_9_Trebuchet) | 0 |
| not_found | 2 | 0 | 0 | 0 | 2 (CFRP Automatic Fiber Placement, Siemens Four-Tank Batch) |
| conflict | 0 | - | - | - | - |

Every train_contributing row is `confirmed`.

## Was indatlas usable?

Yes. `https://www.indatlas.com/datasets/` lists 194 entries. The full slug list came from its sitemap (`sitemap-0.xml`), and every entry page has an "Open dataset source" link. The GitHub catalogue (`jonathanwvd/awesome-industrial-datasets`, current master plus older commits) was used as a cross-check.
- **No individual NASA entries.** Indatlas has no separate entries for the NASA PCoE sub-datasets. Those rows point to the `prognostics-data-repository` entry, plus `bearing`, `milling` or `li-ion-battery-aging-datasets` where relevant.
- **Folders whose names come from removed catalogue entries.** Their titles only exist in older commits of the catalogue:
  - `High Storage System Anomaly Detection`
  - `Tennessee Eastman Process Simulation Dataset` (commit 887a372)
- **Not in indatlas or in the catalogue history:** `Coal-Fired Boiler Zhejiang`, even though its route is Awesome. I checked several commits going back to 2022.

## How identity was checked

- **NASA zips:** listed remotely by reading only the zip index with HTTP range requests.
- **Mendeley:** public file-list API.
- **Kaggle:** public dataset API (title, version, file names).
- **UCI:** API (name, DOI, instance counts).
- **Harvard Dataverse, Figshare and DataCite:** their APIs.
- **KAMP:** public detail pages. Data counts on those pages were compared with local row and cell counts; downloads need a login.
- **Hosts unreachable from here:** ufrgs.br, the ETH ECO page, an older Kaggle page and an older Bosch page were read through the Wayback Machine. NASA DASHlink was read from its search-indexed page, and data.nasa.gov through WebFetch.

## Proposed names that were wrong or unsupported

The ones you asked me to check:

| id | current_proposed_name | finding |
|---|---|---|
| 3W | 3W (Petrobras oil-well events) | **Supported.** Official name is "3W Dataset", version 2.0.0; all 2,228 local files match the GitHub tree exactly. Drop the descriptive suffix and cite Vaz Vargas et al., Sci Data 2026 (v2.x). |
| NASA_4_Bearings | NASA (IMS) Bearings | **Supported in substance.** NASA's title is "Bearings" / "Bearing Data Set" (IMS, Univ. of Cincinnati; Lee, Qiu, Yu, Lin, Rexnord 2007). |
| ECO dataset | ECO (Electricity Consumption & Occupancy) | **Name is correct** (DOI 10.5905/ethz-1007-35). But the local data holds only household 01's occupancy labels (`01_summer`, `01_winter`), not any electricity consumption data. The paper must not describe it as consumption data. |
| NASA_5_Batteries | NASA Batteries (randomized/aging) | **Wrong.** The local data is only NASA #5 "Battery Data Set" (Saha & Goebel 2007; BatteryAgingARC folders). "Randomized" refers to the separate NASA #11 "Randomized Battery Usage" data set, which is not in the folder. |
| Steel Industry datasets | Steel Industry Energy Consumption | **Unsupported as the source.** The data was taken from the Kaggle upload "Steel Industry datasets" (ayushparwal2026). "Steel Industry Energy Consumption" is the name of the UCI original (#851, DOI 10.24432/C52G8C), which the Kaggle upload copies. Cite UCI as the original and mention the Kaggle copy. |
| SACAC | SACAC (control-loop collection) | **Supported in substance.** The provider calls it "Data Repositories" (sacac.org.za/resources). The paper to cite is Bauer et al., "An Industrial PID Data Repository for Control Loop Performance Monitoring (CPM)", IFAC-PapersOnLine 2018 (DOI 10.1016/j.ifacol.2018.06.173). |

Other names or links that were wrong or need changing:

| id | current_proposed_name / workbook | provider's official name / issue |
|---|---|---|
| KAMP/10_열처리 예지보전 AI 데이터셋 | workbook link DATASET_SEQ=60 | **Wrong link.** SEQ=60 is "열처리 품질보증 AI 데이터셋". The local data (raw_total_data, 2,889,195 rows) matches DATASET_SEQ=43 "열처리 예지보전 AI 데이터셋". |
| NASA_21_N-CMAPSS... | workbook "Accelerated Battery Life Testing" | The content is NASA #17 "Turbofan Engine Degradation Simulation-2"; the citation title is "Aircraft Engine Run-to-Failure Dataset under real flight conditions" (Chao et al. 2021). NASA's #21 really is a battery data set, which is not in the folder. |
| Tennessee Eastman Process Simulation Dataset | Tennessee Eastman Process (TEP) | "Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation" (Rieth et al. 2017, Harvard Dataverse DOI 10.7910/DVN/6C3JR1). This is not the original Downs & Vogel TEP data. |
| High Storage System Anomaly Detection | High Storage System (HRSS) | "High Storage System Data for Energy Optimization" (Kaggle, inIT-OWL). "HRSS" is only the file prefix. |
| Coal-Fired Boiler Zhejiang | Coal-Fired Boiler (Zhejiang) | "A long-tailed distribution time-series dataset in boiler equipment" (Figshare DOI 10.6084/m9.figshare.28868849.v1; Sci Data 2025). |
| Plastic Extrusion Defects | (catalogue title) | Kaggle title is "Find a defect in the production". |
| Genesis Pick-and-Place Demonstrator Dataset | Genesis Pick-and-Place Demonstrator | Kaggle title is "Genesis demonstrator data for machine learning". |
| IndPenSim – ... | IndPenSim | Mendeley title is "Data for: Modern day monitoring and control challenges outlined on an industrial-scale benchmark fermentation process" (DOI 10.17632/pdnjz7zz5x.2). "IndPenSim" is the simulator's name. |
| Oscillation detection artificial dataset | Oscillation detection (artificial) | "Oscillation detection artificial dataset (ODADS)" (GIMSCOP/UFRGS). |
| Control loop datasets | Control loop datasets | GIMSCOP industrial datasets SISO-RAW / SISO-SEL / SISO-SAMP (Dambros et al., Comput. Chem. Eng.). |
| Electricity Load Diagrams 2011-2014 | (same) | UCI title is "ElectricityLoadDiagrams20112014" (minor). |
| Pump sensor data | (same) | Kaggle title is "pump_sensor_data" (minor). |
| Turning Dataset for Chatter Diagnosis | Turning / Chatter | "Turning Dataset for Chatter Diagnosis Using Machine Learning" (Mendeley). |
| 3D Printer | 3D Printer | "3D Printer Dataset for Mechanical Engineers". |
| Manufacturing Defects | (same) | "Manufacturing Defects - Industry Dataset". |
| Diesel Engine Faults Features | (same) | "Diesel Engine Faults Features Dataset (3500-DEFault)". |
| Athabasca Oil Sands Dataset (McMurray Formation) | Athabasca Oil Sands (McMurray Formation) | "Athabasca Oil Sands Data McMurray/Wabiskaw Oil Sands Deposit - Electronic Data" (AGS SPE 006). |
| Superconductivity | Superconductivity | UCI spells it "Superconductivty Data". |
| Plant Fault Detection | Plant Fault Detection (PHM 2015) | Supported: PHM Society 2015 Data Challenge. |
| Brent Oil Prices / Business and Industry Reports / U.S. Crude Oil Imports / Oil and Gas / OECD Data - Crude Oil Production | (same) | These are Kaggle copies of EIA, US Census, Ross-Mahdavi (Harvard Dataverse DOI 10.7910/DVN/ZTPW0Y) and OECD data. Name the original source in the paper. |

## Rows not confirmed

- **NASA_9_Trebuchet** (`provider_found_identity_unclear`). The NASA description matches the local files, but NASA's download is offline. The local CSVs (`_NASA_trajectory`) look like a processed copy.
- **CFRP Automatic Fiber Placement** and **Siemens Four-Tank Batch** (`not_found`). Both are anonymised X/y `.npz` exports with numbered file names (`5_cfrp`, `46_Sm4Tankbatch`), with no documentation. No public provider was found. The collection they came from has to be identified from the original download record.

## Data problems found while checking (not naming problems)

- **PHM2018 Ion Mill Etching:** local parquet has 82,071,907 rows; the raw CSVs have 82,189,440. 117,533 rows were lost in conversion.
- **Data-driven battery cycle life:** the 594 parquet files are 1-row HDF5 `#refs#` fragments of the `.mat` files, so the cycle data may not have been extracted.
- **Rows whose headers are corrupted** (the first data row was used as the header): Gearbox Fault Detection, Degradation Measurement of Robot Arm Position Accuracy, Plant Fault Detection.
- **Parts of the provider's data missing locally:**
  - Renewable power plants: the UK file.
  - NASA_12: ES14.mat.
  - Plant Fault Detection: 17 of the 210 site files.
  - KAMP/4: the WAV sound data.
  - ECO: everything except the household-01 occupancy labels.
- **Real-Time IoT-Driven Production System Dataset:** the Kaggle page now returns 404. Identity was confirmed from a Wayback snapshot of 2025-12-29.
