"""
Preflight for the final-corpus retrain (awesome_domain_strategy.md, 2026-09-22).

Builds the train/val datasets exactly as mfm/pretrain_moment.py does (same argv),
building the Awesome window cache on first run, then checks:
  - (v2) KAMP folders are read by the same loader as Awesome / post_awesome; the expected
    domain sets below come from the read-only audit of the v5 loader (corpus_audit_final_post/outputs_v2)
  - the set of Awesome domains that yield windows == the 59 final training domains
    minus U.S. Crude Oil Imports (0 windows once boundary-crossing windows are removed)
    (NASA_21 under its renamed folder, CMAPSS as the representative C-MAPSS copy)
  - no SKIP domain was loaded
Per-domain window counts are written to <cache subfolder>/domain_counts.json.

Usage: python preflight.py <same args as pretrain_moment.py>
Exit code 0 = OK, 1 = problem (do not start training).
"""
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

FINAL_DOMAINS = {
    "3W", "NASA_21_N-CMAPSS Turbofan Engine Degradation (was mislabeled Battery)",
    "NASA_4_Bearings", "GREEND", "XJTU-SY Bearing Datasets",
    "NASA_15_High-Intensity Radiated Field (HIRF) Battery",
    "IndPenSim – Industrial Penicillin Fermentation Simulator Dataset",
    "Gearbox Fault Detection", "Gas sensor array under dynamic gas mixtures",
    "Panasonic 18650PF Li-ion Battery Data", "NASA_5_Batteries", "Plastic Extrusion Defects",
    "NASA_3_Milling", "Renewable power plants", "Gas sensor array temperature modulation",
    "ManyWells", "Electricity Load Diagrams 2011-2014", "Control loop datasets",
    "Quality Prediction in a Mining Process", "One Year Industrial Component Degradation",
    "Individual Household Electric Power Consumption", "Pump sensor data",
    "Degradation Measurement of Robot Arm Position Accuracy",
    "Production Plant Data for Condition Monitoring", "CMAPSS Jet Engine Simulated Data",
    "Real-Time IoT-Driven Production System Dataset", "IoT-Integrated Predictive Maintenance Dataset",
    "NASA_8_Insulated-Gate Bipolar Transistor (IGBT) Accelerated Aging",
    "Multi-stage continuous-flow manufacturing process",
    "Versatile Production System", "NASA_1_Algae Raceway",
    "Genesis Pick-and-Place Demonstrator Dataset",
    "NASA_18_Fatigue Crack Growth in Aluminum Lap Joint",
    "Smart Manufacturing IoT-Cloud Monitoring Dataset", "Intelligent Manufacturing Dataset",
    "CNC Mill Tool Wear", "SECOM", "Solar Power Generation Data",
    "Beijing PM2.5 Data", "Business and Industry Reports", "Steel Industry datasets",
    "Wind Turbine Scada Dataset", "Air Quality", "sml2010",
    "Oil well", "Brent Oil Prices",
    "Industrial IoT Fault Detection Dataset", "SACAC", "Oscillation detection artificial dataset",
    "ECO dataset", "Data-driven prediction of battery cycle life before capacity degradation",
}
# Final training domains that yield 0 windows by design: no series long enough
# without crossing (origin, destination, grade) boundaries (≤181 monthly points).
# Same for entity-split domains whose entities are all shorter than one window
# (awesome_min_rows 512; 2026-10-16 boundary audit). ManyWells is rescued by pad_short.
EXPECTED_EMPTY = {
    "U.S. Crude Oil Imports", "PHM 2008 Challenge", "Oil and Gas",
    "OECD Data - Crude Oil Production", "Robot Execution Failures",
    "Productivity Prediction of Garment Employees", "NASA_9_Trebuchet",
}
# Industrial IoT Dataset (Synthetic) is skipped (tabular: one row per machine).
assert len(FINAL_DOMAINS) == 51 and not FINAL_DOMAINS & EXPECTED_EMPTY
# post_awesome_dataset additions (2026-10-18): only Bosch CNC and PHM2018 are used.
POST_AWESOME_DOMAINS = {"Bosch CNC Machining", "PHM2018 Ion Mill Etching"}
# v2: the 16 KAMP folders are read by the same loader; all 16 yield windows with loader v5
KAMP_DOMAINS = {
    "10_열처리 예지보전 AI 데이터셋",
    "11_전자부품(배터리팩) 예지보전 AI 데이터셋",
    "12_화장품 품질보증 AI 데이터셋",
    "13_기계부품 품질보증 AI 데이터셋",
    "14_소성가공 품질보증 AI 데이터셋",
    "15_소성가공 자원최적화 AI 데이터셋",
    "16_표면처리 자원최적화 AI 데이터셋",
    "1_사출성형기AI데이터셋",
    "2_용해탱크AI데이터셋",
    "3_살균기AI데이터셋",
    "4_장비이상조기탐지AI데이터셋",
    "5_공정운영최적화AI데이터셋",
    "6_자원최적화AI데이터셋",
    "7_품질 이상탐지 진단(전해탈지) AI 데이터셋",
    "8_품질 이상탐지 진단(도금욕) AI 데이터셋",
    "9_전자부품(배터리팩) 품질보증 AI 데이터셋",
}

try:
    import pyarrow  # noqa: F401
except ImportError:
    sys.exit("[preflight] pyarrow is not installed — KAMP parquet files would be "
             "silently skipped (0 files). pip install pyarrow")

spec = importlib.util.spec_from_file_location("pretrain_moment", ROOT / "mfm" / "pretrain_moment.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

from mfm.data import awesome_dataset as ad  # noqa: E402

# Record per-domain train windows while the cache is being built.
domain_windows = defaultdict(int)
domain_files = defaultdict(int)
_orig_process_file = ad.AwesomePretrain_Dataset._process_file


def _counting_process_file(self, fp, domain, *a, **kw):
    n = _orig_process_file(self, fp, domain, *a, **kw)
    if n > 0:
        domain_windows[domain] += n
        domain_files[domain] += 1
    return n


ad.AwesomePretrain_Dataset._process_file = _counting_process_file

args = pm.parse_args()
# v2: the expected corpus (from the read-only audit, corpus_audit_final_post/outputs_v2) overrides
# the hand-written sets above; training must not start on a corpus that differs from it.
EXPECTED_PATH = ROOT / "expected_corpus.json"
EXPECTED = json.loads(EXPECTED_PATH.read_text()) if EXPECTED_PATH.exists() else None

if args.extra_awesome_dirs:
    FINAL_DOMAINS |= POST_AWESOME_DOMAINS
    if any(Path(p).name == "kamp_dataset" for p in args.extra_awesome_dirs):
        FINAL_DOMAINS |= KAMP_DOMAINS

# ── domain_config.yaml sanity: keys must name real folders, split keys must exist ──
import glob as _glob
import re as _re
_cfg = ad._load_domain_config().get("domains", {})
_roots = [Path(args.awesome_data_dir)] + [Path(p) for p in args.extra_awesome_dirs]
_domain_root = {p.name: r for r in _roots for p in r.iterdir() if p.is_dir()}
_on_disk = set(_domain_root)
yaml_problems = []
for _d, _r in _cfg.items():
    _r = _r or {}
    if _d not in _on_disk:
        if not _r.get("skip"):
            yaml_problems.append(f"domain key not on disk: {_d!r}")
        continue
    _seg = _r.get("segment")
    if not _seg or _r.get("skip"):
        continue
    _files = sorted((_domain_root[_d] / _d).rglob(_r.get("file_filter", "*.parquet")))
    if _seg.get("file_regex"):
        _files = [f for f in _files if _re.search(_seg["file_regex"], f.name)]
    if not _files:
        yaml_problems.append(f"{_d!r}: no files match the selection")
        continue
    if _seg["method"] in ("group", "time_reset"):
        _keys = _seg.get("group_col") if _seg["method"] == "group" else _seg.get("time_col")
        _keys = [k for k in (_keys if isinstance(_keys, list) else [_keys]) if not isinstance(k, int)]
        import pyarrow.parquet as _pq
        _cols = set().union(*(set(_pq.read_schema(f).names) for f in _files))
        for _k in _keys:
            if _k not in _cols:
                yaml_problems.append(f"{_d!r}: split key {_k!r} not found in any selected file")
print("\n[preflight] domain_config.yaml check:", "OK" if not yaml_problems else "")
for _p in yaml_problems:
    print("  " + _p)
if yaml_problems:
    sys.exit("[preflight] PROBLEM — fix domain_config.yaml before building the cache.")
train_ds, val_ds, _ = pm.build_datasets(args)

# v5: a single loader reads Awesome, post_awesome and KAMP (no separate KAMP dataset)
awesome_ds = train_ds
awesome_val = awesome_ds.get_val_dataset()
ok = True

counts_path = Path(awesome_ds._cache_dir) / "domain_counts.json"
if domain_windows:
    counts_path.write_text(json.dumps(
        {d: {"train_windows": domain_windows[d], "files": domain_files[d],
             "nonfinite_dropped": awesome_ds.nonfinite_by_domain.get(d, 0)}
         for d in sorted(set(domain_windows) | set(awesome_ds.nonfinite_by_domain),
                         key=lambda d: -domain_windows.get(d, 0))},
        indent=2, ensure_ascii=False))
elif counts_path.exists():
    print(f"\n[preflight] cache hit — using per-domain counts from {counts_path}")
    saved = json.loads(counts_path.read_text())
    domain_windows.update({d: v["train_windows"] for d, v in saved.items() if v["train_windows"]})
    domain_files.update({d: v["files"] for d, v in saved.items() if v["train_windows"]})
    awesome_ds.nonfinite_by_domain = {d: v["nonfinite_dropped"] for d, v in saved.items()
                                      if v.get("nonfinite_dropped")}
else:
    print("\n[preflight] cache hit and no domain_counts.json — cannot check the domain set")
    ok = False

if domain_windows:
    total = sum(domain_windows.values())
    print(f"\n[preflight] Awesome train windows per domain ({len(domain_windows)} domains)")
    cum = 0
    for d in sorted(domain_windows, key=lambda d: -domain_windows[d]):
        cum += domain_windows[d]
        print(f"  {domain_windows[d]:>11,}  {100 * cum / total:5.1f}%  files={domain_files[d]:<5} {d}")

    if EXPECTED is not None:
        FINAL_DOMAINS = set(EXPECTED["contributing_domains"])
        EXPECTED_EMPTY = set(EXPECTED.get("zero_window_domains", []))
    loaded = set(domain_windows)
    missing = sorted(FINAL_DOMAINS - loaded)
    extra = sorted(loaded - FINAL_DOMAINS)  # includes EXPECTED_EMPTY domains that yielded windows
    skipped_loaded = sorted(loaded & ad.SKIP_DOMAINS)
    print(f"\n[preflight] domain set: {len(loaded & FINAL_DOMAINS)}/{len(FINAL_DOMAINS)} final domains yield windows"
          f" (+ {len(EXPECTED_EMPTY)} expected empty: {sorted(EXPECTED_EMPTY)})")
    for d in missing:
        print(f"  MISSING (0 windows): {d}")
    for d in extra:
        print(f"  UNEXPECTED (not a final domain): {d}")
    for d in skipped_loaded:
        print(f"  SKIP DOMAIN LOADED: {d}")
    ok &= not (missing or extra or skipped_loaded)

print("\n[preflight] windows dropped for non-finite float32 std (train+val)")
if awesome_ds.nonfinite_by_domain:
    for d, n in sorted(awesome_ds.nonfinite_by_domain.items(), key=lambda x: -x[1]):
        print(f"  {n:>9,}  {d}")
else:
    print("  none")

print(f"\n[preflight] long-NaN-gap cuts (>= {ad.LONG_NAN_GAP} rows): {awesome_ds.gap_pieces:,} column pieces, "
      f"{awesome_ds.gap_pieces_dropped:,} dropped (< min_rows)  [0/0 on a cache hit]")
print(f"\n[preflight] left-padded windows (pad_short): train {len(awesome_ds.train_pad):,} / val {len(awesome_ds.val_pad):,}")

print("\n[preflight] totals")
print(f"  Awesome train / val windows: {len(awesome_ds):,} / {len(awesome_val or []):,}")
print(f"  Total train windows        : {len(train_ds):,}")
print(f"  steps/epoch                : {len(train_ds) // args.batch_size:,} (batch {args.batch_size}, drop_last)")
cfg_file = Path(awesome_ds._cache_dir) / "cache_config.json"
if cfg_file.exists():
    print(f"  cache config_hash          : {json.loads(cfg_file.read_text())['config_hash']}")
    print(f"  cache dir                  : {awesome_ds._cache_dir}")

if EXPECTED is not None:
    got_tv = [len(awesome_ds), len(awesome_val or [])]
    exp_tv = [EXPECTED["train_windows"], EXPECTED["val_windows"]]
    print(f"\n[preflight] expected corpus ({EXPECTED_PATH.name}): train/val {exp_tv[0]:,} / {exp_tv[1]:,}  "
          f"got {got_tv[0]:,} / {got_tv[1]:,}  {'OK' if got_tv == exp_tv else 'MISMATCH'}")
    ok &= got_tv == exp_tv
    if domain_windows:
        bad = {d: (domain_windows.get(d, 0), n) for d, n in EXPECTED["train_windows_by_domain"].items()
               if domain_windows.get(d, 0) != n}
        for d, (g, n) in sorted(bad.items()):
            print(f"  MISMATCH train windows {d}: got {g:,} expected {n:,}")
        ok &= not bad

if not ok:
    sys.exit("[preflight] PROBLEM — see above. Do not start training.")
print("[preflight] OK")
