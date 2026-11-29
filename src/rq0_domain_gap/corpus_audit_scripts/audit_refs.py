#!/usr/bin/env python
"""Stage 1b — extract the two reference documents (intended policy / domain labels).

  * awesome_domain_strategy_260922.md : the strategy document the code cites (intended policy)
  * KSIC workbook (…60…261028.xlsx)   : dataset → manufacturing domain label (도메인 column)

The training record (logs, cache, rebuild) takes precedence over both; these are only
used to report intended-vs-actual differences and the KSIC label of each dataset.

Usage: python3 scripts/audit_refs.py --strategy <md> --ksic <xlsx>
"""
import argparse
import json
import re
from pathlib import Path

import openpyxl
import pandas as pd

AUDIT = Path(__file__).resolve().parents[1]
OUT = AUDIT / "outputs" / "meta"

# KSIC 10th revision, section C (manufacturing), two-digit divisions — names as abbreviated in the workbook
KSIC = {"식료품": "10", "섬유제품": "13", "의복/모피": "14", "석유 제품": "19", "화학제품": "20", "의약품": "21",
        "고무/플라스틱": "22", "1차 금속": "24", "금속가공": "25", "전자/통신장비": "26", "정밀/광학기기": "27",
        "전기장비": "28", "기타 기계/장비": "29", "자동차": "30", "기타 운송장비": "31", "기타 제품": "33",
        "기계수리/유지": "34"}


def rows(ws):
    return [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--ksic", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ── KSIC workbook ──────────────────────────────────────────────────────
    wb = openpyxl.load_workbook(a.ksic, read_only=True, data_only=True)
    recs = []
    for sheet, decision_col in (("✅ admitted", 0), ("❌ excluded", 0)):
        rs = rows(wb[sheet])
        for r in rs[1:]:
            if not r[1]:
                continue
            recs.append(dict(sheet=sheet.split()[-1], name=str(r[1]).strip(), xlsx_decision=r[decision_col],
                             xlsx_nonmfg_note=r[3], xlsx_domain=r[6], xlsx_time_series=r[8], xlsx_data_source=r[9],
                             link=None))
    for r in rows(wb["KAMP"])[1:]:
        if isinstance(r[0], int):
            recs.append(dict(sheet="KAMP", name=f"{r[0]}_{r[2]}", kamp_no=r[0], xlsx_decision=None, xlsx_nonmfg_note=None,
                             xlsx_domain=r[4], xlsx_time_series=r[1], xlsx_data_source=None, link=r[17]))
    add = rows(wb["additional"])
    for r in add[1:]:
        if r[0] and str(r[0]).startswith("http") and r[1]:
            recs.append(dict(sheet="additional", name=str(r[1]).strip(), xlsx_decision=None, xlsx_nonmfg_note=None,
                             xlsx_domain=None, xlsx_sector=r[3], xlsx_time_series=r[5], link=r[0]))
    X = pd.DataFrame(recs)
    X["ksic_code"] = X.xlsx_domain.map(KSIC)
    X.to_csv(OUT / "reference_ksic_xlsx.csv", index=False)
    adm = X[X.sheet == "admitted"]
    fig2 = {"29": 21, "28": 12, "19": 7, "20": 1, "21": 1, "22": 1, "26": 3, "27": 2, "24": 1, "25": 1, "31": 3,
            "33": 4, "10": 2, "14": 1}
    got = adm.ksic_code.value_counts().to_dict()
    check = {"admitted_rows": len(adm), "unmapped_domain_labels": sorted(set(X.xlsx_domain.dropna()) - set(KSIC)),
             "admitted_counts_by_ksic": got, "paper_figure2_counts": fig2, "matches_paper_figure2": got == fig2}

    # ── strategy document ─────────────────────────────────────────────────
    md = Path(a.strategy).read_text()
    inc = md.split("### 최종 학습 포함 도메인", 1)[1].split("### 최종 학습 비포함 도메인", 1)[0]
    exc = md.split("### 최종 학습 비포함 도메인", 1)[1].split("### 자동 탈락 도메인", 1)[0]
    auto = md.split("### 자동 탈락 도메인", 1)[1].split("## 구현 체크리스트", 1)[0]
    srec = []
    for part, label in ((inc, "included"), (exc, "not_included"), (auto, "auto_dropped")):
        for line in part.splitlines():
            m = re.match(r"^\| (?!Domain|-)(\**)([^|]+?)\1 \| ([^|]*) \|", line)
            if m and not m.group(2).startswith("---"):
                srec.append(dict(name=m.group(2).strip(), strategy_decision=label, strategy=m.group(3).strip(),
                                 strategy_windows=(line.split("|")[6].strip() if label == "included" else
                                                   line.split("|")[6].strip() if label == "not_included" else "")))
    S = pd.DataFrame(srec)
    S.to_csv(OUT / "reference_strategy_doc.csv", index=False)
    check["strategy_doc_counts"] = S.strategy_decision.value_counts().to_dict()
    (OUT / "reference_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1))
    print(json.dumps(check, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
