#!/usr/bin/env python
"""Stage 4 — group table, candidate validation groups, exact 1,000,000-window train lists.

Inputs : outputs/index/<dataset>.parquet (stage 1), outputs/phm09_runs.csv (stage 1c),
         outputs/downstream_overlap_detail.csv (stage 3)
Outputs: outputs/groups.csv                        one row per split group (all datasets)
         outputs/manifest/<F>_train.parquet         exactly 1,000,000 windows per field F
         outputs/manifest/<F>_val.parquet           validation windows (whole groups only)
         outputs/manifest/val_groups.csv            the chosen validation group IDs + reason
         outputs/manifest/summary.json              counts and dataset shares

Rules
  * split unit = group_id (see GROUP RULES); every window of a group goes to one side.
  * validation groups are explicit lists (VAL below) chosen by the rules written next to them.
  * train candidates = windows of non-validation groups, minus
      - windows whose content hash equals a validation window (cross-split duplicate)
      - repeated content hashes inside train (first occurrence kept)
      - windows whose content matched a downstream raw record (stage 3)
  * exactly 1,000,000 train windows per field: largest-remainder allocation proportional to
    each dataset's candidate count, uniform random without replacement inside each dataset
    (numpy default_rng(SEED)).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
IDX = HERE / "outputs" / "index"
MAN = HERE / "outputs" / "manifest"
SEED = 20261111
N_TRAIN = 1_000_000

FIELDS = {
    "R": ["IMS", "XJTU", "PHM09"],
    "M": ["BOSCH", "NASAMILL", "CNCMILL"],
    "B": ["HIRF", "PAN18650", "NASABATT", "KAMP9"],
}
NOT_IN_FIELD = {"KAMP11": "KAMP-11 is laser-welder data for battery-module welding, not a charge/discharge test"}
KAMP9_DIR = Path("/mnt/data/MFM_data/kamp_dataset/9_전자부품(배터리팩) 품질보증 AI 데이터셋")
CNC_META = Path("/mnt/data/MFM_data/awesome_industrial_dataset/CNC Mill Tool Wear/train.parquet")


# ── GROUP RULES: (entity_id, run_id, group_id) per window ───────────────────────
def kamp9_pack_of_file():
    """train/<pack>_{chg,dchg}: pack = file-name number; test/TestNN_*: pack = SerialNumber in the file."""
    out, notes = {}, []
    for fp in sorted((KAMP9_DIR / "data" / "raw_data").rglob("*.parquet")):
        rel = str(fp.relative_to(KAMP9_DIR))
        sn = pd.read_parquet(fp, columns=["SerialNumber"]).SerialNumber.dropna()
        sn_mode = str(int(sn.mode().iloc[0])) if len(sn) else ""
        if fp.parent.name == "train":
            pack = fp.stem.split("_")[0]
            if sn_mode != pack or sn.nunique() > 1:
                notes.append(f"{rel}: file-name pack {pack}, SerialNumber values {sorted(set(map(int, sn.unique())))}")
        else:
            pack = sn_mode
        out[rel] = pack
    return out, notes


def add_groups(df, key, ctx):
    f = df["file"]
    if key == "IMS":
        test = f.str.extract(r"bearing_(\w+?)_test")[0]
        bearing = df["col"].str.extract(r"Bearing ?(\d)")[0]
        df["entity_id"] = "IMS:" + test + ":B" + bearing
        df["run_id"] = "IMS:" + test
        df["group_id"] = "IMS:" + test
    elif key == "XJTU":
        p = f.str.split("/")
        cond, brg, snap = p.str[1], p.str[2], p.str[3].str.replace(".parquet", "", regex=False)
        df["entity_id"] = "XJTU:" + brg
        df["run_id"] = "XJTU:" + brg + ":" + snap
        df["group_id"] = "XJTU:" + brg
        df["condition"] = cond
    elif key == "PHM09":
        df["entity_id"] = "PHM09:unknown"
        df["run_id"] = "PHM09:" + f.str.replace(".parquet", "", regex=False)
        df["group_id"] = df["run_id"]
        lvl = ctx["phm09"].set_index("file").speed_level
        df["condition"] = "speed" + f.map(lvl).astype(int).astype(str)
    elif key == "BOSCH":
        p = df["seg_key"].str.extract(r"^(good|bad)_(M0\d)_(\w{3}_\d{4})_(OP\d\d)_(\d+)$")
        assert p.notna().all().all()
        df["entity_id"] = "BOSCH:" + p[1]
        df["run_id"] = "BOSCH:" + df["seg_key"]
        df["group_id"] = df["run_id"]
        df["condition"] = p[1] + ":" + p[2] + ":" + p[3]
    elif key == "NASAMILL":
        p = df["seg_key"].str.split("|")
        df["entity_id"] = "NASAMILL:case" + p.str[0]
        df["run_id"] = "NASAMILL:case" + p.str[0] + ":run" + p.str[1]
        df["group_id"] = df["entity_id"]
    elif key == "CNCMILL":
        exp = f.str.extract(r"experiment_(\d+)")[0]
        meta = pd.read_parquet(CNC_META).set_index("No")
        cond = exp.astype(int).map(meta.tool_condition)
        df["entity_id"] = "CNCMILL:tool_" + cond + "(physical tool ID not given)"
        df["run_id"] = "CNCMILL:exp" + exp
        df["group_id"] = df["run_id"]
        df["condition"] = cond
    elif key == "HIRF":
        p = f.str.extract(r"^(Set\d)/(HIRF\d+)_data")
        df["entity_id"] = "HIRF:Edge540 packs (pack IDs not given)"
        df["run_id"] = "HIRF:" + p[0] + ":" + p[1]
        df["group_id"] = df["run_id"]
        df["condition"] = p[0]
    elif key == "PAN18650":
        df["entity_id"] = "PAN18650:single 2.9Ah cell"
        df["run_id"] = "PAN18650:" + f
        df["group_id"] = "PAN18650:cell"          # one physical cell -> one split unit
        df["condition"] = f.str.extract(r"(-?\d+degC(?: Trise)?)")[0]
    elif key == "NASABATT":
        cell = f.str.extract(r"(B\d{4})")[0]
        df["entity_id"] = "NASABATT:" + cell
        df["run_id"] = "NASABATT:" + cell + ":" + df["seg_key"]
        df["group_id"] = df["entity_id"]
        df["condition"] = f.str.split("/").str[1]
    elif key == "KAMP9":
        pack = f.map(ctx["kamp9_pack"])
        assert pack.notna().all()
        df["entity_id"] = "KAMP9:pack" + pack
        df["run_id"] = "KAMP9:" + f
        df["group_id"] = df["entity_id"]
        df["condition"] = f.str.split("/").str[2]
    else:
        raise KeyError(key)
    if "condition" not in df:
        df["condition"] = ""
    return df


# ── VALIDATION GROUPS (explicit) ─────────────────────────────────────────────
def choose_val(groups):
    """Return {group_id: reason}. Rules are deterministic given the group table."""
    rng = np.random.default_rng(SEED)
    val = {}
    g = groups.set_index("group_id")
    # R ----------------------------------------------------------------------
    # IMS: 3 tests (smallest 157,440 windows) -> train only.
    # XJTU: smallest bearing of 35Hz12kN and of 37.5Hz11kN (unseen bearings; the 40Hz10kN
    #       minimum, Bearing3_5, has 14,592 windows and would push R val past ~34k).
    for cond in ("35Hz12kN", "37.5Hz11kN"):
        s = groups[(groups.dataset == "XJTU") & (groups.condition == cond)].sort_values("windows")
        val[s.group_id.iloc[0]] = f"XJTU smallest bearing of {cond} (unseen bearing)"
    # PHM09: 2 runs per tach speed level, random (entity unknown -> new recordings)
    for lvl in sorted(groups[groups.dataset == "PHM09"].condition.unique()):
        s = groups[(groups.dataset == "PHM09") & (groups.condition == lvl)].group_id.to_numpy()
        for gid in rng.choice(np.sort(s), size=2, replace=False):
            val[gid] = f"PHM09 random run of {lvl} (same-gearbox new recording; fault case unknown)"
    # M ----------------------------------------------------------------------
    # NASA Milling: 2 inserts whose cutting-condition twin stays in train
    #   case 4 (cast iron, DOC 1.5, feed .25; twin case 10) and case 14 (steel, DOC .75, feed .5; twin case 8)
    for c in ("NASAMILL:case4", "NASAMILL:case14"):
        val[c] = "NASA Milling unseen insert (condition twin kept in train)"
    # CNC Mill: one unworn + one worn experiment at 6 mm/s, 3.0 bar (twins exp01 / exp06 stay in train)
    for c in ("CNCMILL:exp03", "CNCMILL:exp15"):
        val[c] = "CNC Mill experiment (new workpiece; tool identity not given)"
    # Bosch: whole runs, round-robin over the 16 (machine, period) cells in seeded order,
    #        avoiding repeated operations inside a cell, until Bosch val >= 18,000 windows
    b = groups[groups.dataset == "BOSCH"].copy()
    b["machine"] = b.condition.str.split(":").str[0]
    b["period"] = b.condition.str.split(":").str[1]
    b["op"] = b.condition.str.split(":").str[2]
    b["r"] = rng.permutation(len(b))
    cells = {k: v.sort_values("r") for k, v in b.groupby(["machine", "period"])}
    order = sorted(cells)
    used_ops = {k: set() for k in order}
    tot = 0
    while tot < 18_000:
        progressed = False
        for k in order:
            c = cells[k]
            c = c[~c.group_id.isin(val)]
            pick = c[~c.op.isin(used_ops[k])]
            if pick.empty:
                pick = c
            if pick.empty:
                continue
            row = pick.iloc[0]
            val[row.group_id] = "Bosch run (same machine, new run; stratified by machine x period)"
            used_ops[k].add(row.op)
            tot += int(row.windows)
            progressed = True
            if tot >= 18_000:
                break
        assert progressed
    # B ----------------------------------------------------------------------
    # Panasonic: one cell -> train only.
    # NASA Battery: smallest cell of each experiment folder except folder 2
    #   (B0025-B0028 have the known column-name shift -> kept out of val).
    nb = groups[groups.dataset == "NASABATT"]
    for cond, s in nb.groupby("condition"):
        if cond.startswith("2."):
            continue
        s = s.sort_values(["windows", "group_id"])
        val[s.group_id.iloc[0]] = f"NASA Battery unseen cell (smallest of folder '{cond}')"
    # KAMP-9: train-folder packs with <= 1,200 windows in a seeded order until >= 2,500 windows,
    #         plus one OK and one NG pack of the test folder (2021 tests)
    kp = groups[(groups.dataset == "KAMP9") & groups.group_id.str.match(r"KAMP9:pack1\d{3}$")
                & (groups.windows <= 1_200)]
    kp = kp.sort_values("group_id")
    kp = kp.iloc[rng.permutation(len(kp))]
    tot = 0
    for _, row in kp.iterrows():
        if tot >= 2_500:
            break
        val[row.group_id] = "KAMP-9 unseen pack (train folder, 2020-21)"
        tot += int(row.windows)
    val["KAMP9:pack174"] = "KAMP-9 unseen pack (test folder, OK; Test03 chg + Test04 dchg)"
    val["KAMP9:pack756"] = "KAMP-9 unseen pack (test folder, NG; Test07 dchg)"
    # HIRF: the smallest flight (whole file). Pack identity across flights/sets unknown.
    h = groups[groups.dataset == "HIRF"].sort_values(["windows", "group_id"])
    val[h.group_id.iloc[0]] = "HIRF single flight (pack identity across flights unknown -> likely same packs)"
    # v2 (review 2026-11-11) — appended after all random picks so v1 choices are unchanged
    val["IMS:2nd"] = "IMS smallest test held out whole (largest R source); evaluated on an evenly spaced subset"
    val["XJTU:Bearing3_5"] = "XJTU smallest bearing of 40Hz10kN (unseen bearing; third operating condition)"
    val["HIRF:Set6:HIRF76"] = "HIRF second flight held out whole (smallest flight outside Set1)"
    return val


# Held-out groups whose windows are only partly evaluated: {group_id: n evaluated windows}.
# The whole group stays out of train; the remaining windows are unused.
EVAL_CAP = {"IMS:2nd": 6_000, "XJTU:Bearing1_5": 4_000, "XJTU:Bearing2_4": 4_000, "XJTU:Bearing3_5": 4_000,
            "HIRF:Set1:HIRF5": 5_000, "HIRF:Set6:HIRF76": 5_000}
VAL_KIND = {"IMS": "unseen_test_run(same rig)", "XJTU": "unseen_bearing", "PHM09": "new_run(entity_unknown)",
            "BOSCH": "new_run_same_machine", "NASAMILL": "unseen_insert", "CNCMILL": "new_workpiece_run(tool_unknown)",
            "HIRF": "new_flight(packs_likely_same)", "NASABATT": "unseen_cell", "KAMP9": "unseen_pack"}


def _natkey(path):
    m = re.search(r"(\d+)(?=\.parquet$)", path)
    return int(m.group(1)) if m else -1


def evaluated_subset(vg, n):
    """Evenly spaced windows over the group ordered by (channel, file number, file, segment, row)."""
    if n is None or n >= len(vg):
        return vg
    o = vg.assign(_k=vg.file.map(_natkey)).sort_values(["col", "_k", "file", "seg_key", "row_start"])
    pos = np.unique(np.round(np.linspace(0, len(o) - 1, n)).astype(int))
    assert len(pos) == n
    return o.iloc[pos].drop(columns="_k")


def main():
    MAN.mkdir(parents=True, exist_ok=True)
    ctx = {"phm09": pd.read_csv(HERE / "outputs" / "phm09_runs.csv")}
    ctx["kamp9_pack"], kamp_notes = kamp9_pack_of_file()
    dsh = pd.read_csv(HERE / "outputs" / "downstream_overlap_detail.csv", dtype={"pretrain_hash": str})
    dsh_hashes = set(np.array(dsh.pretrain_hash.astype("uint64")).tolist()) if len(dsh) else set()
    cols = ["field", "dataset", "file", "seg_key", "col", "piece_start", "w_idx", "row_start", "hash"]
    win = {}
    for f, keys in FIELDS.items():
        for k in keys:
            d = pd.read_parquet(IDX / f"{k}.parquet", columns=cols)
            win[k] = add_groups(d, k, ctx)
    allw = pd.concat(win.values(), ignore_index=True)
    allw["window_uid"] = (allw.dataset + "|" + allw.file + "|" + allw.seg_key + "|" + allw.col + "|"
                          + allw.piece_start.astype(str) + "|" + allw.w_idx.astype(str))
    assert allw.window_uid.is_unique

    groups = (allw.groupby(["field", "dataset", "group_id"])
              .agg(windows=("hash", "size"), entities=("entity_id", "nunique"), runs=("run_id", "nunique"),
                   files=("file", "nunique"), channels=("col", "nunique"), condition=("condition", "first"))
              .reset_index())
    val = choose_val(groups)
    groups["val"] = groups.group_id.isin(val)
    groups["val_reason"] = groups.group_id.map(val).fillna("")
    groups.to_csv(HERE / "outputs" / "groups.csv", index=False)

    summary = {"seed": SEED, "n_train_target": N_TRAIN, "kamp9_serial_notes": kamp_notes,
               "not_in_field": NOT_IN_FIELD, "fields": {}}
    vg_rows = []
    for f, keys in FIELDS.items():
        w = allw[allw.field == f].copy()
        w["split"] = np.where(w.group_id.isin(val), "val", "train_candidate")
        v = w[w.split == "val"]
        t = w[w.split == "train_candidate"]
        # content duplicates
        vset = set(v.hash.to_numpy().tolist())
        cross = t.hash.isin(vset)
        dup_in_train = t.hash.duplicated(keep="first") & ~cross
        dsh_hit = t.hash.isin(dsh_hashes)
        assert not v.hash.isin(dsh_hashes).any(), "validation window matches a downstream record"
        v_dup = v.hash.duplicated(keep="first")
        cand = t[~cross & ~dup_in_train & ~dsh_hit]
        v_u = v[~v_dup]
        v_held = v_u
        v_u = pd.concat([evaluated_subset(x, EVAL_CAP.get(gid)) for gid, x in v_held.groupby("group_id", sort=True)])
        v_u = v_u.assign(val_kind=v_u.dataset.map(VAL_KIND))
        # proportional exact allocation
        cnt = cand.groupby("dataset").size()
        if len(cand) < N_TRAIN:
            raise SystemExit(f"{f}: only {len(cand):,} unique train candidates (< {N_TRAIN:,}); short by {N_TRAIN - len(cand):,}")
        quota = cnt / cnt.sum() * N_TRAIN
        base = np.floor(quota).astype(int)
        rem = N_TRAIN - base.sum()
        base[(quota - base).sort_values(ascending=False).index[:rem]] += 1
        rng = np.random.default_rng(SEED + "RMB".index(f))
        pick = []
        for ds in sorted(base.index):
            idx = cand.index[cand.dataset == ds].to_numpy()
            pick.append(np.sort(rng.choice(idx, size=int(base[ds]), replace=False)))
        tr = cand.loc[np.concatenate(pick)]
        keep = ["field", "dataset", "group_id", "entity_id", "run_id", "file", "seg_key", "col",
                "piece_start", "w_idx", "row_start", "window_uid", "hash"]
        tr[keep].assign(split="train").to_parquet(MAN / f"{f}_train.parquet", index=False)
        v_u[keep + ["val_kind"]].assign(split="val").to_parquet(MAN / f"{f}_val.parquet", index=False)
        share = lambda s: (s / s.sum()).round(4).to_dict()
        summary["fields"][f] = {
            "all_windows": int(len(w)),
            "all_by_dataset": w.groupby("dataset").size().to_dict(),
            "distinct_content_windows": int(w.hash.nunique()),
            "distinct_content_by_dataset": w.drop_duplicates("hash").groupby("dataset").size().to_dict(),
            "val_upper_bound_unique": int(w.hash.nunique() - N_TRAIN),
            "val_groups": int(v.group_id.nunique()), "val_windows": int(len(v)),
            "heldout_windows_unique": int(len(v_held)), "heldout_unused_windows": int(len(v_held) - len(v_u)),
            "val_duplicate_content_dropped": int(v_dup.sum()), "val_windows_unique": int(len(v_u)),
            "val_by_dataset": v_u.groupby("dataset").size().to_dict(),
            "train_candidate_windows": int(len(t)),
            "train_dropped_same_content_as_val": int(cross.sum()),
            "train_dropped_duplicate_content": int(dup_in_train.sum()),
            "train_dropped_downstream_match": int(dsh_hit.sum()),
            "train_unique_candidates": int(len(cand)),
            "train_candidates_by_dataset": cnt.to_dict(),
            "train_selected": int(len(tr)), "train_selected_by_dataset": tr.groupby("dataset").size().to_dict(),
            "share_all": share(w.groupby("dataset").size()),
            "share_train_candidates": share(cnt), "share_train_selected": share(tr.groupby("dataset").size()),
            "share_val": share(v_u.groupby("dataset").size()),
            "max_single_group_share_of_val": float(v_u.groupby("group_id").size().max() / len(v_u)),
            "max_single_group_id": str(v_u.groupby("group_id").size().idxmax()),
            "surplus_over_1M": int(len(cand) - N_TRAIN),
        }
        for gid, n in v.groupby("group_id").size().items():
            vg_rows.append(dict(field=f, group_id=gid, windows_heldout=int(n),
                                windows_evaluated=int((v_u.group_id == gid).sum()),
                                eval_cap=EVAL_CAP.get(gid, ""), val_kind=VAL_KIND[gid.split(":")[0]], reason=val[gid]))
        print(f, json.dumps({k: summary["fields"][f][k] for k in
              ("all_windows", "val_groups", "val_windows_unique", "train_unique_candidates", "surplus_over_1M",
               "max_single_group_share_of_val", "max_single_group_id")}), flush=True)
    pd.DataFrame(vg_rows).to_csv(MAN / "val_groups.csv", index=False)
    (MAN / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=int))


if __name__ == "__main__":
    main()
