#!/usr/bin/env python3
"""
00_prepare_data.py

Builds the analysis cache used by all other scripts.
  --extra   pulls arteriolosclerosis (NACCARTE) per participant from the extra NACC file
  --build   reads the cohort sheets, merges extra variables, derives analysis variables
            (groups, amygdala-predominant Lewy, LATE-NC stage, TDP-43, hippocampal
            sclerosis, infarcts, CAA, arteriolosclerosis, field strength)
  --flow    writes the cohort derivation counts

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG   # noqa: E402

GROUP_LABELS = {"Pure_AD": "AD-predominant", "Pure_LBD": "LBD-predominant",
                "Mixed_Low": "Mixed-Low", "Mixed_Intermediate": "Mixed-Intermediate",
                "Mixed_High": "Mixed-High"}
GROUP_ORDER = ["AD-predominant", "Mixed-Low", "Mixed-Intermediate", "Mixed-High", "LBD-predominant"]


def step_extra():
    d = pd.read_excel(CFG.EXTRA_XLSX, sheet_name="P0_MRI_NP", engine="openpyxl",
                      usecols=lambda c: c in ("NACCID", "NACCARTE"))
    chk = d.groupby("NACCID")["NACCARTE"].nunique()
    print("NACCIDs:", d.NACCID.nunique(), "| with >1 distinct NACCARTE:", int((chk > 1).sum()))
    d = d.drop_duplicates("NACCID")
    CFG.CACHE_DIR.mkdir(exist_ok=True)
    d.to_csv(CFG.CACHE_DIR / "extra_np.csv", index=False)
    print("saved", len(d))


def late_nc(d):
    """LATE-NC stage following the consensus criteria (Nelson et al., 2019):
    stage 3: amygdala+ AND (hippocampus+ OR entorhinal/inf temporal+) AND neocortex+
    stage 2: amygdala+ AND (hippocampus+ OR entorhinal/inf temporal+)
    stage 1: amygdala+ only
    stage 0: amygdala assessed, all assessed regions negative
    non-conforming (amygdala-, downstream+) and unstageable (amygdala not
    assessed, downstream+) -> NaN.   8/9 = not assessed."""
    b, c, dd, e = (d[x].where(d[x].isin([0, 1])) for x in ("NPTDPB", "NPTDPC", "NPTDPD", "NPTDPE"))
    st = pd.Series(np.nan, index=d.index)
    st[(b == 1) & ((c == 1) | (dd == 1)) & (e == 1)] = 3
    st[(b == 1) & ((c == 1) | (dd == 1)) & st.isna()] = 2
    st[(b == 1) & st.isna()] = 1
    neg = (b == 0) & ((c == 0) | c.isna()) & ((dd == 0) | dd.isna()) & ((e == 0) | e.isna())
    st[neg] = 0
    anypos = (b == 1) | (c == 1) | (dd == 1) | (e == 1)
    any_ = pd.Series(np.nan, index=d.index)
    any_[anypos] = 1
    any_[~anypos & b.notna()] = 0
    return st, any_


def derive(d):
    d = d.copy()
    d["Group"] = pd.Categorical(d["NP5_v2"].map(GROUP_LABELS), GROUP_ORDER)
    d["AmygPred"] = (d["NPLBOD"] == 4).astype(int)
    d["LATE_stage"], d["TDP_any"] = late_nc(d)
    d["LATE_any"] = (d["LATE_stage"] >= 1).astype(float).where(d["LATE_stage"].notna())
    d["HS"] = d["NPHIPSCL"].map({0: 0, 1: 1, 2: 1, 3: 1})
    d["Infarct"] = d["NACCINF"].map({0: 0, 1: 1})
    d["CAA"] = d["NACCAMY"].where(d["NACCAMY"].isin([0, 1, 2, 3]))
    if "NACCARTE" in d:
        d["Arterio"] = d["NACCARTE"].where(d["NACCARTE"].isin([0, 1, 2, 3]))
    d["Field3T"] = d["MRIFIELD"].map({1: 0, 2: 1})
    d["MRI_to_death_years"] = d["days_to_death"] / 365.25
    return d


def step_build():
    d82 = pd.read_excel(CFG.DATA_XLSX, sheet_name=CFG.SHEET_82, engine="openpyxl")
    d32 = pd.read_excel(CFG.DATA_XLSX, sheet_name=CFG.SHEET_32, engine="openpyxl")
    if "NACCID" not in d32:                       # 32-VOI sheet has no NACCID: map via PTID
        d32 = d32.merge(d82[["PTID", "NACCID"]], on="PTID", how="left")
    extra = pd.read_csv(CFG.CACHE_DIR / "extra_np.csv")
    out = {}
    for name, d in (("82", d82), ("32", d32)):
        n0 = len(d)
        d = d.merge(extra, on="NACCID", how="left")
        assert len(d) == n0, "merge changed row count"
        d = derive(d)
        d.to_pickle(CFG.CACHE_DIR / f"cohort_{name}VOI.pkl")
        out[name] = d
        print(f"{name}VOI: n={len(d)}  NACCID missing={d.NACCID.isna().sum()}  NACCARTE found={d['NACCARTE'].notna().sum()}")
    d = out["82"]
    print(d["Group"].value_counts().reindex(GROUP_ORDER).to_dict())
    for c in ["AmygPred", "LATE_stage", "LATE_any", "TDP_any", "HS", "Infarct", "CAA", "Arterio", "Field3T"]:
        print(f"  {c:10s}", d[c].value_counts(dropna=False).sort_index().to_dict())


def step_flow():
    """Flow chart counts from the full scan-level sheet (1,254 rows)."""
    keep = ("PTID", "selected_visit", "NPADNC", "NACCLEWY", "NP5_v2")
    d = pd.read_excel(CFG.DATA_XLSX, sheet_name="data_naccMRINPFS", engine="openpyxl",
                      usecols=lambda c: c in keep)
    rows = [("MRI sessions with paired neuropathology", len(d), d.PTID.nunique())]
    s = d[d.selected_visit == 1]
    rows.append(("Scan nearest death retained (unique participants)", len(s), s.PTID.nunique()))
    a = s[s.NPADNC.isin([0, 1, 2, 3])]
    rows.append((f"Excluded: missing/incomplete ADNC (n={len(s)-len(a)})", len(a), a.PTID.nunique()))
    b = a[a.NACCLEWY.isin([0, 1, 2, 3])]
    rows.append((f"Excluded: invalid/unlocalizable Lewy code (n={len(a)-len(b)})", len(b), b.PTID.nunique()))
    c = b[~(b.NACCLEWY.isin([0, 1]) & b.NPADNC.isin([0, 1]))]
    rows.append((f"Excluded: low/absent ADNC and no cortical Lewy (n={len(b)-len(c)})", len(c), c.PTID.nunique()))
    qc = len(CFG.QC_EXCLUDE_IDS)
    rows.append((f"Excluded: failed MRI segmentation QC (n={qc})", len(c) - qc, len(c) - qc))
    f = pd.DataFrame(rows, columns=["step", "rows", "participants"])
    f.to_csv(CFG.CACHE_DIR / "flow_counts.csv", index=False)
    print(f.to_string(index=False))
    print("group check (before QC):", c.NP5_v2.value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--flow", action="store_true")
    a = ap.parse_args()
    if a.flow: step_flow()
    if a.extra: step_extra()
    if a.build: step_build()
