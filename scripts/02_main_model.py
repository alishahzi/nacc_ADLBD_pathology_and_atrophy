#!/usr/bin/env python3
"""
02_main_model.py

Main two-axis model, one ordinary least squares fit per region:

    measure ~ ADNC_c * Lewy_c + age at MRI + sex + MRI-to-death interval [+ ICV]

ADNC and Lewy stages are mean-centred; ICV enters for volumes only.
Benjamini-Hochberg FDR across all regions, per measure family and term.
Reports raw and standardised coefficients (beta / SD of the measure) with 95% CI,
and variance inflation factors.

  python scripts/02_main_model.py                   # main model
  python scripts/02_main_model.py --max-years 5     # MRI within 5 years of death
  python scripts/02_main_model.py --adnc-interval   # adds ADNC x MRI-to-death interval

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root (config, common)
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402

TERMS = {"ADNC": "ADNC_c", "LEWY": "LEWY_c", "INT": "ADNCxLEWY"}
ADNC_INTERVAL = False          # set by --adnc-interval


def t_crit(dof, alpha=0.05):
    """Two-sided critical t via bisection on utils.student_t_sf (no scipy)."""
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if U.student_t_sf(mid, dof) > alpha:   # utils returns two-sided p
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def prep(df):
    df = df[df["NPADNC"].isin([0, 1, 2, 3]) & df["NACCLEWY"].isin([0, 1, 2, 3])].copy()
    df["Sex_F"] = (df["Sex"] == 2).astype(int)
    df["ADNC_c"] = df["NPADNC"] - df["NPADNC"].mean()
    df["LEWY_c"] = df["NACCLEWY"] - df["NACCLEWY"].mean()
    df["ADNCxLEWY"] = df["ADNC_c"] * df["LEWY_c"]
    df["INTV_c"] = df["MRI_to_death_years"] - df["MRI_to_death_years"].mean()
    df["ADNCxINTV"] = df["ADNC_c"] * df["INTV_c"]
    return df


def design_cols(family):
    cov = []
    for c in U.covariates_for(family):
        cov.append("Sex_F" if c.startswith("C(Sex") else c)
    x = ["ADNC_c", "LEWY_c", "ADNCxLEWY"] + cov
    if ADNC_INTERVAL:
        x.append("ADNCxINTV")
    return x


def terms():
    t = dict(TERMS)
    if ADNC_INTERVAL:
        t["ADNCxINTV"] = "ADNCxINTV"
    return t


def fit_region(df, ycol, xcols):
    sub = df[[ycol] + xcols].dropna()
    y = sub[ycol].to_numpy(float)
    X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in xcols])
    names = ["Intercept"] + xcols
    fit = U.fit_ols(X, y, names)
    tc = t_crit(fit.df_resid)
    sd_y = float(np.std(y, ddof=1))
    r2 = 1 - (fit.resid @ fit.resid) / np.sum((y - y.mean()) ** 2)
    out = {"N": len(sub), "R2": r2}
    for lab, col in terms().items():
        j = names.index(col)
        b = float(fit.beta[j]); se = float(np.sqrt(fit.cov[j, j]))
        t = b / se; p = U.student_t_sf(abs(t), fit.df_resid)   # two-sided
        out.update({f"beta_{lab}": b, f"se_{lab}": se, f"t_{lab}": t, f"p_{lab}": p,
                    f"bstd_{lab}": b / sd_y,
                    f"bstd_lo_{lab}": (b - tc * se) / sd_y,
                    f"bstd_hi_{lab}": (b + tc * se) / sd_y})
    return out


def vif_table(df, xcols):
    rows = []
    X = df[xcols].dropna()
    for c in xcols:
        others = [o for o in xcols if o != c]
        A = np.column_stack([np.ones(len(X))] + [X[o].to_numpy(float) for o in others])
        y = X[c].to_numpy(float)
        f = U.fit_ols(A, y, ["I"] + others)
        r2 = 1 - (f.resid @ f.resid) / np.sum((y - y.mean()) ** 2)
        rows.append({"variable": c, "VIF": 1 / (1 - r2) if r2 < 1 else np.inf})
    return pd.DataFrame(rows)


def run(atlas):
    df32, df82 = U.load_data()
    df = prep(df82 if atlas == 82 else df32)
    res = []
    for fam in U.FAMILIES:
        cols, labels = U.regions_for(df, fam)
        xcols = design_cols(fam)
        for c, lab in zip(cols, labels):
            r = fit_region(df, c, xcols)
            r.update(family=fam, region=lab, column=c)
            res.append(r)
    res = pd.DataFrame(res)
    for fam in U.FAMILIES:                       # flat BH per family x term
        m = res["family"] == fam
        for lab in terms():
            res.loc[m, f"q_{lab}"] = U.fdr_bh(res.loc[m, f"p_{lab}"].to_numpy())
    summary = (res.groupby("family")
                  .agg(n_regions=("region", "size"),
                       ADNC_sig=("q_ADNC", lambda s: int((s < CFG.FDR_ALPHA).sum())),
                       LEWY_sig=("q_LEWY", lambda s: int((s < CFG.FDR_ALPHA).sum())),
                       INT_sig=("q_INT", lambda s: int((s < CFG.FDR_ALPHA).sum())),
                       min_q_LEWY=("q_LEWY", "min"), min_q_INT=("q_INT", "min"),
                       **({"ADNCxINTV_sig": ("q_ADNCxINTV", lambda s: int((s < CFG.FDR_ALPHA).sum())),
                           "min_q_ADNCxINTV": ("q_ADNCxINTV", "min")} if ADNC_INTERVAL else {}))
                  .reindex(U.FAMILIES).reset_index())
    vif = vif_table(df, design_cols("GMV"))
    return df, res, summary, vif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", type=int, default=CFG.ATLAS_PRIMARY, choices=[82, 32])
    ap.add_argument("--icv", choices=["covariate", "ratio"], default=CFG.ICV_METHOD)
    ap.add_argument("--max-years", type=float, default=CFG.MRI_DEATH_MAX_YEARS)
    ap.add_argument("--drop-icv-outliers", action="store_true", default=CFG.EXCLUDE_ICV_OUTLIERS)
    ap.add_argument("--adnc-interval", action="store_true")
    ap.add_argument("--no-qc", action="store_true", help="keep the 2 QC-failed scans (full 489)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    CFG.ICV_METHOD, CFG.MRI_DEATH_MAX_YEARS, CFG.EXCLUDE_ICV_OUTLIERS = a.icv, a.max_years, a.drop_icv_outliers
    if a.no_qc:
        CFG.APPLY_QC_EXCLUSIONS = False
    global ADNC_INTERVAL
    ADNC_INTERVAL = a.adnc_interval

    df, res, summary, vif = run(a.atlas)
    tag = a.tag or (f"{a.atlas}VOI_icv-{a.icv}"
                    + (f"_max{a.max_years:g}y" if a.max_years else "")
                    + ("_noICVout" if a.drop_icv_outliers else "")
                    + ("_noQC_n489" if a.no_qc else "")
                    + ("_ADNCxInterval" if a.adnc_interval else ""))
    CFG.RESULTS_DIR.mkdir(exist_ok=True)
    out = CFG.RESULTS_DIR / f"02_main_model_{tag}.xlsx"
    settings = pd.DataFrame({"setting": ["atlas", "ICV method", "FDR", "MRI-to-death max (y)",
                                         "QC exclusions applied", "N", "data file"],
                             "value": [a.atlas, a.icv, "BH across all regions per family x term",
                                       a.max_years, CFG.APPLY_QC_EXCLUSIONS, len(df), CFG.DATA_XLSX.name]})
    with pd.ExcelWriter(out) as w:
        summary.to_excel(w, sheet_name="summary_counts", index=False)
        res.sort_values(["family", "q_ADNC"]).to_excel(w, sheet_name="all_regions", index=False)
        res[res.q_ADNC < CFG.FDR_ALPHA].sort_values(["family", "q_ADNC"]).to_excel(w, sheet_name="ADNC_sig", index=False)
        vif.to_excel(w, sheet_name="VIF", index=False)
        settings.to_excel(w, sheet_name="settings", index=False)
    print(f"[{tag}] N={len(df)}  ->  {out.name}")
    print(summary.to_string(index=False))
    return res


if __name__ == "__main__":
    main()
