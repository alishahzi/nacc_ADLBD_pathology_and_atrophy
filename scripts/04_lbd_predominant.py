#!/usr/bin/env python3
"""
04_lbd_predominant.py

LBD-predominant compared with AD-predominant and with Mixed-High, one model per
region and comparison:

    measure ~ group + age at MRI + sex + MRI-to-death interval [+ ICV]

HC3 robust standard errors (unequal group sizes). Estimates are LBD-predominant
minus comparator; d = adjusted difference / pooled SD.
Benjamini-Hochberg FDR across all regions per measure family and comparison.

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402

COMPARATORS = ["AD-predominant", "Mixed-High"]


def main():
    _, d = U.load_data()
    d = d.copy(); d["Sex_F"] = (d["Sex"] == 2).astype(int)
    res = []
    for comp in COMPARATORS:
        s = d[d["Group"].isin(["LBD-predominant", comp])].copy()
        s["LBD"] = (s["Group"] == "LBD-predominant").astype(float)
        for fam in U.FAMILIES:
            cols, labels = U.regions_for(s, fam)
            cov = ["Sex_F" if c.startswith("C(Sex") else c for c in U.covariates_for(fam)]
            for col, lab in zip(cols, labels):
                sub = s[[col, "LBD"] + cov].dropna()
                y = sub[col].to_numpy(float)
                X = np.column_stack([np.ones(len(sub)), sub["LBD"], sub[cov].to_numpy(float)])
                fit = U.fit_ols_hc3(X, y, ["c", "LBD"] + cov)
                b = fit.beta[1]; se = np.sqrt(fit.cov[1, 1]); t = b / se
                a, c = y[sub["LBD"] == 1], y[sub["LBD"] == 0]
                sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(c) - 1) * c.var(ddof=1)) / (len(a) + len(c) - 2))
                res.append({"comparison": f"LBD-predominant vs {comp}", "family": fam, "region": lab,
                            "column": col, "n_LBD": len(a), "n_comp": len(c),
                            "diff": b, "se_HC3": se, "t": t, "p": U.student_t_sf(abs(t), fit.df_resid),
                            "d_adj": b / sp, "d_lo": (b - 1.96 * se) / sp, "d_hi": (b + 1.96 * se) / sp,
                            "cohens_d_raw": U.cohens_d(a, c)})
    res = pd.DataFrame(res)
    for (cmp_, fam), idx in res.groupby(["comparison", "family"]).groups.items():
        res.loc[idx, "q"] = U.fdr_bh(res.loc[idx, "p"].to_numpy())
    summ = (res.groupby(["comparison", "family"])
               .agg(n_regions=("region", "size"),
                    sig=("q", lambda s: int((s < CFG.FDR_ALPHA).sum())),
                    sig_LBD_larger=("q", lambda s: 0), min_q=("q", "min")).reset_index())
    for i, r in summ.iterrows():
        m = (res.comparison == r.comparison) & (res.family == r.family) & (res.q < CFG.FDR_ALPHA)
        summ.loc[i, "sig_LBD_larger"] = int((res.loc[m, "diff"] > 0).sum())
    out = CFG.RESULTS_DIR / "04_lbd_predominant_comparisons.xlsx"
    with pd.ExcelWriter(out) as w:
        summ.to_excel(w, sheet_name="summary", index=False)
        res.sort_values(["comparison", "family", "q"]).to_excel(w, sheet_name="all_regions", index=False)
        res[res.q < CFG.FDR_ALPHA].sort_values(["comparison", "family", "q"]).to_excel(w, sheet_name="sig", index=False)
    print(summ.to_string(index=False))
    print(res[res.q < CFG.FDR_ALPHA][["comparison", "family", "region", "d_adj", "q"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
