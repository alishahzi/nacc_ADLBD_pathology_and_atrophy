#!/usr/bin/env python3
"""
07_centre_field.py

Main model with acquisition terms added, compared with the current model:
  M0  current main model
  M1  + field strength (1.5 T reference; 3 T; unknown as its own category)
  M2  + field strength + centre as a fixed effect (one indicator per centre)
  M3  + field strength + centre as a random intercept (linear mixed model, ML)

ADNC, Lewy and ADNC x Lewy estimates are standardised by the SD of the
measure; Benjamini-Hochberg FDR across all regions per family x term, as in
the main model. For M3 the centre variance share (ICC) is also reported.

  python scripts/07_centre_field.py

Developed by: Shahzad Ali
Last modified: 2026-12-28
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root (config, common)
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402

TERMS = {"ADNC": "ADNC_c", "LEWY": "LEWY_c", "INT": "ADNCxLEWY"}


def prep(d):
    d = d[d["NPADNC"].isin([0, 1, 2, 3]) & d["NACCLEWY"].isin([0, 1, 2, 3])].copy()
    d["Sex_F"] = (d["Sex"] == 2).astype(int)
    d["ADNC_c"] = d["NPADNC"] - d["NPADNC"].mean()
    d["LEWY_c"] = d["NACCLEWY"] - d["NACCLEWY"].mean()
    d["ADNCxLEWY"] = d["ADNC_c"] * d["LEWY_c"]
    # field strength: 1.5 T reference, 3 T, unknown/other codes as one category
    d["F_3T"] = (d["MRIFIELD"] == 2).astype(float)
    d["F_unk"] = (~d["MRIFIELD"].isin([1, 2])).astype(float)
    # centre indicators (largest centre as reference)
    d["Centre"] = d["NACCADC"].astype(int).astype(str)
    ref = d["Centre"].value_counts().index[0]
    cdum = pd.get_dummies(d["Centre"], prefix="C", dtype=float).drop(columns=f"C_{ref}")
    return pd.concat([d, cdum], axis=1), list(cdum.columns)


def fit_ols(sub, ycol, xcols):
    y = sub[ycol].to_numpy(float)
    X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in xcols])
    names = ["c"] + xcols
    fit = U.fit_ols(X, y, names)
    tc = stats.t.ppf(0.975, fit.df_resid)
    out = {}
    for l, c in TERMS.items():
        j = names.index(c); b = fit.beta[j]; se = np.sqrt(fit.cov[j, j])
        out[l] = (b, se, tc, U.student_t_sf(abs(b / se), fit.df_resid))
    return out


def fit_mixed(sub, ycol, xcols):
    """Random intercept for centre (ML). The outcome and continuous covariates are
    standardised before fitting for stable optimisation; pathology terms keep
    their units, so their coefficients are already in SD of the measure."""
    y = (sub[ycol] - sub[ycol].mean()) / sub[ycol].std(ddof=1)
    X = sub[xcols].astype(float).copy()
    for c in X.columns:
        if c not in TERMS.values() and X[c].nunique() > 2:
            X[c] = (X[c] - X[c].mean()) / X[c].std(ddof=1)
    X = sm.add_constant(X, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.MixedLM(y.to_numpy(float), X, groups=sub["Centre"].to_numpy()).fit(reml=False)
    z = stats.norm.ppf(0.975)
    sd = sub[ycol].std(ddof=1)
    out = {l: (m.params[c] * sd, m.bse[c] * sd, z, 2 * stats.norm.sf(abs(m.params[c] / m.bse[c])))
           for l, c in TERMS.items()}
    vc = float(m.cov_re.iloc[0, 0]); icc = vc / (vc + m.scale)
    return out, icc, bool(m.converged)


def main():
    _, d = U.load_data()
    d, cdum = prep(d)
    base = list(TERMS.values())
    models = {"M0 current": [], "M1 + field": ["F_3T", "F_unk"],
              "M2 + field + centre (fixed)": ["F_3T", "F_unk"] + cdum,
              "M3 + field + centre (random)": ["F_3T", "F_unk"]}
    rows = []
    for fam in U.FAMILIES:
        cols, labels = U.regions_for(d, fam)
        cov = ["Sex_F" if c.startswith("C(Sex") else c for c in U.covariates_for(fam)]
        for col, lab in zip(cols, labels):
            for mname, extra in models.items():
                xcols = base + cov + extra
                sub = d[[col, "Centre"] + xcols].dropna()
                sd = sub[col].std(ddof=1)
                r = {"model": mname, "family": fam, "region": lab, "N": len(sub)}
                if mname.startswith("M3"):
                    est, icc, conv = fit_mixed(sub, col, xcols)
                    r.update({"centre_ICC": icc, "converged": conv})
                else:
                    est = fit_ols(sub, col, xcols)
                for l, (b, se, crit, p) in est.items():
                    r.update({f"bstd_{l}": b / sd, f"lo_{l}": (b - crit * se) / sd,
                              f"hi_{l}": (b + crit * se) / sd, f"p_{l}": p})
                rows.append(r)
    res = pd.DataFrame(rows)
    for (mname, fam), g in res.groupby(["model", "family"]):     # BH FDR per model x family x term
        for l in TERMS:
            res.loc[g.index, f"q_{l}"] = U.fdr_bh(g[f"p_{l}"].to_numpy())

    summ = []
    for (mname, fam), g in res.groupby(["model", "family"], sort=False):
        r = {"model": mname, "family": fam, "N": int(g.N.median()), "n_regions": len(g)}
        for l in TERMS:
            r[f"{l}_sig"] = int((g[f"q_{l}"] < CFG.FDR_ALPHA).sum())
            r[f"min_q_{l}"] = g[f"q_{l}"].min()
        r["ADNC_mean_bstd"] = g["bstd_ADNC"].mean()
        if "centre_ICC" in g and g["centre_ICC"].notna().any():
            r["ICC_median"] = g["centre_ICC"].median()
            r["not_converged"] = int((~g["converged"].astype(bool)).sum())
        summ.append(r)
    summ = pd.DataFrame(summ)

    wide = res.pivot_table(index=["family", "region"], columns="model",
                           values=["bstd_ADNC", "q_ADNC"], sort=False)
    wide.columns = [f"{v}|{m}" for v, m in wide.columns]

    path = CFG.RESULTS_DIR / "07_centre_field.xlsx"
    with pd.ExcelWriter(path) as w:
        summ.to_excel(w, sheet_name="summary", index=False)
        wide.reset_index().to_excel(w, sheet_name="ADNC_by_model", index=False)
        res.to_excel(w, sheet_name="all_regions", index=False)
        d["Centre"].value_counts().rename_axis("centre").reset_index(name="n") \
            .assign(centre=lambda x: [f"Centre {i + 1}" for i in range(len(x))]) \
            .to_excel(w, sheet_name="centre_sizes", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).fillna("").to_string(index=False))
    print("saved", path.name)


if __name__ == "__main__":
    main()
