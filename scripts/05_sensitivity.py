#!/usr/bin/env python3
"""
05_sensitivity.py

Sensitivity analyses of the main two-axis model, each changing one thing:
  S1  ADNC and Lewy as categorical factors (joint Wald tests, tests of linearity)
  S2  amygdala-predominant Lewy cases excluded
  S3  amygdala-predominant indicator added
  S4  LATE-NC added, in participants with a known stage (and same subset without it)
  S5  hippocampal sclerosis, infarcts, CAA and arteriolosclerosis added (and same subset without them)
  S6  field strength (3T vs 1.5T) added (and same subset without it)
MRI within 5 years of death and the ADNC x interval term are run with 02_main_model.py.

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402


def base_cov(fam):
    return ["Sex_F" if c.startswith("C(Sex") else c for c in U.covariates_for(fam)]


def run_model(d, name, preds, terms, extra=(), joint=None, nonlin=None):
    """preds: predictor columns (besides covariates); terms: {label: column}
    reported with t tests; joint: {label: [cols]} Wald F; nonlin: same for
    linearity tests. Returns region results with BH q per family x label."""
    rows = []
    for fam in U.FAMILIES:
        cols, labels = U.regions_for(d, fam)
        xcols = list(preds) + base_cov(fam) + list(extra)
        for col, lab in zip(cols, labels):
            sub = d[[col] + xcols].dropna()
            y = sub[col].to_numpy(float); sd = y.std(ddof=1)
            X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in xcols])
            names = ["c"] + xcols
            fit = U.fit_ols(X, y, names)
            r = {"analysis": name, "family": fam, "region": lab, "N": len(sub)}
            for l, c in terms.items():
                j = names.index(c); b = fit.beta[j]; se = np.sqrt(fit.cov[j, j]); t = b / se
                r.update({f"bstd_{l}": b / sd, f"p_{l}": U.student_t_sf(abs(t), fit.df_resid)})
            for grp in (joint or {}), (nonlin or {}):
                for l, cs in grp.items():
                    R = np.zeros((len(cs), len(names)))
                    for i, c in enumerate(cs):
                        R[i, names.index(c)] = 1
                    r[f"p_{l}"] = U.wald_f(fit, R)[3]
            rows.append(r)
    res = pd.DataFrame(rows)
    labs = [c[2:] for c in res.columns if c.startswith("p_")]
    for fam in U.FAMILIES:
        m = res.family == fam
        for l in labs:
            res.loc[m, f"q_{l}"] = U.fdr_bh(res.loc[m, f"p_{l}"].to_numpy())
    return res


def summarise(res):
    labs = [c[2:] for c in res.columns if c.startswith("q_")]
    out = []
    for (a, fam), g in res.groupby(["analysis", "family"], sort=False):
        r = {"analysis": a, "family": fam, "N": int(g.N.median()), "n_regions": len(g)}
        for l in labs:
            if g[f"q_{l}"].notna().any():
                r[f"{l}_sig"] = int((g[f"q_{l}"] < CFG.FDR_ALPHA).sum())
        out.append(r)
    return pd.DataFrame(out)


def main():
    _, d = U.load_data()
    d = d.copy()
    d["Sex_F"] = (d["Sex"] == 2).astype(int)
    d["ADNC_c"] = d["NPADNC"] - d["NPADNC"].mean()
    d["LEWY_c"] = d["NACCLEWY"] - d["NACCLEWY"].mean()
    d["ADNCxLEWY"] = d["ADNC_c"] * d["LEWY_c"]
    main_preds = ["ADNC_c", "LEWY_c", "ADNCxLEWY"]
    main_terms = {"ADNC": "ADNC_c", "LEWY": "LEWY_c", "INT": "ADNCxLEWY"}
    out = []

    # S0 reference (main model, same code path)
    out.append(run_model(d, "S0 main model", main_preds, main_terms))

    # S1 categorical
    d["A3"] = d["NPADNC"].clip(lower=1)                      # 0-1 merged -> 1
    for k in (2, 3):
        d[f"A_{k}"] = (d["A3"] == k).astype(float)
    for k in (1, 2, 3):
        d[f"L_{k}"] = (d["NACCLEWY"] == k).astype(float)
    d["A_lin"] = d["A3"].astype(float); d["L_lin"] = d["NACCLEWY"].astype(float)
    cat_preds = ["A_2", "A_3", "L_1", "L_2", "L_3"]
    out.append(run_model(d, "S1 categorical", cat_preds, {},
                         joint={"ADNC_joint": ["A_2", "A_3"], "LEWY_joint": ["L_1", "L_2", "L_3"]}))
    # departure from linearity: linear score + deviation dummies (nested)
    out.append(run_model(d, "S1b linearity test", ["A_lin", "A_3", "L_lin", "L_2", "L_3"], {},
                         nonlin={"ADNC_nonlin": ["A_3"], "LEWY_nonlin": ["L_2", "L_3"]}))

    # S2 amygdala-predominant excluded (re-centre axes in the subset)
    s = d[d["AmygPred"] == 0].copy()
    s["ADNC_c"] = s["NPADNC"] - s["NPADNC"].mean(); s["LEWY_c"] = s["NACCLEWY"] - s["NACCLEWY"].mean()
    s["ADNCxLEWY"] = s["ADNC_c"] * s["LEWY_c"]
    out.append(run_model(s, "S2 amygdala-predominant excluded", main_preds, main_terms))

    # S3 amygdala-predominant indicator
    out.append(run_model(d, "S3 + amygdala-predominant term", main_preds + ["AmygPred"],
                         {**main_terms, "AMYG": "AmygPred"}))

    # S4 LATE-NC
    s = d[d["LATE_any"].notna()].copy()
    out.append(run_model(s, "S4a LATE subset, no LATE term", main_preds, main_terms))
    out.append(run_model(s, "S4b LATE subset, + LATE-NC", main_preds + ["LATE_any"],
                         {**main_terms, "LATE": "LATE_any"}))

    # S5 co-pathologies
    cp = ["HS", "Infarct", "CAA", "Arterio"]
    s = d.dropna(subset=cp).copy()
    out.append(run_model(s, "S5a copath subset, no copath terms", main_preds, main_terms))
    out.append(run_model(s, "S5b copath subset, + HS, infarct, CAA, arterio", main_preds + cp,
                         {**main_terms, "HS": "HS", "INF": "Infarct", "CAA": "CAA", "ART": "Arterio"}))

    # S6 scanner field strength
    s = d[d["Field3T"].notna()].copy()
    out.append(run_model(s, "S6a field subset, no field term", main_preds, main_terms))
    out.append(run_model(s, "S6b field subset, + field strength (3T vs 1.5T)", main_preds + ["Field3T"],
                         {**main_terms, "FIELD": "Field3T"}))

    res = pd.concat(out, ignore_index=True)
    summ = summarise(res)
    path = CFG.RESULTS_DIR / "05_sensitivity.xlsx"
    with pd.ExcelWriter(path) as w:
        summ.to_excel(w, sheet_name="summary", index=False)
        res.to_excel(w, sheet_name="all_regions", index=False)
    pd.set_option("display.width", 250)
    print(summ.fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
