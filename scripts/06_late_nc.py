#!/usr/bin/env python3
"""
06_late_nc.py

LATE-NC subset analyses:
  1. Participants with a LATE-NC stage compared with those without one
     (demographics, year of death, Neuropathology Form version, MRI-to-death
     interval, ADNC and Lewy body distribution).
  2. Regional estimates of LATE-NC (any stage vs stage 0) from the main model
     in the staged subset, with ADNC estimates before and after adjustment.
  3. ADNC estimates in the staged and unstaged subsets, and a test of whether
     the ADNC association differs between them (ADNC x subset term).

Same covariates and FDR procedure as the main model.

  python scripts/06_late_nc.py

Developed by: Shahzad Ali
Last modified: 2026-12-28
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root (config, common)
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402

GROUPS = {"Pure_AD": "AD-predominant", "Mixed_Low": "Mixed-Low", "Mixed_Intermediate": "Mixed-Intermediate",
          "Mixed_High": "Mixed-High", "Pure_LBD": "LBD-predominant"}


def t_crit(dof, alpha=0.05):
    return stats.t.ppf(1 - alpha / 2, dof)


def prep(d):
    d = d.copy()
    d["Sex_F"] = (d["Sex"] == 2).astype(int)
    d["ADNC_c"] = d["NPADNC"] - d["NPADNC"].mean()
    d["LEWY_c"] = d["NACCLEWY"] - d["NACCLEWY"].mean()
    d["ADNCxLEWY"] = d["ADNC_c"] * d["LEWY_c"]
    d["Staged"] = d["LATE_stage"].notna().astype(int)
    d["ADNCxStaged"] = d["ADNC_c"] * (d["Staged"] - d["Staged"].mean())
    tdp_assessed = d[["NPTDPB", "NPTDPC", "NPTDPD", "NPTDPE"]].isin([0, 1]).any(axis=1)
    d["LATE_status"] = np.where(d["Staged"] == 1, "Staged",
                                np.where(tdp_assessed, "TDP-43 assessed, not stageable", "TDP-43 not assessed"))
    return d


# ------------------------------------------------------------- subset comparison --
def compare_subsets(d):
    a, b = d[d.Staged == 1], d[d.Staged == 0]
    rows = []

    def cont(label, col, median=False):
        x, y = a[col].dropna(), b[col].dropna()
        if median:
            f = lambda v: f"{v.median():.1f} [{v.quantile(.25):.1f}–{v.quantile(.75):.1f}]"
            p = stats.mannwhitneyu(x, y).pvalue; test = "Mann-Whitney"
        else:
            f = lambda v: f"{v.mean():.1f} ({v.std():.1f})"
            p = stats.ttest_ind(x, y, equal_var=False).pvalue; test = "Welch t"
        rows.append({"Variable": label, "Level": "", "Staged": f(x), "Not staged": f(y), "p": p, "test": test})

    def cat(label, s):
        tab = pd.crosstab(s, d["Staged"])
        p = stats.chi2_contingency(tab)[1] if tab.shape[0] > 1 else np.nan
        for i, lev in enumerate(tab.index):
            n1, n0 = tab.loc[lev, 1], tab.loc[lev, 0]
            rows.append({"Variable": label if i == 0 else "", "Level": str(lev),
                         "Staged": f"{n1} ({100 * n1 / tab[1].sum():.1f})",
                         "Not staged": f"{n0} ({100 * n0 / tab[0].sum():.1f})",
                         "p": p if i == 0 else np.nan, "test": "chi-square" if i == 0 else ""})

    rows.append({"Variable": "n", "Level": "", "Staged": str(len(a)), "Not staged": str(len(b)), "p": np.nan, "test": ""})
    cont("Age at death, y", "Age_death")
    cont("Age at MRI, y", "Age_MRI")
    cat("Sex", d["Sex"].map({1: "Male", 2: "Female"}))
    cont("Year of death", "death_year", median=True)
    cat("Neuropathology Form version", d["NPFORMVER"].map(lambda v: f"Version {int(v)}"))
    cont("MRI-to-death interval, y", "MRI_to_death_years")
    cat("ADNC", d["NPADNC"].map({0: "0 absent", 1: "1 low", 2: "2 intermediate", 3: "3 high"}))
    cat("Lewy body distribution", d["NACCLEWY"].map({0: "0 absent", 1: "1 brainstem", 2: "2 limbic", 3: "3 neocortical"}))
    cat("Group", d["Group"].map(GROUPS))
    cat("Reason not staged", d["LATE_status"])
    return pd.DataFrame(rows)


# ------------------------------------------------------------- regional models --
def fit_regions(d, name, preds, terms):
    rows = []
    for fam in U.FAMILIES:
        cols, labels = U.regions_for(d, fam)
        cov = ["Sex_F" if c.startswith("C(Sex") else c for c in U.covariates_for(fam)]
        xcols = list(preds) + cov
        for col, lab in zip(cols, labels):
            sub = d[[col] + xcols].dropna()
            y = sub[col].to_numpy(float); sd = y.std(ddof=1)
            X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in xcols])
            names = ["c"] + xcols
            fit = U.fit_ols(X, y, names)
            tc = t_crit(fit.df_resid)
            r = {"analysis": name, "family": fam, "region": lab, "N": len(sub)}
            for l, c in terms.items():
                j = names.index(c); b = fit.beta[j]; se = np.sqrt(fit.cov[j, j])
                r.update({f"bstd_{l}": b / sd, f"lo_{l}": (b - tc * se) / sd, f"hi_{l}": (b + tc * se) / sd,
                          f"p_{l}": U.student_t_sf(abs(b / se), fit.df_resid)})
            rows.append(r)
    res = pd.DataFrame(rows)
    for fam in U.FAMILIES:                       # BH FDR per family x term
        m = res.family == fam
        for l in terms:
            res.loc[m, f"q_{l}"] = U.fdr_bh(res.loc[m, f"p_{l}"].to_numpy())
    return res


def summarise(res, terms):
    out = []
    for (a, fam), g in res.groupby(["analysis", "family"], sort=False):
        r = {"analysis": a, "family": fam, "N": int(g.N.median()), "n_regions": len(g)}
        for l in terms:
            if f"q_{l}" in g and g[f"q_{l}"].notna().any():
                r[f"{l}_sig"] = int((g[f"q_{l}"] < CFG.FDR_ALPHA).sum())
                r[f"{l}_mean_bstd"] = g[f"bstd_{l}"].mean()
        out.append(r)
    return pd.DataFrame(out)


def main():
    _, d = U.load_data()
    d = prep(d[d["NPADNC"].isin([0, 1, 2, 3]) & d["NACCLEWY"].isin([0, 1, 2, 3])])
    main_preds = ["ADNC_c", "LEWY_c", "ADNCxLEWY"]
    terms = {"ADNC": "ADNC_c", "LEWY": "LEWY_c", "INT": "ADNCxLEWY"}

    comp = compare_subsets(d)

    s, u = d[d.Staged == 1], d[d.Staged == 0]
    res = pd.concat([
        fit_regions(d, "Full cohort", main_preds, terms),
        fit_regions(s, "Staged, no LATE-NC term", main_preds, terms),
        fit_regions(s, "Staged, + LATE-NC", main_preds + ["LATE_any"], {**terms, "LATE": "LATE_any"}),
        fit_regions(u, "Not staged", main_preds, terms),
        fit_regions(d, "Full cohort, + ADNC x staged", main_preds + ["Staged", "ADNCxStaged"],
                    {**terms, "STAGED": "Staged", "ADNCxSTAGED": "ADNCxStaged"}),
    ], ignore_index=True)
    allterms = list(terms) + ["LATE", "STAGED", "ADNCxSTAGED"]
    summ = summarise(res, allterms)

    late = res[res.analysis == "Staged, + LATE-NC"][["family", "region", "N", "bstd_LATE", "lo_LATE", "hi_LATE",
                                                     "p_LATE", "q_LATE"]]

    path = CFG.RESULTS_DIR / "06_late_nc.xlsx"
    with pd.ExcelWriter(path) as w:
        comp.to_excel(w, sheet_name="staged_vs_not", index=False)
        summ.to_excel(w, sheet_name="summary", index=False)
        late.to_excel(w, sheet_name="LATE_regional", index=False)
        res.to_excel(w, sheet_name="all_regions", index=False)
    pd.set_option("display.width", 250)
    print(comp.to_string(index=False))
    print(summ.round(3).fillna("").to_string(index=False))
    print("saved", path.name)


if __name__ == "__main__":
    main()
