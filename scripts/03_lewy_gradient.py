#!/usr/bin/env python3
"""
03_lewy_gradient.py

Lewy pathology gradient at high ADNC (NPADNC = 3), three ordered groups:
none/brainstem, limbic/amygdala, neocortical. Per region:

    measure ~ Lewy linear contrast (-1, 0, +1) + age at MRI + sex + MRI-to-death [+ ICV]

Benjamini-Hochberg FDR across all regions per measure family. Also gives the
covariate-adjusted group means (HC3) used in Figure 4.

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402

ARMS = {0: "None/brainstem", 1: "None/brainstem", 2: "Limbic/amygdala", 3: "Neocortical"}
ARM_ORDER = ["None/brainstem", "Limbic/amygdala", "Neocortical"]


def main():
    _, d = U.load_data()
    d = d[d["NPADNC"] == 3].copy()
    d["Sex_F"] = (d["Sex"] == 2).astype(int)
    d["Arm"] = d["NACCLEWY"].map(ARMS)
    d["Lin"] = d["Arm"].map({ARM_ORDER[0]: -1.0, ARM_ORDER[1]: 0.0, ARM_ORDER[2]: 1.0})
    print("N (ADNC = 3) =", len(d), d["Arm"].value_counts().reindex(ARM_ORDER).to_dict())
    res, emm = [], []
    for fam in U.FAMILIES:
        cols, labels = U.regions_for(d, fam)
        cov = ["Sex_F" if c.startswith("C(Sex") else c for c in U.covariates_for(fam)]
        for col, lab in zip(cols, labels):
            sub = d[[col, "Lin", "Arm"] + cov].dropna()
            y = sub[col].to_numpy(float); sd = y.std(ddof=1)
            X = np.column_stack([np.ones(len(sub)), sub["Lin"], sub[cov].to_numpy(float)])
            fit = U.fit_ols(X, y, ["c", "Lin"] + cov)
            b = fit.beta[1]; se = np.sqrt(fit.cov[1, 1]); t = b / se
            res.append({"family": fam, "region": lab, "column": col, "N": len(sub),
                        "beta": b, "se": se, "t": t, "p": U.student_t_sf(abs(t), fit.df_resid),
                        "bstd": b / sd, "bstd_lo": (b - 1.96 * se) / sd, "bstd_hi": (b + 1.96 * se) / sd})
            # adjusted arm means (categorical arms, HC3)
            A = np.column_stack([(sub["Arm"] == a).astype(float) for a in ARM_ORDER[1:]])
            Z = sub[cov].to_numpy(float)
            Xa = np.column_stack([np.ones(len(sub)), A, Z])
            fa = U.fit_ols_hc3(Xa, y, ["c"] + ARM_ORDER[1:] + cov)
            for i, a in enumerate(ARM_ORDER):
                c = np.r_[1.0, (np.eye(2)[i - 1] if i else np.zeros(2)), Z.mean(0)]
                est, se_a, _, _ = U.t_test_contrast(fa, c)
                emm.append({"family": fam, "region": lab, "arm": a, "n": int((sub["Arm"] == a).sum()),
                            "emm": est, "se_HC3": se_a, "lo": est - 1.96 * se_a, "hi": est + 1.96 * se_a})
    res = pd.DataFrame(res)
    for fam in U.FAMILIES:
        m = res["family"] == fam
        res.loc[m, "q"] = U.fdr_bh(res.loc[m, "p"].to_numpy())
    summ = res.groupby("family").agg(n_regions=("region", "size"),
                                     sig=("q", lambda s: int((s < CFG.FDR_ALPHA).sum())),
                                     min_q=("q", "min")).reindex(U.FAMILIES).reset_index()
    out = CFG.RESULTS_DIR / "03_lewy_gradient_highADNC.xlsx"
    with pd.ExcelWriter(out) as w:
        summ.to_excel(w, sheet_name="summary", index=False)
        res.sort_values(["family", "q"]).to_excel(w, sheet_name="all_regions", index=False)
        pd.DataFrame(emm).to_excel(w, sheet_name="fig3_arm_means", index=False)
    print(summ.to_string(index=False))
    print(res.sort_values("p").head(5)[["family", "region", "bstd", "p", "q"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
