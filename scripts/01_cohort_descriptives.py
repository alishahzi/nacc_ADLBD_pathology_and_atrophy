#!/usr/bin/env python3
"""
01_cohort_descriptives.py

Cohort description and descriptive regional profiles:
  flow_chart      cohort derivation counts
  table2          group characteristics, mean (SD) or n (%), ANOVA or chi-square p,
                  n available per variable and group
  eTable_ABC_*    Thal, Braak, CERAD and ADNC by group, and the ABC-to-ADNC mapping
  fig1_emm        covariate-adjusted group means for every region (HC3)
  fig1_pairwise   all ten pairwise group contrasts per region, BH-FDR across
                  regions x contrasts within each measure
Covariates: age at MRI, sex, MRI-to-death interval (+ ICV for volumes).

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG                      # noqa: E402
from common import utils as U             # noqa: E402

GROUPS = ["AD-predominant", "Mixed-Low", "Mixed-Intermediate", "Mixed-High", "LBD-predominant"]


# ---------------------------------------------------------------- Table 2 --
def anova_p(y, g):
    m = y.notna() & g.notna()
    y, g = y[m].astype(float), g[m]
    levels = [l for l in GROUPS if (g == l).any()]
    X = np.column_stack([np.ones(len(y))] + [(g == l).astype(float) for l in levels[1:]])
    fit = U.fit_ols(X, y.to_numpy(), ["c"] + levels[1:])
    R = np.zeros((len(levels) - 1, X.shape[1])); R[:, 1:] = np.eye(len(levels) - 1)
    return U.wald_f(fit, R)[3]


def chi2_p(x, g):
    m = x.notna() & g.notna()
    tab = pd.crosstab(x[m], g[m])
    tab = tab.loc[tab.sum(1) > 0, tab.sum(0) > 0]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    exp = np.outer(tab.sum(1), tab.sum(0)) / tab.values.sum()
    stat = ((tab.values - exp) ** 2 / exp).sum()
    return U.chi2_sf(stat, (tab.shape[0] - 1) * (tab.shape[1] - 1))


def fmt_p(p):
    return "" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def table2(d):
    g = d["Group"].astype(str)
    rows = []
    nby = lambda s: " | ".join(str(int(s[g == l].notna().sum())) for l in GROUPS)
    def cont(label, s):
        r = {"Variable": label, "n available": int(s.notna().sum()), "n by group": nby(s)}
        for l in GROUPS + ["All"]:
            v = s if l == "All" else s[g == l]
            r[l] = f"{v.mean():.1f} ({v.std():.1f})" if v.notna().any() else ""
        r["p"] = fmt_p(anova_p(s, g)); rows.append(r)
    def median(label, s):
        r = {"Variable": label, "n available": int(s.notna().sum()), "n by group": nby(s)}
        for l in GROUPS + ["All"]:
            v = s if l == "All" else s[g == l]
            r[l] = f"{v.median():.1f} [{v.quantile(.25):.1f}-{v.quantile(.75):.1f}]"
        r["p"] = fmt_p(anova_p(s, g)); rows.append(r)
    def cat(label, s, levels=None, show=None):
        s = s.copy()
        levels = levels or sorted(s.dropna().unique())
        p = chi2_p(s, g)
        rows.append({"Variable": label, "n available": int(s.notna().sum()), "n by group": nby(s), "p": fmt_p(p)})
        for lv in (show if show is not None else levels):
            r = {"Variable": f"   {lv}"}
            for l in GROUPS + ["All"]:
                v = s if l == "All" else s[g == l]
                n = int((v == lv).sum()); den = int(v.notna().sum())
                r[l] = f"{n} ({100*n/den:.1f})" if den else ""
            rows.append(r)
    r = {"Variable": "N"}
    for l in GROUPS: r[l] = int((g == l).sum())
    r["All"] = len(d); rows.append(r)
    yn = {0: "No", 1: "Yes"}
    sev = {0: "None", 1: "Slight", 2: "Mild", 3: "Moderate", 4: "Severe"}
    # demographics
    cont("Age at clinical visit, y", d["Age"])
    cont("Age at MRI, y", d["Age_MRI"])
    cont("Age at death, y", d["Age_death"])
    cat("Female sex", d["Sex"].map({1: "Male", 2: "Female"}), show=["Female"])
    cont("Education, y", d["Education"].where(d["Education"] < 50))
    cat("APOE e4 carrier", d["APOE_e4_alleles"].map({0: "No", 1: "Yes", 2: "Yes"}), show=["Yes"])
    # intervals
    cont("MRI-to-death interval, y", d["MRI_to_death_years"])
    median("MRI-to-death interval, y, median [IQR]", d["MRI_to_death_years"])
    cont("Last visit-to-death interval, y", d["LastVisit_Death_years"])
    cont("Postmortem interval, h", d["NPPMIH"].where(d["NPPMIH"] < 99))
    # clinical (missing / unknown codes -> NaN, so percentages use n available)
    cat("Cognitive status at last visit", d["Cognitive_status"].map(
        {1: "Normal cognition", 2: "Impaired, not MCI", 3: "MCI", 4: "Dementia"}),
        show=["Normal cognition", "Impaired, not MCI", "MCI", "Dementia"])
    cat("Global CDR", d["CDRGLOB"].map({0.0: "0", 0.5: "0.5", 1.0: "≥1", 2.0: "≥1", 3.0: "≥1"}), show=["0", "0.5", "≥1"])
    cont("CDR Sum of Boxes", d["CDRSUM"].where(d["CDRSUM"].between(0, 18)))
    cont("MMSE", d["NACCMMSE"].where(d["NACCMMSE"].between(0, 30)))
    cat("Visual hallucinations", d["BEVHALL"].map(yn), show=["Yes"])
    cat("REM sleep behaviour disorder (clinician reported)", d["BEREM"].map(yn), show=["Yes"])
    cat("Cognitive fluctuations", d["COGFLUC"].map(yn), show=["Yes"])
    cat("Bradykinesia (UDS motor examination)", d["BRADYKIN"].where(d["BRADYKIN"].between(0, 4)).map(sev),
        show=["None", "Slight", "Mild", "Moderate"])
    # neuropathology
    cat("ADNC level", d["NPADNC"].map({0: "Not (absent)", 1: "Low", 2: "Intermediate", 3: "High"}),
        show=["Not (absent)", "Low", "Intermediate", "High"])
    A = pd.cut(d["NPTHAL"].where(d["NPTHAL"].between(0, 5)), [-1, 0, 2, 3, 5],
               labels=["A0 (Thal phase 0)", "A1 (Thal phase 1–2)", "A2 (Thal phase 3)", "A3 (Thal phase 4–5)"]).astype(object)
    B = pd.cut(d["NACCBRAA"].where(d["NACCBRAA"].between(0, 6)), [-1, 0, 2, 4, 6],
               labels=["B0 (Braak 0)", "B1 (Braak I–II)", "B2 (Braak III–IV)", "B3 (Braak V–VI)"]).astype(object)
    Cn = d["NACCNEUR"].map({0: "C0 (none)", 1: "C1 (sparse)", 2: "C2 (moderate)", 3: "C3 (frequent)"})
    cat("Thal amyloid phase (A)", A, show=["A0 (Thal phase 0)", "A1 (Thal phase 1–2)", "A2 (Thal phase 3)", "A3 (Thal phase 4–5)"])
    cat("Braak NFT stage (B)", B, show=["B0 (Braak 0)", "B1 (Braak I–II)", "B2 (Braak III–IV)", "B3 (Braak V–VI)"])
    cat("CERAD neuritic plaques (C)", Cn, show=["C0 (none)", "C1 (sparse)", "C2 (moderate)", "C3 (frequent)"])
    cat("Lewy body distribution", d["NACCLEWY"].map({0: "Absent", 1: "Brainstem-predominant",
                                                      2: "Limbic/transitional or amygdala-predominant", 3: "Neocortical/diffuse"}),
        show=["Absent", "Brainstem-predominant", "Limbic/transitional or amygdala-predominant", "Neocortical/diffuse"])
    cat("Amygdala-predominant Lewy bodies", d["AmygPred"].map(yn), show=["Yes"])
    cat("TDP-43, any region", d["TDP_any"].map(yn), show=["Yes"])
    cat("LATE-NC stage", d["LATE_stage"].map({0: "Stage 0 (none)", 1: "Stage 1 (amygdala)", 2: "Stage 2 (hippocampus)",
                                              3: "Stage 3 (neocortex)"}),
        show=["Stage 0 (none)", "Stage 1 (amygdala)", "Stage 2 (hippocampus)", "Stage 3 (neocortex)"])
    cat("Hippocampal sclerosis", d["HS"].map(yn), show=["Yes"])
    cat("Infarcts (gross or micro)", d["Infarct"].map(yn), show=["Yes"])
    cat("Cerebral amyloid angiopathy", d["CAA"].map({0: "None", 1: "Mild", 2: "Moderate", 3: "Severe"}),
        show=["None", "Mild", "Moderate", "Severe"])
    cat("Arteriolosclerosis", d["Arterio"].map({0: "None", 1: "Mild", 2: "Moderate", 3: "Severe"}),
        show=["None", "Mild", "Moderate", "Severe"])
    # MRI
    cat("MRI field strength", d["Field3T"].map({0: "1.5T", 1: "3T"}), show=["1.5T", "3T"])
    cols = ["Variable", "n available"] + GROUPS + ["All", "p", "n by group"]
    return pd.DataFrame(rows).reindex(columns=cols)


# ---------------------------------------------------------- ABC by group --
def abc(d):
    A = pd.cut(d["NPTHAL"], [-1, 0, 2, 3, 5], labels=["A0", "A1", "A2", "A3"])
    B = pd.cut(d["NACCBRAA"], [-1, 0, 2, 4, 6], labels=["B0", "B1", "B2", "B3"])
    C = d["NACCNEUR"].map({0: "C0", 1: "C1", 2: "C2", 3: "C3"})
    ADNC = d["NPADNC"].map({0: "Not", 1: "Low", 2: "Intermediate", 3: "High"})
    parts = []
    for name, s in (("A (Thal)", A), ("B (Braak)", B), ("C (CERAD)", C), ("ADNC", ADNC)):
        t = pd.crosstab(s, d["Group"]).reindex(columns=GROUPS)
        t.index = [f"{name}: {i}" for i in t.index]
        parts.append(t)
    by_group = pd.concat(parts)
    mapping = (pd.DataFrame({"A": A, "B": B, "C": C, "ADNC": ADNC})
               .value_counts().rename("n").reset_index().sort_values(["A", "B", "C"]))
    return by_group, mapping


# ------------------------------ adjusted group means and pairwise contrasts --
def emm_and_pairs(d):
    emm_rows, pair_rows = [], []
    lv = [l for l in GROUPS if (d["Group"] == l).any()]
    for fam in U.FAMILIES:
        cols, labels = U.regions_for(d, fam)
        cov = ["Sex_F" if c.startswith("C(Sex") else c for c in U.covariates_for(fam)]
        for col, lab in zip(cols, labels):
            sub = d[[col, "Group"] + cov].dropna()
            G = np.column_stack([(sub["Group"] == l).astype(float) for l in lv[1:]])
            Z = sub[cov].to_numpy(float)
            X = np.column_stack([np.ones(len(sub)), G, Z])
            fit = U.fit_ols_hc3(X, sub[col].to_numpy(float), ["c"] + lv[1:] + cov)
            zbar = Z.mean(0)
            vec = {}
            for i, l in enumerate(lv):
                c = np.r_[1.0, np.eye(len(lv) - 1)[i - 1] if i > 0 else np.zeros(len(lv) - 1), zbar]
                vec[l] = c
                est, se, _, _ = U.t_test_contrast(fit, c)
                emm_rows.append({"family": fam, "region": lab, "column": col, "group": l,
                                 "n": int((sub["Group"] == l).sum()), "emm": est, "se_HC3": se})
            for a, b in itertools.combinations(lv, 2):
                est, se, t, p = U.t_test_contrast(fit, vec[b] - vec[a])
                pair_rows.append({"family": fam, "region": lab, "contrast": f"{b} vs {a}",
                                  "diff": est, "se_HC3": se, "t": t, "p": p,
                                  "d_std": est / sub[col].std()})
    pairs = pd.DataFrame(pair_rows)
    for fam in U.FAMILIES:
        m = pairs["family"] == fam
        pairs.loc[m, "q_FDR"] = U.fdr_bh(pairs.loc[m, "p"].to_numpy())
    return pd.DataFrame(emm_rows), pairs


def main():
    _, d = U.load_data()
    d = d.copy(); d["Sex_F"] = (d["Sex"] == 2).astype(int)
    flow = pd.read_csv(CFG.CACHE_DIR / "flow_counts.csv")
    t2 = table2(d)
    by_group, mapping = abc(d)
    emm, pairs = emm_and_pairs(d)
    out = CFG.RESULTS_DIR / "01_cohort_descriptives.xlsx"
    with pd.ExcelWriter(out) as w:
        flow.to_excel(w, sheet_name="flow_chart", index=False)
        t2.to_excel(w, sheet_name="table2", index=False)
        by_group.to_excel(w, sheet_name="eTable_ABC_by_group")
        mapping.to_excel(w, sheet_name="eTable_ABC_mapping", index=False)
        emm.to_excel(w, sheet_name="fig1_emm", index=False)
        pairs.sort_values(["family", "q_FDR"]).to_excel(w, sheet_name="fig1_pairwise", index=False)
    print("N =", len(d), "->", out.name)
    print(t2.head(12).to_string(index=False))
    sig = pairs[pairs.q_FDR < CFG.FDR_ALPHA]
    print("\nFDR-significant pairwise contrasts by family:", sig.groupby("family").size().to_dict())
    print(sig.groupby("contrast").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
