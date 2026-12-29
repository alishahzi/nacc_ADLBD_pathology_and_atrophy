"""
common/utils.py

Shared helpers: loading the cohort sheets, region lists per measure,
ordinary least squares (classical and HC3 robust), Wald tests,
Benjamini-Hochberg FDR and small statistical and formatting utilities.

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
#   Paths                                                                     #
# --------------------------------------------------------------------------- #
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG  # noqa: E402
ROOT = CFG.PROJECT_ROOT
DATA_XLSX = CFG.DATA_XLSX
HCP_DIR = ROOT / "data" / "freesurfer_HCP"

# --------------------------------------------------------------------------- #
#   Constants                                                                 #
# --------------------------------------------------------------------------- #
ICV_MISSING_THRESHOLD = 8000.0
MMSE_MISSING_CODES = {-4, 88, 95, 96, 97, 98}

NP3_LEVELS = ["AD", "LBD", "Mixed"]
NP5_LEVELS = ["AD", "LBD", "Mixed_Low", "Mixed_Intermediate", "Mixed_High"]

CONTRASTS_NP3 = [("AD", "LBD"), ("AD", "Mixed"), ("LBD", "Mixed")]
CONTRASTS_NP5 = [
    ("Mixed_Low",          "Mixed_Intermediate"),
    ("Mixed_Low",          "Mixed_High"),
    ("Mixed_Intermediate", "Mixed_High"),
    ("Mixed_Low",          "AD"),
    ("Mixed_Intermediate", "AD"),
    ("Mixed_High",         "AD"),
    ("Mixed_Low",          "LBD"),
    ("Mixed_Intermediate", "LBD"),
    ("Mixed_High",         "LBD"),
    ("AD",                 "LBD"),
]

# three families we use everywhere (no WMV, CMC, CSA)
FAMILIES = ["CT", "GMV", "SV"]
def family_units():
    vol = "ICV ratio" if CFG.ICV_METHOD == "ratio" else "mm3 (ICV-adjusted)"
    return {"CT": "mm", "GMV": vol, "SV": vol}
FAMILY_UNITS = family_units()

# --------------------------------------------------------------------------- #
#   Minimal stats: beta, Student-t, F survival                                #
# --------------------------------------------------------------------------- #
def _betacf(a, b, x, eps=1e-12, max_it=400):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if np.isnan(x) or np.isnan(a) or np.isnan(b):
        return float("nan")
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t, dof):
    if np.isnan(t) or np.isnan(dof) or dof <= 0:
        return float("nan")
    x = dof / (dof + t * t)
    return betainc(dof / 2.0, 0.5, x)


def fdist_sf(f, df1, df2):
    if np.isnan(f) or f <= 0:
        return float("nan")
    x = df2 / (df2 + df1 * f)
    return betainc(df2 / 2.0, df1 / 2.0, x)


def fdr_bh(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    valid = ~np.isnan(p)
    if valid.sum() == 0:
        return out
    pv = p[valid]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    adj = np.empty_like(q)
    adj[order] = q
    out[valid] = adj
    return out


def cohens_d(a, b):
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = math.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
                  / (len(a) + len(b) - 2))
    return (np.mean(a) - np.mean(b)) / s if s > 0 else float("nan")


# --------------------------------------------------------------------------- #
#   OLS                                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class OLSFit:
    beta: np.ndarray
    cov: np.ndarray
    resid: np.ndarray
    df_resid: int
    sigma2: float
    param_names: list
    X: np.ndarray


def fit_ols(X, y, param_names):
    n, k = X.shape
    try:
        xtx = X.T @ X
        beta = np.linalg.solve(xtx, X.T @ y)
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(X) @ y
        xtx_inv = np.linalg.pinv(X.T @ X)
    resid = y - X @ beta
    df_resid = n - k
    sigma2 = (resid @ resid) / df_resid if df_resid > 0 else float("nan")
    cov = xtx_inv * sigma2
    return OLSFit(beta, cov, resid, df_resid, sigma2, param_names, X)


def wald_f(fit, R):
    q = R.shape[0]
    rb = R @ fit.beta
    try:
        mid = np.linalg.inv(R @ fit.cov @ R.T)
    except np.linalg.LinAlgError:
        mid = np.linalg.pinv(R @ fit.cov @ R.T)
    f = float(rb @ mid @ rb / q)
    return f, q, fit.df_resid, fdist_sf(f, q, fit.df_resid)


def t_test_contrast(fit, c):
    est = float(c @ fit.beta)
    se = float(np.sqrt(max(c @ fit.cov @ c, 0.0)))
    t = est / se if se > 0 else float("nan")
    p = student_t_sf(t, fit.df_resid) if not np.isnan(t) else float("nan")
    return est, se, t, p


# --------------------------------------------------------------------------- #
#   Data loading and preparation                                              #
# --------------------------------------------------------------------------- #
def load_raw():
    """Return (df32, df82) with Sex_F, MMSE_clean, ICV_clean, CDR_stage columns."""
    c82, c32 = CFG.CACHE_DIR / "cohort_82VOI.pkl", CFG.CACHE_DIR / "cohort_32VOI.pkl"
    if c82.exists() and c32.exists():          # built by scripts/00_prepare_data.py
        df32, df82 = pd.read_pickle(c32), pd.read_pickle(c82)
    else:
        print("[utils] cache not found, reading Excel (run 00_prepare_data.py --build)")
        df32 = pd.read_excel(DATA_XLSX, sheet_name=CFG.SHEET_32)
        df82 = pd.read_excel(DATA_XLSX, sheet_name=CFG.SHEET_82)
    for d in (df32, df82):
        d["Sex_F"] = (d["Sex"] == 2).astype(int)
        d["MMSE_clean"] = d["NACCMMSE"].where(~d["NACCMMSE"].isin(MMSE_MISSING_CODES))
        # ICV from FreeSurfer eTIV (complete, same pipeline as the regional volumes);
        # NACCICV is not used because of missing-value codes
        d["ICV_valid"] = d[CFG.ICV_COL].notna()
        d["ICV_clean"] = d[CFG.ICV_COL] / 1000.0  # mm³ → cm³
        d["ICV_outlier"] = d[CFG.ICV_COL] > CFG.ICV_OUTLIER_MM3
        d["MRI_to_death_years"] = d["days_to_death"] / 365.25
        d["CDR_stage"] = pd.cut(d["CDRGLOB"], bins=[-0.01, 0.01, 0.5, 10],
                                labels=["0", "0.5", ">=1"])
    return apply_cohort_filters(df32), apply_cohort_filters(df82)


def apply_cohort_filters(df):
    """Sensitivity filters from config (None/False = keep everyone)."""
    out = df
    if getattr(CFG, "APPLY_QC_EXCLUSIONS", False) and CFG.QC_COLUMN in out.columns:
        out = out[out[CFG.QC_COLUMN] != 1]
    elif getattr(CFG, "APPLY_QC_EXCLUSIONS", False):
        # QC flag missing (32-VOI sheet read without the cache): drop by eTIV flag (same 2 cases)
        out = out[~out["ICV_outlier"]]
    if CFG.MRI_DEATH_MAX_YEARS is not None:
        out = out[out["MRI_to_death_years"] <= CFG.MRI_DEATH_MAX_YEARS]
    if CFG.EXCLUDE_ICV_OUTLIERS:
        out = out[~out["ICV_outlier"]]
    return out.copy()


def _raw_region_cols(df, family):
    """Return list of raw region columns for a family (no ICV-ratio suffix)."""
    pref = {"CT": "ctx_CT_", "GMV": "ctx_GMV_", "SV": "sc_SV_"}[family]
    return [c for c in df.columns
            if c.startswith(pref) and not c.endswith("_ICVratio")
            and not any(x.lower() in c.lower() for x in CFG.EXCLUDE_REGIONS)]


def add_icvratio(df):
    """Add *_ICVratio columns for GMV and SV; CT is left unchanged."""
    new = {}
    for fam in ("GMV", "SV"):
        for c in _raw_region_cols(df, fam):
            with np.errstate(invalid="ignore"):
                new[f"{c}_ICVratio"] = df[c] / df["ICV_clean"]
    if new:
        return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    return df.copy()


def regions_for(df, family):
    """Return (column list, pretty labels) for a family.

    CT   → raw ctx_CT_* columns (cortical thickness, no normalisation needed).
    GMV  → ctx_GMV_*_ICVratio columns.
    SV   → sc_SV_*_ICVratio columns.
    """
    if family == "CT":
        cols = _raw_region_cols(df, "CT")
    elif family in ("GMV", "SV"):
        raw = _raw_region_cols(df, family)
        if CFG.ICV_METHOD == "ratio":
            cols = [f"{c}_ICVratio" for c in raw if f"{c}_ICVratio" in df.columns]
        else:
            cols = raw
    else:
        raise ValueError(family)
    labels = [pretty_region(c) for c in cols]
    return cols, labels


def covariates_for(family):
    """RHS covariates for a family: base covariates, plus ICV for volumes
    when ICV_METHOD == 'covariate' (never for CT)."""
    cov = list(CFG.BASE_COVARIATES)
    if family in ("GMV", "SV") and CFG.ICV_METHOD == "covariate":
        cov.append("ICV_clean")
    return cov


_SUFFIX = re.compile(r"_ICVratio$")


def pretty_region(col):
    """Turn a raw column name into a short label like 'L bankssts'."""
    n = _SUFFIX.sub("", col)
    n = (n.replace("ctx_CT_", "").replace("ctx_GMV_", "").replace("sc_SV_", ""))
    parts = n.split("_")
    if parts and parts[0] in ("lh", "Left"):
        parts[0] = "L"
    elif parts and parts[0] in ("rh", "Right"):
        parts[0] = "R"
    return " ".join(parts)


def load_data():
    """Return (df32, df82) ready for analysis — with Sex_F / MMSE_clean /
    ICV_clean / CDR_stage and *_ICVratio columns."""
    df32, df82 = load_raw()
    return add_icvratio(df32), add_icvratio(df82)


# --------------------------------------------------------------------------- #
#   HC3 robust covariance, chi-square p value                                 #
# --------------------------------------------------------------------------- #
def fit_ols_hc3(X, y, param_names):
    """OLS with HC3 heteroskedasticity-robust covariance (MacKinnon & White
    1985). Same return type as fit_ols; .cov is the HC3 matrix."""
    fit = fit_ols(X, y, param_names)
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)          # leverages
    w = (fit.resid / np.clip(1 - h, 1e-12, None)) ** 2
    meat = (X * w[:, None]).T @ X
    fit.cov = xtx_inv @ meat @ xtx_inv
    return fit


def chi2_sf(x, dof):
    """Upper-tail chi-square p value via the F limit (df2 -> large)."""
    if x is None or np.isnan(x) or dof <= 0:
        return float("nan")
    return fdist_sf(x / dof, dof, 1e8)
