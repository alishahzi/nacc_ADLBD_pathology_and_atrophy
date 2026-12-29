"""
config.py

Project settings in one place: data paths, atlas and measures, covariates,
ICV handling, multiple-comparison correction, quality-control exclusions and
optional cohort filters. All scripts read their choices from here.

Developed by: Shahzad Ali
Last modified: 2026-12-24
"""
from pathlib import Path

# ---- Paths (data are not part of the repository; adjust to your local copy)
CODE_DIR     = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parents[1]
DATA_DIR     = PROJECT_ROOT / "data"
DATA_XLSX    = DATA_DIR / "NACC_myDB_reA11.xlsx"        # cohort sheets with FreeSurfer measures
SHEET_82     = "data_489_82VOIs_v2"
SHEET_32     = "data_489_32VOIs_v2"
EXTRA_XLSX   = DATA_DIR / "NACC_myDB_210325.xlsx"       # source of NACCARTE (arteriolosclerosis)
RESULTS_DIR  = CODE_DIR.parent / "results_v4"
CACHE_DIR    = CODE_DIR / "_cache"                      # prepared data (pickles)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---- Atlas and measures: 82 regions (68 cortical + 14 subcortical)
ATLAS_PRIMARY     = 82
FAMILIES          = ["CT", "GMV", "SV"]                 # each its own FDR family
PRIMARY_CORTICAL  = ["CT", "GMV"]
EXCLUDE_REGIONS   = ["Cerebellum"]

# ---- ICV handling: "covariate" (used) or "ratio" (volume / ICV)
ICV_METHOD = "covariate"
ICV_COL    = "sc_EstimatedTotalIntraCranialVol"         # FreeSurfer eTIV, mm3

# ---- Multiple comparisons: Benjamini-Hochberg across all regions per family x term
FDR_METHOD = "flat"
FDR_ALPHA  = 0.05

# ---- Covariates in every regional model
BASE_COVARIATES = ["Age_MRI", "C(Sex_F)", "MRI_to_death_years"]

# ---- Scans excluded after visual quality control (FreeSurfer segmentation failure)
QC_EXCLUDE_IDS = {
    "NACCxxxxxx": "FreeSurfer segmentation failure",
    "NACCyyyyyy": "FreeSurfer segmentation failure",
}
_qc_file = DATA_DIR / "qc_exclusions.csv"                  # local list of excluded IDs (NACCID,reason)
if _qc_file.exists():
    import csv
    with open(_qc_file, newline="") as f:
        QC_EXCLUDE_IDS = {r["NACCID"]: r["reason"] for r in csv.DictReader(f)}
APPLY_QC_EXCLUSIONS = True

# ---- Sensitivity analysis: MRI within this many years of death
SENSITIVITY_MAX_YEARS = 5

# ---- Optional cohort filters (None / False = no filter)
MRI_DEATH_MAX_YEARS   = None
EXCLUDE_ICV_OUTLIERS  = False
ICV_OUTLIER_MM3       = 2.2e6
