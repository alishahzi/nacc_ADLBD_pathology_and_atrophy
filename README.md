# nacc_ADLBD_pathology_and_atrophy

Analysis code for *Linking regional brain atrophy to its underlying pathology across the Alzheimer–Lewy spectrum*.

Using autopsy-confirmed participants from the National Alzheimer's Coordinating Center (NACC) with antemortem MRI, the code relates Alzheimer's disease neuropathologic change (ADNC) and Lewy body pathology to regional cortical thickness, grey matter volume and subcortical volume (FreeSurfer, Desikan-Killiany atlas).

## Reproducibility

**Data.** NACC data are not included and can be requested from [NACC](https://naccdata.org). Data paths and file names are set at the top of `config.py`.

**Requirements.** Python 3.11 with `numpy`, `pandas`, `openpyxl`, `scipy` and `statsmodels`.

**Analyses** (`scripts/`, run in order).

- `00_prepare_data.py`: cohort assembly, derived pathology variables, quality-control exclusions
- `01_cohort_descriptives.py`: participant characteristics and adjusted group means
- `02_main_model.py`: regional models of ADNC stage, Lewy stage and their interaction
- `03_lewy_gradient.py`: Lewy stage effects at high ADNC
- `04_lbd_predominant.py`: LBD-predominant group compared with AD-predominant and Mixed-High groups
- `05_sensitivity.py`: sensitivity analyses
- `06_late_nc.py`: participants with and without a LATE-NC stage, and regional LATE-NC estimates
- `07_centre_field.py`: main model with field strength and contributing centre
