# Temporally rigorous GPA prediction: code and aggregate results

Code, dated protocols and aggregate results accompanying the article
*A Governance Framework for Temporally Rigorous GPA Prediction: Leakage Audits, Distribution Monitoring, and Real-Data Replication*
by Abdullah Muzil Alharbi and Aymen Ochi (University of Hafr Al Batin).

No individual-level record, student identifier or student-linked prediction is included in this repository.

## Contents

| Folder | Content |
|---|---|
| `uhb/protocol/` | Analysis protocol frozen before any model was fitted to the authorized UHB records (SHA-256 and timestamp in `protocol_freeze.json`). |
| `uhb/code/` | Panel construction (`build_panel.py`), all UHB analyses (`run_uhb_authorized.py`), generation of manuscript tables (`make_latex_blocks.py`) and automatic check of numbers quoted in the text (`check_text_numbers.py`). |
| `uhb/results/` | Aggregate UHB results reported in the article. |
| `uhb/results_v1_panel_only_references/` | First run, in which the historical references were computed within the target panel only; kept to document the declared protocol deviation. |
| `oulad/` | OULAD assessment-score analysis: dated protocols, scripts and aggregate results. |
| `figures/` | Figures 1-5 and the script that plots them from the result tables. |
| `manuscript/main.tex` | Manuscript source (MDPI *Systems* LaTeX template; the template class files are available from MDPI). |

## Data

- **UHB records** (restricted): anonymized administrative academic records supplied by the Deanship of Admission and Registration of the University of Hafr Al Batin. They cannot be shared publicly; access requires authorization from the University. Expected input SHA-256: `937f234f406604bf2bbc80ce70f927f6c7fd3d7665e20b96de6e1be8b0e52306`.
- **OULAD v1** (public, CC BY 4.0): https://doi.org/10.6084/m9.figshare.5081998.v1. The analysis uses `assessments.csv`, `studentAssessment.csv`, `studentRegistration.csv` and `courses.csv`; expected checksums are in `oulad/strengthening/source_metadata/source_manifest.json`.

Ethics: approved by the Research Ethics Committee on Living Creatures of the University of Hafr Al Batin (IRB-UHB-2026-02-102, 10 December 2026), with a waiver of individual informed consent for the retrospective use of the data.

## Reproduce

Python 3.11 with the pinned packages:

```
python -m pip install -r requirements.txt
```

UHB (requires the authorized workbook):

```
python uhb/code/build_panel.py PATH/TO/workbook.xlsx data/panel.csv
python uhb/code/run_uhb_authorized.py data/panel.csv uhb/results
python uhb/code/make_latex_blocks.py uhb/results latex_blocks
python uhb/code/check_text_numbers.py uhb/results manuscript/main.tex
```

OULAD (public data placed in `data/oulad`):

```
python oulad/oulad_external/analysis/run_external_replication.py --raw-dir data/oulad
python oulad/strengthening/analysis/build_cohort.py --raw-dir data/oulad
OULAD_RAW_DIR=data/oulad python oulad/strengthening/analysis/external_strengthening.py
OULAD_RAW_DIR=data/oulad python oulad/strengthening/analysis/independent_provenance_check.py
```

Figures:

```
python figures/make_figures_mdpi.py uhb/results oulad/strengthening/results figures
```

Random seeds are fixed (42, 20261024, 100-109, 200-204). Local caches (`cache/`, `*.pkl`) contain row-level predictions and must not be committed.
