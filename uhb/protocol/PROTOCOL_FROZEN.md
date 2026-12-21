# Frozen analysis protocol: re-analysis on the authorized UHB records

Frozen on 2026-11-21, before any model was fitted to these records and before any outcome-dependent result was computed. SHA-256 of this file and timestamp: see `protocol_freeze.json`.

## Input
- `uhb_authorized.xlsx` (SHA-256 937f234f406604bf2bbc80ce70f927f6c7fd3d7665e20b96de6e1be8b0e52306). This file corresponds to the joint letter of 19 Nov 2026: records provided on 19 Oct 2026, College of Applied Medical Sciences and Applied College, semester codes 2191-2242.
- Columns: coded id, semester code, programme, level, registered hours, points, semester GPA, cumulative GPA.
- Prior exposure, disclosed: an earlier compatibility inspection (24 Oct 2026, `new_uhb_data/aggregate_audit.json`) computed row counts, zero counts and per-term mean semester GPA. No model was fitted. On 21 Nov 2026 the auditor additionally inspected row counts and positive-hours counts per term.

## Panel construction (rules fixed in advance)
1. An **observed term** is a row with registered hours > 0. Rows with hours = 0 carry no term grades. They are neither targets nor history.
2. **Target** = semester GPA of an observed term t, for students with at least one earlier observed term.
3. **Predictors** come from the student's last earlier observed term, plus the history before it:
   - CUM_GPA_PREV: cumulative GPA after the previous observed term.
   - UNT_PRGRSS_PREV: registered hours in the previous observed term.
   - GRD_PTS_PREV: points / hours in the previous observed term.
   - SEMESTER_PROGRESSION: number of earlier observed terms.
   - GPA_TREND_3SEM: CUM_GPA_PREV minus the cumulative GPA two observed terms earlier, or the first value if fewer.
   - GPA_CHANGE_RATE: (CUM_GPA_PREV minus the first observed cumulative GPA) / SEMESTER_PROGRESSION.
   - ACAD_PROG_PREV, ACAD_LEVEL_PREV: programme and level in the previous observed term.
   These definitions follow the original study.
4. Observed-term zeros (hours > 0, semester GPA = 0) are retained in the primary analysis. A sensitivity analysis excludes zero targets from training and evaluation, as in the original study.
5. Student identifiers are never predictors.

## Evaluation
- **Primary evaluation term: 2242.** Training uses all observed rows before 2242.
- **Expanding-window origins:** 2232, 2235, 2241 and 2242. These are the four most recent terms, mirroring the original design.
- **Models and configurations** are identical to the original study:
  - Fixed benchmarks: XGBoost A/B (100 trees, depth 6, learning rate 0.1, subsample 0.8, seed 42), Ridge with alpha 1, linear regression.
  - Bounded selection grid: 16 candidates, chosen by pooled RMSE over the last three earlier periods, requiring at least 500 fitting rows and 20 validation rows.
  - References: prior cumulative GPA, last observed semester GPA, mean of earlier observed semester GPAs, training mean, training programme mean.
- **Primary pre-specified comparison:** selected XGBoost minus historical-semester mean, RMSE, in term 2242. Uncertainty: 95% paired percentile interval from 2,000 student bootstrap draws, seed 20261024.
  - "Advantage established" only if the interval lies entirely below 0.
  - "Disadvantage established" only if it lies entirely above 0.
  - Otherwise "not established".
- **Secondary comparisons (exploratory):** the same comparison pooled over the four origins; fixed XGBoost A versus Ridge, prior cumulative GPA and XGBoost B in 2242; R² and MAE.
- **Sensitivities (descriptive, as in the original):**
  - 10 random partitions (seeds 100-109) of the pre-2242 observed rows, with the same test size as 2242.
  - Future-exposure stress test at origins 2232, 2235 and 2241 (seeds 200-204).
  - Exclusion of zero targets.
  - Clipping predictions to 0-4.
- **Distribution monitoring:** term means and SDs; student-cluster bootstrap intervals for the four recent periods and all six contrasts; Kendall and Levene reported only as exploratory statistics.
- **Programme-level descriptive errors:** only for cells with at least 30 rows.
- All results are reported, including negative ones. The protocol will not be changed after results are seen. Any deviation will be listed explicitly in the change log.

## Unchanged
The OULAD component is unchanged. It was already reproduced exactly.
