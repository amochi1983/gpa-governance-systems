# External framework replication: dated analysis protocol

Protocol fixed on 24 October 2026 before fitting any external model or viewing its predictive results. This is a dated local protocol, not an external preregistration. The source schemas and assessment schedules have been inspected.

## Scope and separation from the companion paper

Companion: a separate, unpublished OULAD manuscript by the same authors (title and details redacted on 21 December 2026 before public release of this repository; no other change was made to this protocol). Its primary questions concern active-day engagement, IMD modification and standardized final-success contrasts; secondary prediction concerns non-success at a day-28 landmark.

This extension tests implementation of the GPA paper's temporal-governance protocol in a public external institution. The outcome is an actual future TMA assessment score (0-100); the unit is student-assessment. It makes no claim to external validation of the UHB GPA model or educational intervention benefit.

Excluded from this study: IMD, demographics, deprivation-group contrasts, VLE click or active-day exposure, final_result, success/failure/withdrawal classification, the day-28 prediction task, the companion paper's features, processed cohorts, models, tables, text and figures. Raw public source tables may be shared; this will be disclosed. The companion paper and its directory are read-only.

## Primary design

Use official version-1 OULAD tables assessments, studentAssessment, studentRegistration and courses, with SHA256 verified against the existing official-source manifest. No synthetic students, grades, zero outcomes or target-proxy predictors.

Targets: non-banked TMA assessments with scheduled deadline >=60 days. Forecast origin = deadline minus 14 days. A student is eligible if registration is known and strictly before the origin, and recorded unregistration is missing or not before the origin. Exclude target work already submitted strictly before the origin. Score evaluation is conditional on a non-banked observed finite score 0-100 with a submission date >= origin. Missing or unsubmitted target work is not assigned zero. Report both the origin-eligible denominator and outcome-observed denominator, explicitly identifying selective outcome availability. Unknown withdrawal timing cannot be resolved.

Histories are from the same student-module-presentation, for strictly earlier scheduled non-Exam assessments, non-banked and submitted strictly before the origin. Primary numeric predictors: target schedule and ordinal, weight, presentation length, registration timing, count of prior due assessments, recorded prior submissions, due-and-submitted count, prior missing count, submission recency, mean lateness, on-time proportion. No prior assessment score is used in the primary model. Absent counts are zero; undefined recency/lateness are missing, with missing indicators and training-only imputation. No IDs, target submission date or future registration/withdrawal value are predictors. Withdrawal time is used only to determine known pre-origin ineligibility.

Outer contexts: every module-season with a 2013 and corresponding 2014 presentation. Train on 2013 of the same module and B/J season; evaluate 2014. Remove all training students appearing anywhere in the evaluation records of the context, using identifiers only for partition construction. Do not pool 2013J into 2014B. Presentation length must be less than one annual cycle; official B/J dates are relative and exact outcome-release timestamps are not supplied. Chronological cohort compatibility is verified, but outcome-marking availability is an explicit institutional assumption. No target/outcome data from an evaluated cohort are used in fitting.

Train-only imputation, scaling and one-hot encoding. Ridge alpha 1 and fixed XGBoost matching the UHB configuration (100 trees, depth 6, learning rate .1, row/column sampling .8, seed 42, two threads); no hyperparameter selection on 2014. Baselines: global training-score mean and training mean by target TMA ordinal, falling back to global mean.

Report all eligible matched contexts with at least 100 observed training and test rows; retain unsuccessful fits as failures. R2, RMSE and MAE per context, plus pooled out-of-cohort predictions with clear record weighting. Student-cluster percentile bootstrap, 2000 draws, seed 20261024, shared across models for differences. Intervals condition on these fixed contexts and trained models; they do not estimate population-wide course or future-year uncertainty. No confirmatory p-values or best-context selection.

## Availability sensitivity

Refit Ridge and XGBoost with prior-score summaries under assumed minimum delays of 7,14 and28 days after both prior scheduled deadline and prior submission. These are sensitivity assumptions, not measured marking times or certified score availability. Add count, mean, most recent score and standard deviation only when max(deadline,submission)+assumed_delay < forecast origin. Target assessment is excluded independently of submission timing. Same targets and outer contexts across all models. Primary score-free result remains the defensible reference when grade release cannot be verified. Do not select a delay based on 2014 performance.

## Integrity and editorial decision

Boundary tests must establish exclusion of target features, strict past-event masks, student-disjoint folds and primary score independence. Data and original manuscript hashes must remain unchanged. Export no row-level restricted UHB records; external outputs are aggregate. Document no-overlap dimensions and the companion study for editorial disclosure. Incorporate the external experiment only if the pipeline passes integrity checks and results can be stated transparently, irrespective of predictive ranking. If not feasible, deliver a documented NO-GO rather than manufacture positive results.
