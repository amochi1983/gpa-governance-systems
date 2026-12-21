# Scientific strengthening protocol - 24 October 2026

These additions are exploratory and explicitly post hoc: the original 2014 results have been seen. No analysis is described as confirmatory, externally preregistered, or as recovering an untouched test set. All prior external results remain archived. The companion OULAD study remains read-only and outside the analytical scope.

## Objectives fixed before new fits

1. Diagnose large negative Ridge R2: quantify errors, out-of-range predictions, feature support changes, collinearity and feature contributions. Diagnostics are descriptive, not a causal explanation.
2. Compare constrained model selection using 2013 observations only, preserving the fixed 2014 evaluation cohorts. Include strong simple historical-grade baselines under the same grade-availability assumptions as more complex models.
3. Quantify controls that detect actual temporal and target exposure using real public records, without artificial grades or invented students. Invalid controls will be clearly labeled and never recommended for deployment.

## Inner development design

For each matched context, remove 2013 students appearing in its 2014 observed evaluation rows, as in the original experiment. Make a reproducible held-student validation subset within 2013 (20%, stable random assignment, seed 20261024). Use each of the last two eligible target deadlines as an expanding inner validation origin. Fitting rows must belong to the other students, have an earlier target deadline, and have both deadline and observed submission at least 14 days before the validation forecast origin. Grade-release times remain unobserved; this maturity buffer is an assumption, not proof of marking. Validation rows are only the held students at that deadline. Minimum fitting rows =100 and validation rows=20. No row of a held student is admitted to inner fitting. Report skipped inner folds and the resulting population explicitly.

Select configurations on pooled inner-validation RMSE across all usable 2013 contexts/origins, independently for score-free and assumed grade-delay 7,14,28 days. Fixed grid: Ridge alpha in {1,10,100,1000}, with either full calendar/submission predictors or submission-history predictors excluding target day, ordinal, weight and presentation length. XGBoost candidates: original depth6/lr.1/100trees/lambda1; depth3/lr.05/100trees/lambda10/min_child10; depth2/lr.05/100trees/lambda10/min_child10. Row and column sampling .8 and seed42 remain fixed. Every candidate and inner score is exported; do not expand the grid after viewing 2014 results. Final fits use the complete eligible 2013 development context after removal of test students. No 2014 target influences configuration selection, but the study remains post hoc because this design itself followed prior inspection.

All pipelines use train-only imputation and scaling. The submission-only feature option is an explicit stability sensitivity, not a correction justified solely by a better test score. Report fixed original and selected results together.

## Strong baselines and bounds

For each assumed grade delay, predict the mean and latest eligible historical grade, falling back to the context training-ordinal mean when absent. Retain score-free ordinal mean and the original fixed models. Report raw regression predictions as primary, plus clipping to the known [0,100] support as a labeled post hoc sensitivity. Neither a new hyperparameter grid nor clipping is chosen based on outer test improvement. No imputation of unobserved targets as zero.

## Real-record leakage stress tests

Use the original fixed XGBoost configuration on the unchanged outer cohorts. Keep ordinary submission predictors valid. Add score summaries from (a) historical records under assumed14-day availability, (b) all non-banked non-Exam assessment records excluding the target but including future work, (c) all such records including current target. Scores themselves remain exactly as released. The latter two are deliberately invalid controls using actual future/current outcomes and must be rejected by provenance checks. They illustrate mechanisms, not the incidence of leakage in other papers. Report the fraction of evaluated rows whose source history violates the cutoff or includes target, model errors, and paired differences. The aggregate including target is a purposely contaminated summary, not a legitimate predictor or a fabricated noisy target proxy.

## Reporting and decision

Report all successful/failed contexts, candidate scores, paired 2000-draw student bootstrap intervals (conditional on models and observed contexts), and unweighted context summaries alongside pooled metrics. Export no row-level private UHB data; local public-cohort caches are excluded from delivery. If selected models still do not surpass simple baselines, retain that result. Scientific value rests on auditable mechanisms and bounded claims rather than score maximization.
