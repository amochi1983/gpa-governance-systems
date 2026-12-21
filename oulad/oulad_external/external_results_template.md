### 4.6. External replication with bounded 2013-only model selection

The external evaluation retains the same {{EXT_N}} observed scores from {{EXT_STUDENTS}} students and nine matched contexts. Of {{EXT_ELIGIBLE}} eligible assessment opportunities, {{EXT_MISSING}} lack an evaluable target; coverage is {{EXT_COVERAGE}}%. All reported accuracy remains conditional on later recorded submission and score availability.

The original fixed XGBoost score-free model has R2 near zero and fixed Ridge is worse. Diagnostics reproduce those results exactly; they do not indicate a reconstruction discrepancy. In DDD_2014J, fixed Ridge predicts outside 0-100 for {{STR_DDD_OUTSIDE}}% of records, and target weights lie entirely outside their training range. Across contexts, calendar and submission features also show support changes and exact dependencies. Clipping does not resolve the large error. These findings describe model extrapolation and structural change, not a causal explanation or proof that linear methods generally fail.

Selection on 18 inner temporal/student-disjoint 2013 folds chooses a depth-2 XGBoost for the score-free analysis, and a strongly regularized submission-only Ridge. Table 7 reports both fixed and selected results. Selected score-free XGBoost achieves R2 = {{STR_EXT_XGB_CI}}, compared with {{STR_EXT_BASE_R2}} for the ordinal mean. Its RMSE decreases by {{STR_EXT_RMSE_GAIN}} score points (paired 95% interval for selected-minus-baseline RMSE: {{STR_EXT_RMSE_DELTA_CI}}). It exceeds the ordinal baseline in all nine observed contexts, although absolute predictability remains modest and two context R2 values remain negative. This is an improvement within an exploratory analysis, not confirmatory prospective validation.

Table 7. External score-free assessment prediction, pooled across fixed observed contexts. Intervals condition on trained models and contexts; selection design is post hoc.

{{STR_EXTERNAL_PRIMARY_TABLE}}

![Figure 4. Score-free prediction across nine matched OULAD contexts evaluated in 2014: initial fixed XGBoost, XGBoost selected using 2013 data, and the ordinal-mean baseline.](../strengthening/figures/external_selected_contexts.png)

Under assumed availability of earlier grades, selected XGBoost R2 ranges from {{STR_EXT_GRADE_MIN}} to {{STR_EXT_GRADE_MAX}}. At the 14-day assumption its RMSE is {{STR_EXT_GRADE14_RMSE}}, versus {{STR_EXT_LATEST14_RMSE}} for the latest-grade reference; the paired RMSE difference is {{STR_EXT_LATEST_DELTA_CI}}. The selection grid does not rescue all methods: selected grade-based Ridge remains poor, and its negative results are retained. Table 8 reports all selected model-delay combinations plus representative grade baselines; complete results for both baselines at every delay are supplied as CSV. The 14-day display is not a claim that this is the best or correct delay.

Table 8. Grade-availability sensitivities using actual recorded grades under unverified delay assumptions. The three delays are all reported, not optimized on 2014 outcomes.

{{STR_EXTERNAL_AVAILABILITY_TABLE}}

The selected score-free model passes a comparative error check against the simple reference in these observed contexts, but the size of that gain does not establish educational benefit or permission to deploy. Grade-based gains remain conditional on missing release-time evidence. Neither experiment demonstrates transfer of the fitted UHB GPA model. This distinction is central to interpreting an external replication of the governance protocol.
