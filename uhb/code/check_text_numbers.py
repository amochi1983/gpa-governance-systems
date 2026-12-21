"""Verify hand-written UHB numbers in the revised manuscript against result CSVs."""
import sys, json
from pathlib import Path
import pandas as pd
R=Path(sys.argv[1]); tex=Path(sys.argv[2]).read_text(encoding='utf-8'); S=R/'strengthening'
t=pd.read_csv(S/'term2242/pooled_metrics.csv').set_index('model'); td=pd.read_csv(S/'term2242/paired_differences.csv'); p=pd.read_csv(S/'pooled_metrics.csv').set_index('model'); pdd=pd.read_csv(S/'paired_differences.csv')
pm=pd.read_csv(R/'primary_metrics.csv').set_index('model'); fx=pd.read_csv(R/'paired_differences.csv').set_index('comparator'); rp=pd.read_csv(R/'random_partition_sensitivity.csv'); pos=pd.read_csv(R/'positive_target_sensitivity.csv').set_index('model')
con=pd.read_csv(S/'all_pairwise_period_contrasts.csv'); pc=pd.read_csv(S/'period_cluster_bootstrap.csv').set_index('term'); cov=pd.read_csv(S/'coverage_and_unseen_categories.csv').set_index('term')
def d(df,l,r): return df[(df.left==l)&(df.right==r)].iloc[0]
def s3(x): return f'{x:.3f}'
x=d(td,'Selected XGBoost','Historical semester mean'); y=d(td,'Selected XGBoost','Last semester GPA'); z=d(td,'Selected XGBoost','Original XGBoost')
a=d(pdd,'Selected XGBoost','Historical semester mean'); b=d(pdd,'Selected XGBoost','Original XGBoost'); c=d(pdd,'Selected XGBoost','Selected Ridge')
c1=con[(con.earlier==2232)&(con.later==2235)].iloc[0]; c2=con[(con.earlier==2232)&(con.later==2242)].iloc[0]
expect=[s3(x.delta_rmse),s3(x.rmse_lo),s3(x.rmse_hi),s3(t.loc['Selected XGBoost','r2']),s3(t.loc['Selected XGBoost','r2_lo']),s3(t.loc['Selected XGBoost','r2_hi']),s3(t.loc['Selected XGBoost','rmse']),
 s3(t.loc['Historical semester mean','r2']),s3(t.loc['Historical semester mean','rmse']),s3(t.loc['Last semester GPA','r2']),s3(t.loc['Last semester GPA','rmse']),s3(y.delta_rmse),s3(y.rmse_lo),s3(y.rmse_hi),s3(z.delta_rmse),s3(z.rmse_lo),s3(z.rmse_hi),
 s3(p.loc['Selected XGBoost','r2']),s3(p.loc['Historical semester mean','r2']),s3(p.loc['Last semester GPA','r2']),s3(a.delta_rmse),s3(a.rmse_lo),s3(a.rmse_hi),s3(b.delta_rmse),s3(b.rmse_lo),s3(b.rmse_hi),s3(c.delta_rmse),s3(c.rmse_lo),s3(c.rmse_hi),
 f"{int(p.iloc[0].n):,}",f"{int(p.iloc[0].students):,}",s3(pos.loc['XGBoost A','r2']),f"{int(pos.loc['XGBoost A','n_train']):,}",f"{int(pos.loc['XGBoost A','n_test']):,}",
 s3(rp.r2.mean()),s3(rp.r2.min()),s3(rp.r2.max()),s3(rp.rmse.mean()),s3(rp.rmse.min()),s3(rp.rmse.max()),s3(pm.loc['XGBoost A','r2']),s3(pm.loc['XGBoost A','rmse']),
 s3(-fx.loc['Prior cumulative GPA','delta_rmse']),s3(c1.delta_mean),s3(c1.mean_lo),s3(c1.mean_hi),s3(c2.delta_sd),s3(c2.sd_lo),s3(c2.sd_hi),s3(pc.loc[2235,'mean']),str(int(cov.loc[2232,'new_programme']))]
res={e:(e in tex) for e in expect}; miss=[k for k,v in res.items() if not v]
print(len(expect),'checked; missing:',miss)
print('signs: last-sem MAE', s3(t.loc['Last semester GPA','mae']),'vs sel', s3(t.loc['Selected XGBoost','mae']))
print('fixed A-Ridge', fx.loc['Ridge'].round(3).to_dict()); print('A-B', fx.loc['XGBoost B'].round(3).to_dict())
