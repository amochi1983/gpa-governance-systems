from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
NUM=['target_day','target_ordinal','target_weight','presentation_length','registration_day','prior_due','prior_submissions','due_submitted','due_missing','submission_recency','mean_lateness','ontime_proportion']
SCORE=['score_count','score_mean','score_latest','score_std']
SUB=[x for x in NUM if x not in ['target_day','target_ordinal','target_weight','presentation_length']]
XGB_CONFIGS=[dict(tag='original',max_depth=6,learning_rate=.1,reg_lambda=1,min_child_weight=1),dict(tag='shallow3',max_depth=3,learning_rate=.05,reg_lambda=10,min_child_weight=10),dict(tag='shallow2',max_depth=2,learning_rate=.05,reg_lambda=10,min_child_weight=10)]
def metric(y,p):return dict(r2=float(r2_score(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),mae=float(mean_absolute_error(y,p)))
def ext_model(family,columns,alpha=1,config=None):
 pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),columns)])
 if family=='Ridge':learner=Ridge(alpha=alpha)
 else:
  config=dict(config or XGB_CONFIGS[0]);config.pop('tag',None)
  learner=XGBRegressor(n_estimators=100,subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=2,**config)
 return make_pipeline(pre,learner)
def clustered_report(frame,models,out,comparisons,seed=20261024,nboot=2000,student='id_student',target='target'):
 out=Path(out);z=frame[[student,target]+models].copy();z['n']=1;z['y2']=z[target]**2
 for i,m in enumerate(models):z[f'e{i}']=(z[target]-z[m])**2;z[f'a{i}']=abs(z[target]-z[m])
 cols=['n',target,'y2']+[f'{k}{i}' for i in range(len(models)) for k in ['e','a']];a=z.groupby(student)[cols].sum().to_numpy();rng=np.random.default_rng(seed);boots=[]
 for start in range(0,nboot,10):
  ix=rng.integers(0,len(a),size=(min(10,nboot-start),len(a)));s=a[ix].sum(axis=1);n,sy,sy2=s[:,:3].T;sst=sy2-sy**2/n;res=[]
  for i in range(len(models)):res.append(np.stack([1-s[:,3+2*i]/sst,np.sqrt(s[:,3+2*i]/n),s[:,4+2*i]/n],axis=1))
  boots.append(np.stack(res,axis=1))
 boot=np.concatenate(boots);rows=[]
 for i,m in enumerate(models):
  lo,hi=np.percentile(boot[:,i,:],[2.5,97.5],axis=0);rows.append(dict(model=m,n=len(z),students=len(a),**metric(z[target],z[m]),**{f'{k}_lo':float(v) for k,v in zip(['r2','rmse','mae'],lo)},**{f'{k}_hi':float(v) for k,v in zip(['r2','rmse','mae'],hi)}))
 table=pd.DataFrame(rows);table.to_csv(out/'pooled_metrics.csv',index=False);rows=[];indexed=table.set_index('model')
 for left,right in comparisons:
  delta=boot[:,models.index(left),:]-boot[:,models.index(right),:];lo,hi=np.percentile(delta,[2.5,97.5],axis=0)
  rows.append(dict(left=left,right=right,**{f'delta_{k}':float(indexed.loc[left,k]-indexed.loc[right,k]) for k in ['r2','rmse','mae']},**{f'{k}_lo':float(v) for k,v in zip(['r2','rmse','mae'],lo)},**{f'{k}_hi':float(v) for k,v in zip(['r2','rmse','mae'],hi)}))
 pd.DataFrame(rows).to_csv(out/'paired_differences.csv',index=False);return table
