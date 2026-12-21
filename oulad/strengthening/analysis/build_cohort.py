import os
"""External assessment-score replication; independent of the companion OULAD analysis."""
from pathlib import Path
import argparse,json,hashlib,platform,warnings
import numpy as np
import pandas as pd
import sklearn,xgboost
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from xgboost import XGBRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[1];OUT=BASE/'results';FIG=BASE/'figures'
NBOOT=2000;SEED=20261024
NUM=['target_day','target_ordinal','target_weight','presentation_length','registration_day','prior_due','prior_submissions','due_submitted','due_missing','submission_recency','mean_lateness','ontime_proportion']
SCORE=['score_count','score_mean','score_latest','score_std']
PARAM=dict(n_estimators=100,max_depth=6,learning_rate=.1,subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=2)
def feature_row(history,scheduled,target,registration,length,lag=None):
 origin=float(target.date)-14
 if history is None: h=np.empty((0,5))
 else: h=history[(history[:,0]!=target.id_assessment)&(history[:,1]<target.date)&(history[:,2]<origin)&(history[:,4]==0)]
 due_n=int((scheduled<origin).sum()); due_sub=int((h[:,1]<origin).sum()) if len(h) else 0
 f=dict(target_day=float(target.date),target_ordinal=int(target.ordinal),target_weight=float(target.weight),presentation_length=length,registration_day=registration,prior_due=due_n,prior_submissions=len(h),due_submitted=due_sub,due_missing=due_n-due_sub,submission_recency=origin-float(h[:,2].max()) if len(h) else np.nan,mean_lateness=float((h[:,2]-h[:,1]).mean()) if len(h) else np.nan,ontime_proportion=float((h[:,2]<=h[:,1]).mean()) if len(h) else np.nan)
 if lag is not None:
  scores=h[(np.maximum(h[:,1],h[:,2])+lag<origin)&np.isfinite(h[:,3])]
  f.update(score_count=len(scores),score_mean=float(scores[:,3].mean()) if len(scores) else np.nan,score_latest=float(scores[np.argmax(scores[:,2]),3]) if len(scores) else np.nan,score_std=float(scores[:,3].std()) if len(scores) else np.nan)
 return f,float(h[:,2].max()) if len(h) else -np.inf

def boundary_tests():
 from types import SimpleNamespace
 t=SimpleNamespace(date=100,id_assessment=99,ordinal=3,weight=20)
 h=np.array([[1,20,18,60,0],[2,60,86,70,0],[99,100,85,100,0],[3,80,87,90,0],[4,30,31,88,1]],dtype=float)
 f,maxdate=feature_row(h,np.array([20,30,60,80]),t,-10,260)
 assert f['prior_submissions']==1 and maxdate==18                                        
 f2,_=feature_row(np.column_stack([h[:,:3],np.repeat(999,len(h)),h[:,4]]),np.array([20,30,60,80]),t,-10,260)
 assert all((f[k]==f2[k]) or (np.isnan(f[k]) and np.isnan(f2[k])) for k in f)
 g,_=feature_row(h,np.array([20,30,60,80]),t,-10,260,lag=7)
 assert g['score_count']==1 and g['score_mean']==60
 h2=np.array([[1,79,79,65,0]],dtype=float)
 g,_=feature_row(h2,np.array([79]),t,-10,260,lag=7)
 assert g['score_count']==0                           
 return dict(strict_cutoff=True,target_excluded=True,banked_excluded=True,primary_score_independent=True,release_delay_boundary=True)

def pipeline(model,with_scores):
 cols=NUM+(SCORE if with_scores else [])
 pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),cols)])
 learner=Ridge(alpha=1.) if model=='Ridge' else XGBRegressor(**PARAM)
 return make_pipeline(pre,learner)
def metric(y,p):return dict(r2=float(r2_score(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),mae=float(mean_absolute_error(y,p)))

def run(raw):
 checks=boundary_tests();meta=[]
 manifest=json.loads((BASE/'source_metadata/source_manifest.json').read_text(encoding='utf-8'))
 for name in ['assessments.csv','studentAssessment.csv','studentRegistration.csv','courses.csv']:
  data=(raw/name).read_bytes();sha=hashlib.sha256(data).hexdigest();official=next(x for x in manifest if x['file']==name)
  assert sha==official['sha256'],name
  meta.append(dict(file=name,sha256=sha,source_url=official['source_url'],citation=official['citation'],license=official['license']))
 (BASE/'source_metadata/source_manifest.json').write_text(json.dumps(meta,indent=2))
 a=pd.read_csv(raw/'assessments.csv');s=pd.read_csv(raw/'studentAssessment.csv');r=pd.read_csv(raw/'studentRegistration.csv');courses=pd.read_csv(raw/'courses.csv')
 assert not a.id_assessment.duplicated().any();assert not s.duplicated(['id_assessment','id_student']).any();assert not r.duplicated(['code_module','code_presentation','id_student']).any()
 assert ((s.score.dropna()>=0)&(s.score.dropna()<=100)).all()
 a=a.sort_values(['code_module','code_presentation','date','id_assessment']);a['ordinal']=a.groupby(['code_module','code_presentation','assessment_type']).cumcount()+1
 events=s.merge(a,on='id_assessment',validate='many_to_one');events=events[(events.assessment_type!='Exam')&events.date.notna()&events.date_submitted.notna()]
 checks['training_target_submissions_before_next_cohort']=bool(events[(events.code_presentation.str.startswith('2013'))&(events.assessment_type=='TMA')].date_submitted.max()<365)
 assert checks['training_target_submissions_before_next_cohort']
 histories={key:g[['id_assessment','date','date_submitted','score','is_banked']].to_numpy(float) for key,g in events.groupby(['code_module','code_presentation','id_student'],sort=False)}
 labels={(x.id_assessment,x.id_student):x for x in s.itertuples()};schedule={k:g.date.to_numpy(float) for k,g in a[(a.assessment_type!='Exam')&a.date.notna()].groupby(['code_module','code_presentation'])}
 lengths=courses.set_index(['code_module','code_presentation']).module_presentation_length
 presentations=set(zip(courses.code_module,courses.code_presentation));pairs=[(m,'2013'+season,'2014'+season) for m in sorted(courses.code_module.unique()) for season in ['B','J'] if (m,'2013'+season) in presentations and (m,'2014'+season) in presentations]
 contexts=set((m,p) for m,tr,te in pairs for p in [tr,te]);enrol={k:g for k,g in r.groupby(['code_module','code_presentation'])}
 rows=[];flow=[]
 for m,p in sorted(contexts):
  targets=a[(a.code_module==m)&(a.code_presentation==p)&(a.assessment_type=='TMA')&(a.date>=60)].copy()
  for target in targets.itertuples():
   origin=float(target.date)-14;count=dict(module=m,presentation=p,target_id=int(target.id_assessment),origin=origin,registered_rows=len(enrol[(m,p)]),ineligible_registration=0,prior_withdrawal=0,already_submitted=0,eligible=0,observed_score=0,unobserved_score=0,banked_target=0)
   for e in enrol[(m,p)].itertuples():
    if not np.isfinite(e.date_registration) or e.date_registration>=origin:count['ineligible_registration']+=1;continue
    if np.isfinite(e.date_unregistration) and e.date_unregistration<origin:count['prior_withdrawal']+=1;continue
    key=(target.id_assessment,e.id_student);lab=labels.get(key)
    if lab is not None and pd.notna(lab.date_submitted) and lab.date_submitted<origin:count['already_submitted']+=1;continue
    count['eligible']+=1
    if lab is not None and lab.is_banked==1:count['banked_target']+=1;continue
    if lab is None or not np.isfinite(lab.score) or not np.isfinite(lab.date_submitted) or lab.date_submitted<origin:count['unobserved_score']+=1;continue
    count['observed_score']+=1
    h=histories.get((m,p,e.id_student));f,last=feature_row(h,schedule[(m,p)],target,e.date_registration,float(lengths.loc[(m,p)]))
    assert last<origin;assert f['due_missing']>=0
    row=dict(module=m,presentation=p,id_student=int(e.id_student),id_assessment=int(target.id_assessment),target=float(lab.score),target_submission_day=float(lab.date_submitted),origin=origin,**f)
    for lag in [7,14,28]:
     sf,_=feature_row(h,schedule[(m,p)],target,e.date_registration,float(lengths.loc[(m,p)]),lag)
     row.update({f'{name}_lag{lag}':sf[name] for name in SCORE})
    rows.append(row)
   assert count['eligible']==count['observed_score']+count['unobserved_score']+count['banked_target'];flow.append(count)
 data=pd.DataFrame(rows);pd.DataFrame(flow).to_csv(OUT/'cohort_flow_by_assessment.csv',index=False)
 assert not data.duplicated(['id_assessment','id_student']).any()
 print('Built actual score records:',len(data),'matched pairs:',len(pairs),flush=True)
 data.to_pickle(BASE/'cache/cohort.pkl')
 (BASE/'cache/paired_contexts.json').write_text(json.dumps(pairs))
 print('Saved locally generated public cohort cache',len(data),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--raw-dir',type=Path,default=Path(os.environ.get('OULAD_RAW_DIR','data/oulad')));args=parser.parse_args();run(args.raw_dir)
