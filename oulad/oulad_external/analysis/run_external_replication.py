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
 labels=s.set_index(['id_assessment','id_student']);schedule={k:g.date.to_numpy(float) for k,g in a[(a.assessment_type!='Exam')&a.date.notna()].groupby(['code_module','code_presentation'])}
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
    key=(target.id_assessment,e.id_student);lab=labels.loc[key] if key in labels.index else None
    if lab is not None and pd.notna(lab.date_submitted) and lab.date_submitted<origin:count['already_submitted']+=1;continue
    count['eligible']+=1
    if lab is not None and lab.is_banked==1:count['banked_target']+=1;continue
    if lab is None or not np.isfinite(lab.score) or not np.isfinite(lab.date_submitted) or lab.date_submitted<origin:count['unobserved_score']+=1;continue
    count['observed_score']+=1
    h=histories.get((m,p,e.id_student));f,last=feature_row(h,schedule[(m,p)],target,e.date_registration,float(lengths.loc[(m,p)]))
    assert last<origin;assert f['due_missing']>=0
    row=dict(module=m,presentation=p,id_student=int(e.id_student),id_assessment=int(target.id_assessment),target=float(lab.score),origin=origin,**f)
    for lag in [7,14,28]:
     sf,_=feature_row(h,schedule[(m,p)],target,e.date_registration,float(lengths.loc[(m,p)]),lag)
     row.update({f'{name}_lag{lag}':sf[name] for name in SCORE})
    rows.append(row)
   assert count['eligible']==count['observed_score']+count['unobserved_score']+count['banked_target'];flow.append(count)
 data=pd.DataFrame(rows);pd.DataFrame(flow).to_csv(OUT/'cohort_flow_by_assessment.csv',index=False)
 assert not data.duplicated(['id_assessment','id_student']).any()
 print('Built actual score records:',len(data),'matched pairs:',len(pairs),flush=True)
 allpred=[];fold_metrics=[];failures=[];foldlog=[]
 for m,trp,tep in pairs:
  tr=data[(data.module==m)&(data.presentation==trp)].copy();te=data[(data.module==m)&(data.presentation==tep)].copy()
  excluded=int(tr.id_student.isin(te.id_student).sum());tr=tr[~tr.id_student.isin(te.id_student)].copy()
  if min(len(tr),len(te))<100:failures.append(dict(module=m,train=trp,test=tep,reason='Fewer than 100 observed rows after student removal'));continue
  assert not set(tr.id_student)&set(te.id_student);assert max(lengths.loc[(m,trp)],lengths.loc[(m,tep)])<365
  context=m+'_'+tep;pred={'Training mean':np.repeat(tr.target.mean(),len(te))}
  means=tr.groupby('target_ordinal').target.mean();pred['Training ordinal mean']=te.target_ordinal.map(means).fillna(tr.target.mean()).to_numpy()
  for name in ['Ridge','XGBoost']:
   mod=pipeline(name,False);mod.fit(tr,tr.target);pred[name+' score-free']=mod.predict(te)
   for lag in [7,14,28]:
    train=tr.rename(columns={f'{k}_lag{lag}':k for k in SCORE});test=te.rename(columns={f'{k}_lag{lag}':k for k in SCORE})
    mod=pipeline(name,True);mod.fit(train,train.target);pred[name+f' assumed lag {lag}']=mod.predict(test)
  for name,v in pred.items():
   assert len(v)==len(te) and np.isfinite(v).all();fold_metrics.append(dict(context=context,model=name,n_train=len(tr),n_test=len(te),**metric(te.target,v)))
  z=te[['id_student','id_assessment','target']].copy();z['context']=context
  for name,v in pred.items():z[name]=v
  allpred.append(z)
  foldlog.append(dict(context=context,train_presentation=trp,test_presentation=tep,n_train=len(tr),n_test=len(te),train_students=int(tr.id_student.nunique()),test_students=int(te.id_student.nunique()),removed_training_rows=excluded,shared_students=0))
  print('Completed',context,'train',len(tr),'test',len(te),flush=True)
 pd.DataFrame(fold_metrics).to_csv(OUT/'context_metrics.csv',index=False);pd.DataFrame(foldlog).to_csv(OUT/'context_splits.csv',index=False);(OUT/'failed_contexts.json').write_text(json.dumps(failures,indent=2))
 predictions=pd.concat(allpred,ignore_index=True);modelnames=[c for c in predictions if c not in ['id_student','id_assessment','target','context']]

 predictions['y2']=predictions.target**2;predictions['n']=1
 for j,name in enumerate(modelnames):predictions[f'sse{j}']=(predictions.target-predictions[name])**2;predictions[f'sae{j}']=abs(predictions.target-predictions[name])
 cols=['n','target','y2']+[f'{k}{j}' for j in range(len(modelnames)) for k in ['sse','sae']]
 grouped=predictions.groupby('id_student')[cols].sum();arr=grouped.to_numpy();rng=np.random.default_rng(SEED);boot=[]
 for start in range(0,NBOOT,50):
  indices=rng.integers(0,len(arr),size=(min(50,NBOOT-start),len(arr)));totals=arr[indices].sum(axis=1);n,sy,sy2=totals[:,:3].T;sst=sy2-sy**2/n
  results=[]
  for j in range(len(modelnames)):
   sse=totals[:,3+2*j];sae=totals[:,4+2*j];results.append(np.stack([1-sse/sst,np.sqrt(sse/n),sae/n],axis=1))
  boot.append(np.stack(results,axis=1))
 boot=np.concatenate(boot);pooled=[]
 for j,name in enumerate(modelnames):
  point=metric(predictions.target,predictions[name]);lo,hi=np.percentile(boot[:,j,:],[2.5,97.5],axis=0)
  pooled.append(dict(model=name,n=len(predictions),students=len(grouped),**point,**{f'{k}_lo':float(v) for k,v in zip(['r2','rmse','mae'],lo)},**{f'{k}_hi':float(v) for k,v in zip(['r2','rmse','mae'],hi)}))
 pooled=pd.DataFrame(pooled);pooled.to_csv(OUT/'pooled_metrics.csv',index=False)
 comparisons=[]
 for left,right in [('XGBoost score-free','Ridge score-free'),('Ridge score-free','Training ordinal mean'),('XGBoost score-free','Training ordinal mean')]+[(name+' assumed lag '+str(lag),name+' score-free') for name in ['Ridge','XGBoost'] for lag in [7,14,28]]:
  li=modelnames.index(left);ri=modelnames.index(right);delta=boot[:,li,:]-boot[:,ri,:];lo,hi=np.percentile(delta,[2.5,97.5],axis=0);point=pooled.set_index('model').loc[left,['r2','rmse','mae']]-pooled.set_index('model').loc[right,['r2','rmse','mae']]
  comparisons.append(dict(left=left,right=right,**{f'delta_{k}':float(point[k]) for k in ['r2','rmse','mae']},**{f'{k}_lo':float(v) for k,v in zip(['r2','rmse','mae'],lo)},**{f'{k}_hi':float(v) for k,v in zip(['r2','rmse','mae'],hi)}))
 pd.DataFrame(comparisons).to_csv(OUT/'paired_differences.csv',index=False)
 coverage=data.groupby(['module','presentation']).agg(observed_rows=('target','size'),students=('id_student','nunique'),score_mean=('target','mean'),score_sd=('target','std'))
 coverage.to_csv(OUT/'observed_cohort_summary.csv')
 meta=dict(protocol_date='2026-10-24',raw_source=str(raw),input_tables=meta,matched_contexts=len(pairs),completed_contexts=len(foldlog),test_records=len(predictions),test_students=len(grouped),bootstrap_draws=NBOOT,bootstrap_seed=SEED,models_fixed=PARAM,boundary_tests=checks,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__))
 (OUT/'replication_summary.json').write_text(json.dumps(meta,indent=2))
 fig,ax=plt.subplots(figsize=(7,3.8));d=pd.DataFrame(fold_metrics);order=[x['context'] for x in foldlog]
 for name in ['Training ordinal mean','Ridge score-free','XGBoost score-free']:
  z=d[d.model==name].set_index('context').loc[order];ax.plot(range(len(z)),z.r2,'o-',label=name)
 ax.axhline(0,color='grey',lw=.8);ax.set_xticks(range(len(order)),order,rotation=55,ha='right');ax.set_ylabel('R-squared');ax.set_xlabel('2014 module-season evaluation context');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'external_contexts.png',dpi=220);plt.close(fig)
 print(pooled.round(4).to_string(index=False));print('Integrity checks:',checks);print('Failures:',failures)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--raw-dir',type=Path,default=Path(os.environ.get('OULAD_RAW_DIR','data/oulad')));args=parser.parse_args();run(args.raw_dir)
