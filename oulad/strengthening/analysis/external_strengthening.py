import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
from model_utils import NUM,SCORE,SUB,XGB_CONFIGS,ext_model,metric,clustered_report
BASE=Path(__file__).resolve().parents[1];OUT=BASE/'results';RAW=Path(os.environ.get('OULAD_RAW_DIR','data/oulad'))
def variants(data,variant):
 if variant=='score-free':return data.copy(),[]
 lag=int(variant[3:]);return data.rename(columns={f'{k}_lag{lag}':k for k in SCORE}).copy(),SCORE

def main():
 data=pd.read_pickle(BASE/'cache/cohort.pkl');pairs=json.loads((BASE/'cache/paired_contexts.json').read_text());ids=np.sort(data.loc[data.presentation.str.startswith('2013'),'id_student'].unique());rng=np.random.default_rng(20261024);held=set(rng.choice(ids,size=int(np.ceil(.2*len(ids))),replace=False))

 a=pd.read_csv(RAW/'assessments.csv');s=pd.read_csv(RAW/'studentAssessment.csv');events=s.merge(a,on='id_assessment',validate='many_to_one');events=events[(events.assessment_type!='Exam')&(events.is_banked==0)&events.score.notna()&events.date_submitted.notna()];groups={k:g for k,g in events.groupby(['code_module','code_presentation','id_student'])}
 invalid={k:[] for k in ['all_count','all_mean','all_latest','all_std','other_count','other_mean','other_latest','other_std','all_future','other_future','includes_target']}
 for row in data.itertuples():
  g=groups[(row.module,row.presentation,row.id_student)];other=g[g.id_assessment!=row.id_assessment]
  for prefix,h in [('all',g),('other',other)]:
   invalid[prefix+'_count'].append(len(h));invalid[prefix+'_mean'].append(h.score.mean());invalid[prefix+'_latest'].append(h.loc[h.date_submitted.idxmax(),'score'] if len(h) else np.nan);invalid[prefix+'_std'].append(h.score.std(ddof=0) if len(h) else np.nan);invalid[prefix+'_future'].append(bool((h.date_submitted>=row.origin).any()))
  invalid['includes_target'].append(bool((g.id_assessment==row.id_assessment).any()))
 for name,value in invalid.items():data[name]=value
 data.to_pickle(BASE/'cache/cohort_audited.pkl')
 inner=[];foldlog=[];skipped=[]
 for m,trp,tep in pairs:
  train=data[(data.module==m)&(data.presentation==trp)].copy();test=data[(data.module==m)&(data.presentation==tep)];train=train[~train.id_student.isin(test.id_student)]
  for day in sorted(train.target_day.unique())[-2:]:
   val=train[(train.target_day==day)&train.id_student.isin(held)];origin=day-14
   fit=train[(train.target_day<day)&~train.id_student.isin(held)&(np.maximum(train.target_day,train.target_submission_day)+14<origin)]
   log=dict(context=m+'_'+tep,validation_deadline=float(day),origin=float(origin),n_fit=len(fit),n_val=len(val))
   if len(fit)<100 or len(val)<20:skipped.append(log);continue
   assert not set(fit.id_student)&set(val.id_student);assert fit.target_day.max()<day;assert (np.maximum(fit.target_day,fit.target_submission_day)+14<origin).all()
   inner.append((fit,val,log));foldlog.append(log)
 pd.DataFrame(foldlog).to_csv(OUT/'external_inner_folds.csv',index=False);(OUT/'external_skipped_inner_folds.json').write_text(json.dumps(skipped,indent=2));assert len(inner)>0
 print('Usable temporal/student-disjoint inner folds',len(inner),flush=True)
 cv=[];selected=[]
 for variant in ['score-free','lag7','lag14','lag28']:
  candidates=[]
  for family in ['full','submission-only']:
   for alpha in [1,10,100,1000]:candidates.append(dict(learner='Ridge',features=family,alpha=alpha,tag=f'Ridge_{family}_{alpha}'))
  for config in XGB_CONFIGS:candidates.append(dict(learner='XGBoost',features='full',alpha=None,config=config,tag='XGBoost_'+config['tag']))
  for cand in candidates:
   sse=0;n=0
   for fit,val,log in inner:
    tr,scorecols=variants(fit,variant);te,_=variants(val,variant);cols=(NUM if cand['features']=='full' else SUB)+scorecols;model=ext_model(cand['learner'],cols,alpha=cand.get('alpha',1),config=cand.get('config'));model.fit(tr,tr.target);p=model.predict(te);err=float(((val.target-p)**2).sum());sse+=err;n+=len(val)
    cv.append(dict(variant=variant,candidate=cand['tag'],context=log['context'],validation_deadline=log['validation_deadline'],n=len(val),sse=err,rmse=float(np.sqrt(err/len(val)))))
   cand['inner_rmse']=float(np.sqrt(sse/n));cand['variant']=variant
  for learner in ['Ridge','XGBoost']:
   chosen=min((c for c in candidates if c['learner']==learner),key=lambda c:c['inner_rmse']);selected.append(chosen)
  print('2013-only selected',variant,[(x['tag'],round(x['inner_rmse'],3)) for x in selected if x['variant']==variant],flush=True)
 pd.DataFrame(cv).to_csv(OUT/'external_all_inner_candidate_scores.csv',index=False);(OUT/'external_selected_configs.json').write_text(json.dumps(selected,indent=2));allpred=[];metrics=[];diag=[];shifts=[];contributions=[];audit=[];reproduction=[]
 old=pd.read_csv(BASE.parent/'oulad_external/results/context_metrics.csv').set_index(['context','model'])
 for m,trp,tep in pairs:
  tr=data[(data.module==m)&(data.presentation==trp)].copy();te=data[(data.module==m)&(data.presentation==tep)].copy();tr=tr[~tr.id_student.isin(te.id_student)].copy();context=m+'_'+tep
  mean=tr.target.mean();ordinal=te.target_ordinal.map(tr.groupby('target_ordinal').target.mean()).fillna(mean).to_numpy();pred={'Ordinal mean':ordinal}
  for family in ['Ridge','XGBoost']:
   model=ext_model(family,NUM);model.fit(tr,tr.target);p=model.predict(te);pred['Original '+family+' score-free']=p
   diff=abs(metric(te.target,p)['r2']-old.loc[(context,family+' score-free'),'r2']);assert diff<1e-9;reproduction.append(dict(context=context,model=family,r2_abs_difference=diff))
   if family=='Ridge':
    pre=model[0];xt=pre.transform(tr);xv=pre.transform(te);sv=np.linalg.svd(xt,compute_uv=False);nonzero=sv[sv>sv[0]*1e-10];coef=model[-1].coef_;names=pre.get_feature_names_out()
    diag.append(dict(context=context,pred_min=float(p.min()),pred_max=float(p.max()),outside_0_100=float(((p<0)|(p>100)).mean()),rmse=metric(te.target,p)['rmse'],clipped_rmse=metric(te.target,np.clip(p,0,100))['rmse'],transformed_columns=xt.shape[1],numerical_rank=len(nonzero),nonzero_condition=float(nonzero[0]/nonzero[-1]),max_abs_coefficient=float(abs(coef).max())))
    for name,contribution in zip(names,(xv.mean(axis=0)-xt.mean(axis=0))*coef):contributions.append(dict(context=context,feature=name,mean_prediction_shift_contribution=float(contribution)))
  for col in NUM:
   lo,hi=tr[col].min(),tr[col].max();sd=tr[col].std();shifts.append(dict(context=context,feature=col,train_min=float(lo),train_max=float(hi),test_min=float(te[col].min()),test_max=float(te[col].max()),outside_train_range=float(((te[col]<lo)|(te[col]>hi)).mean()),standardized_mean_shift=float((te[col].mean()-tr[col].mean())/sd) if sd>0 else None))
  for cand in selected:
   train,scorecols=variants(tr,cand['variant']);test,_=variants(te,cand['variant']);cols=(NUM if cand['features']=='full' else SUB)+scorecols;model=ext_model(cand['learner'],cols,alpha=cand.get('alpha',1),config=cand.get('config'));model.fit(train,train.target);name='Selected '+cand['learner']+' '+cand['variant'];pred[name]=model.predict(test)
  for lag in [7,14,28]:
   for field,label in [('score_mean','Historical mean'),('score_latest','Latest grade')]:pred[f'{label} lag{lag}']=te[f'{field}_lag{lag}'].fillna(pd.Series(ordinal,index=te.index)).to_numpy()
  for prefix,label in [('other','INVALID future excluding target'),('all','INVALID full including target')]:
   train=tr.copy();test=te.copy()
   for field,short in [('score_count','count'),('score_mean','mean'),('score_latest','latest'),('score_std','std')]:train[field]=tr[prefix+'_'+short];test[field]=te[prefix+'_'+short]
   model=ext_model('XGBoost',NUM+SCORE);model.fit(train,train.target);pred[label]=model.predict(test)

  train,_=variants(tr,'lag14');test,_=variants(te,'lag14');model=ext_model('XGBoost',NUM+SCORE);model.fit(train,train.target);pred['Fixed XGBoost lag14']=model.predict(test)
  audit.append(dict(context=context,n=len(te),target_in_full_summary=int(te.includes_target.sum()),future_in_full_summary=int(te.all_future.sum()),future_in_target_excluded_summary=int(te.other_future.sum()),primary_target_sources=0,primary_future_submissions=0,grade_release_evidence='Not supplied; all assumed-delay grade models remain conditional'))
  for name,p in list(pred.items()):
   if name.startswith(('Selected ','Original ')):pred[name+' clipped']=np.clip(p,0,100)
  z=te[['id_student','target']].copy();z['context']=context
  for name,p in pred.items():z[name]=p;metrics.append(dict(context=context,model=name,n=len(te),**metric(te.target,p)))
  allpred.append(z);print('External final fits',context,flush=True)
 for name,rows in [('external_fixed_reproduction',reproduction),('external_ridge_diagnostics',diag),('external_feature_support',shifts),('external_ridge_shift_contributions',contributions),('external_provenance_controls',audit),('external_context_metrics',metrics)]:pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
 frame=pd.concat(allpred,ignore_index=True);frame.to_pickle(BASE/'cache/external_predictions.pkl');models=[c for c in frame if c not in ['id_student','target','context']]
 comparisons=[('Selected Ridge score-free','Ordinal mean'),('Selected XGBoost score-free','Ordinal mean'),('Selected Ridge score-free','Original Ridge score-free'),('Selected XGBoost score-free','Original XGBoost score-free'),('INVALID future excluding target','Fixed XGBoost lag14'),('INVALID full including target','Fixed XGBoost lag14'),('INVALID full including target','INVALID future excluding target')]
 comparisons += [('Selected XGBoost score-free','Selected Ridge score-free')]
 comparisons += [('Selected '+family+' lag'+str(lag),baseline+' lag'+str(lag)) for family in ['Ridge','XGBoost'] for lag in [7,14,28] for baseline in ['Historical mean','Latest grade']]
 table=clustered_report(frame,models,OUT/'external',comparisons);pd.DataFrame(metrics).groupby('model')[['r2','rmse','mae']].agg(['mean','median','min','max']).to_csv(OUT/'external_macro_context_metrics.csv')
 print(table[['model','r2','rmse']].round(4).to_string(index=False));print('All selected configurations and negative results retained.',flush=True)
if __name__=='__main__':main()
