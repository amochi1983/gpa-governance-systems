import os
from pathlib import Path
import pandas as pd
import numpy as np
b=Path(__file__).resolve().parents[1];data=pd.read_pickle(b/'cache/cohort_audited.pkl');raw=Path(os.environ.get('OULAD_RAW_DIR','data/oulad'));a=pd.read_csv(raw/'assessments.csv');s=pd.read_csv(raw/'studentAssessment.csv');g=s.merge(a,on='id_assessment',validate='many_to_one');g=g[(g.assessment_type!='Exam')&(g.is_banked==0)&g.date_submitted.notna()];groups={key:h for key,h in g.groupby(['code_module','code_presentation','id_student'])};rows=[]
for row in data[data.presentation.str.startswith('2014')].itertuples():
 h=groups[(row.module,row.presentation,row.id_student)];past=h[(h.id_assessment!=row.id_assessment)&(h.date<row.target_day)&(h.date_submitted<row.origin)]
 rows.append(dict(context=row.module+'_'+row.presentation,n=1,source_count_match=int(len(past)==row.prior_submissions),target_in_primary=int((past.id_assessment==row.id_assessment).any()),future_in_primary=int((past.date_submitted>=row.origin).any()),past_events=len(past)))
out=pd.DataFrame(rows).groupby('context').sum();assert (out.source_count_match==out.n).all();assert out[['target_in_primary','future_in_primary']].to_numpy().sum()==0;out.to_csv(b/'results/independent_primary_provenance_check.csv');print('Verified original submission sources for',int(out.n.sum()),'evaluation rows.')
