"""Build the prepared panel from the authorized workbook following PROTOCOL_FROZEN.md (section 'Panel construction')."""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
x = pd.read_excel(src)
x.columns = ['EMPLID', 'STRM', 'PROG', 'LEVEL', 'HOURS', 'POINTS', 'SGPA', 'CGPA']
x['STRM'] = x.STRM.astype(int)
assert not x.duplicated(['EMPLID', 'STRM']).any()
obs = x[x.HOURS > 0].sort_values(['EMPLID', 'STRM']).copy()          # rule 1
g = obs.groupby('EMPLID')
obs['CUM_GPA_PREV'] = g.CGPA.shift(1)
obs['UNT_PRGRSS_PREV'] = g.HOURS.shift(1)
obs['GRD_PTS_PREV'] = (obs.POINTS / obs.HOURS).groupby(obs.EMPLID).shift(1)
obs['SEMESTER_PROGRESSION'] = g.cumcount()                            # earlier observed terms
first = g.CGPA.transform('first')
lag2 = g.CGPA.shift(2)
obs['GPA_TREND_3SEM'] = obs.CUM_GPA_PREV - lag2.fillna(first)
obs['GPA_CHANGE_RATE'] = (obs.CUM_GPA_PREV - first) / obs.SEMESTER_PROGRESSION.replace(0, np.nan)
obs['ACAD_PROG_PREV'] = g.PROG.shift(1)
obs['ACAD_LEVEL_PREV'] = g.LEVEL.shift(1)
obs['TARGET_GPA'] = obs.SGPA
obs['REF_LAST_SGPA'] = g.SGPA.shift(1)                                 # reference-only, all observed terms
obs['REF_HIST_SGPA_MEAN'] = g.SGPA.transform(lambda s: s.shift(1).expanding().mean())
panel = obs[obs.SEMESTER_PROGRESSION >= 1].copy()                     # rule 2
cols = ['EMPLID', 'STRM', 'TARGET_GPA', 'CUM_GPA_PREV', 'GRD_PTS_PREV', 'UNT_PRGRSS_PREV', 'SEMESTER_PROGRESSION',
        'GPA_TREND_3SEM', 'GPA_CHANGE_RATE', 'ACAD_PROG_PREV', 'ACAD_LEVEL_PREV', 'REF_LAST_SGPA', 'REF_HIST_SGPA_MEAN']
panel = panel[cols]
assert panel.isna().sum().sum() == 0, panel.isna().sum()
assert np.isfinite(panel.select_dtypes('number')).all().all()
panel.to_csv(out, index=False)
summary = dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), workbook_rows=len(x), workbook_students=int(x.EMPLID.nunique()),
               observed_term_rows=len(obs), zero_hour_rows_excluded=int((x.HOURS == 0).sum()), first_observed_rows_excluded=int((obs.SEMESTER_PROGRESSION == 0).sum()),
               panel_rows=len(panel), panel_students=int(panel.EMPLID.nunique()), panel_terms=sorted(int(t) for t in panel.STRM.unique()),
               rows_per_term={int(k): int(v) for k, v in panel.groupby('STRM').size().items()}, programmes=int(panel.ACAD_PROG_PREV.nunique()),
               points_hours_vs_sgpa_mismatch_gt_0_01=int((abs(obs.POINTS / obs.HOURS - obs.SGPA) > 0.01).sum()),
               panel_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
Path(out.with_suffix('.summary.json')).write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
