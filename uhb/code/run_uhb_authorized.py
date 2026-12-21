"""UHB analyses on the authorized panel, implementing PROTOCOL_FROZEN.md.
Model code, grids, seeds and bootstrap are copied from the original study's scripts
(reproduce_revision.py, real_data_protocol_sensitivity.py, uhb_strengthening.py, model_utils.py);
only the evaluation terms follow the frozen protocol."""
import sys, json, hashlib, itertools, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn, xgboost
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import warnings; warnings.filterwarnings('ignore', category=UserWarning)

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
EVAL = 2242; ORIGINS = [2232, 2235, 2241, 2242]; STRESS = [2232, 2235, 2241]
NUM = ['CUM_GPA_PREV', 'UNT_PRGRSS_PREV', 'SEMESTER_PROGRESSION', 'GPA_TREND_3SEM', 'GPA_CHANGE_RATE']; CAT = ['ACAD_PROG_PREV', 'ACAD_LEVEL_PREV']
PARAM = dict(n_estimators=100, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, random_state=42, n_jobs=2)
XGB_CONFIGS = [dict(tag='original', max_depth=6, learning_rate=.1, reg_lambda=1, min_child_weight=1), dict(tag='shallow3', max_depth=3, learning_rate=.05, reg_lambda=10, min_child_weight=10), dict(tag='shallow2', max_depth=2, learning_rate=.05, reg_lambda=10, min_child_weight=10)]

def metrics(y, p): return [r2_score(y, p), np.sqrt(mean_squared_error(y, p)), mean_absolute_error(y, p)]
def metric(y, p): r, rm, ma = metrics(y, p); return dict(r2=float(r), rmse=float(rm), mae=float(ma))

def estimator(name):
    cols = NUM + (['GRD_PTS_PREV'] if name == 'XGBoost B' else [])
    pre = ColumnTransformer([('num', StandardScaler(), cols), ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), CAT)])
    model = Ridge(alpha=1.) if name == 'Ridge' else LinearRegression() if name == 'Linear regression' else XGBRegressor(**PARAM)
    return make_pipeline(pre, model)

def evaluate(train, test):
    p = {}
    for name in ['XGBoost A', 'XGBoost B', 'Ridge', 'Linear regression']:
        m = estimator(name); m.fit(train, train.TARGET_GPA); p[name] = m.predict(test)
    p['Prior cumulative GPA'] = test.CUM_GPA_PREV.to_numpy()
    p['Training mean'] = np.repeat(train.TARGET_GPA.mean(), len(test))
    p['Programme mean'] = test.ACAD_PROG_PREV.map(train.groupby('ACAD_PROG_PREV').TARGET_GPA.mean()).fillna(train.TARGET_GPA.mean()).to_numpy()
    return p

def cand_model(c):
    cols = NUM + (['GRD_PTS_PREV'] if c['scenario'] == 'B' else [])
    pre = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), cols), ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), CAT)])
    if c['family'] == 'Ridge': learner = Ridge(alpha=c['alpha'])
    else:
        cfg = dict(c['config']); cfg.pop('tag', None); learner = XGBRegressor(n_estimators=100, subsample=.8, colsample_bytree=.8, random_state=42, n_jobs=2, **cfg)
    return make_pipeline(pre, learner)

def clustered_report(frame, models, out, comparisons, seed=20261024, nboot=2000):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    z = frame[['id_student', 'target'] + models].copy(); z['n'] = 1; z['y2'] = z.target ** 2
    for i, m in enumerate(models): z[f'e{i}'] = (z.target - z[m]) ** 2; z[f'a{i}'] = abs(z.target - z[m])
    cols = ['n', 'target', 'y2'] + [f'{k}{i}' for i in range(len(models)) for k in ['e', 'a']]
    a = z.groupby('id_student')[cols].sum().to_numpy(); rng = np.random.default_rng(seed); boots = []
    for start in range(0, nboot, 10):
        ix = rng.integers(0, len(a), size=(min(10, nboot - start), len(a))); s = a[ix].sum(axis=1); n, sy, sy2 = s[:, :3].T; sst = sy2 - sy ** 2 / n
        boots.append(np.stack([np.stack([1 - s[:, 3 + 2 * i] / sst, np.sqrt(s[:, 3 + 2 * i] / n), s[:, 4 + 2 * i] / n], axis=1) for i in range(len(models))], axis=1))
    boot = np.concatenate(boots); rows = []
    for i, m in enumerate(models):
        lo, hi = np.percentile(boot[:, i, :], [2.5, 97.5], axis=0)
        rows.append(dict(model=m, n=len(z), students=len(a), **metric(z.target, z[m]), **{f'{k}_lo': float(v) for k, v in zip(['r2', 'rmse', 'mae'], lo)}, **{f'{k}_hi': float(v) for k, v in zip(['r2', 'rmse', 'mae'], hi)}))
    table = pd.DataFrame(rows); table.to_csv(out / 'pooled_metrics.csv', index=False); ind = table.set_index('model'); rows = []
    for l, r in comparisons:
        d = boot[:, models.index(l), :] - boot[:, models.index(r), :]; lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        rows.append(dict(left=l, right=r, **{f'delta_{k}': float(ind.loc[l, k] - ind.loc[r, k]) for k in ['r2', 'rmse', 'mae']}, **{f'{k}_lo': float(v) for k, v in zip(['r2', 'rmse', 'mae'], lo)}, **{f'{k}_hi': float(v) for k, v in zip(['r2', 'rmse', 'mae'], hi)}))
    pd.DataFrame(rows).to_csv(out / 'paired_differences.csv', index=False); return table

d = pd.read_csv(SRC).sort_values(['EMPLID', 'STRM'])
assert not d.duplicated(['EMPLID', 'STRM']).any() and d.isna().sum().sum() == 0
d['last_semester'] = d.REF_LAST_SGPA; d['observed_history_mean'] = d.REF_HIST_SGPA_MEAN  # protocol: all earlier observed terms (v2)
d['target'] = d.TARGET_GPA; d['id_student'] = d.EMPLID

# ---------- 1. Fixed benchmark, primary term ----------
train = d[d.STRM < EVAL]; test = d[d.STRM == EVAL]; y = test.TARGET_GPA.to_numpy(); preds = evaluate(train, test)
rng = np.random.default_rng(20261024); ix = rng.integers(0, len(y), size=(2000, len(y))); boot = {}; res = []
for name, p in preds.items():
    b = np.array([metrics(y[k], p[k]) for k in ix]); boot[name] = b; lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    res.append(dict(model=name, **metric(y, p), **{f'{k}_{e}': float(v) for e, vals in [('lo', lo), ('hi', hi)] for k, v in zip(['r2', 'rmse', 'mae'], vals)}))
primary = pd.DataFrame(res); primary.to_csv(OUT / 'primary_metrics.csv', index=False); pi = primary.set_index('model'); paired = []
for c in ['Ridge', 'Prior cumulative GPA', 'XGBoost B']:
    dd = boot['XGBoost A'] - boot[c]
    paired.append(dict(comparator=c, delta_r2=float(pi.loc['XGBoost A', 'r2'] - pi.loc[c, 'r2']), r2_lo=float(np.percentile(dd[:, 0], 2.5)), r2_hi=float(np.percentile(dd[:, 0], 97.5)), delta_rmse=float(pi.loc['XGBoost A', 'rmse'] - pi.loc[c, 'rmse']), rmse_lo=float(np.percentile(dd[:, 1], 2.5)), rmse_hi=float(np.percentile(dd[:, 1], 97.5))))
pd.DataFrame(paired).to_csv(OUT / 'paired_differences.csv', index=False)
roll = []
for t in ORIGINS:
    tr = d[d.STRM < t]; te = d[d.STRM == t]
    for name, p in evaluate(tr, te).items(): roll.append(dict(term=t, model=name, n_train=len(tr), n_test=len(te), **metric(te.TARGET_GPA, p)))
pd.DataFrame(roll).to_csv(OUT / 'rolling_metrics.csv', index=False)
period = d.groupby('STRM').agg(n=('TARGET_GPA', 'size'), mean=('TARGET_GPA', 'mean'), sd=('TARGET_GPA', 'std'), min=('TARGET_GPA', 'min'), max=('TARGET_GPA', 'max'), zeros=('TARGET_GPA', lambda s: int((s == 0).sum()))); period.to_csv(OUT / 'period_summary.csv')
drift = []
for c in NUM + ['TARGET_GPA']:
    mm = d.groupby('STRM')[c].mean(); tau, p = stats.kendalltau(mm.index, mm.values); lev, lp = stats.levene(*[x[c].to_numpy() for _, x in d.groupby('STRM')])
    drift.append(dict(feature=c, tau=tau, trend_p=p, levene=lev, variance_p=lp))
pd.DataFrame(drift).to_csv(OUT / 'exploratory_distribution_checks.csv', index=False)
st, se = train[train.TARGET_GPA > 0], test[test.TARGET_GPA > 0]
pd.DataFrame([dict(model=n, n_train=len(st), n_test=len(se), **metric(se.TARGET_GPA, p)) for n, p in evaluate(st, se).items()]).to_csv(OUT / 'positive_target_sensitivity.csv', index=False)

# ---------- 2. Protocol sensitivities ----------
pre = d[d.STRM < EVAL]
def fit_predict(tr, te): m = estimator('XGBoost A'); m.fit(tr, tr.TARGET_GPA); return m.predict(te)
rows = []
for seed in range(100, 110):
    tr, te = train_test_split(pre, test_size=len(test), random_state=seed); rows.append(dict(seed=seed, n_train=len(tr), n_test=len(te), **metric(te.TARGET_GPA, fit_predict(tr, te))))
pd.DataFrame(rows).to_csv(OUT / 'random_partition_sensitivity.csv', index=False); rows = []
for t in STRESS:
    te = pre[pre.STRM == t]; past = pre[pre.STRM < t]; pool = pre[pre.STRM != t]
    for seed in range(200, 205):
        tr = pool.sample(n=len(past), random_state=seed); rows.append(dict(term=t, seed=seed, n_train=len(tr), n_test=len(te), future_training_n=int((tr.STRM > t).sum()), **metric(te.TARGET_GPA, fit_predict(tr, te))))
pd.DataFrame(rows).to_csv(OUT / 'future_exposure_stress_test.csv', index=False)

# ---------- 3. Forward selection and historical references ----------
cands = []
for sc in ['A', 'B']:
    for al in [.1, 1, 10, 100, 1000]: cands.append(dict(family='Ridge', scenario=sc, alpha=al, tag=f'Ridge_{sc}_{al}'))
    for cfg in XGB_CONFIGS: cands.append(dict(family='XGBoost', scenario=sc, config=cfg, tag=f'XGBoost_{sc}_{cfg["tag"]}'))
cv = []; choices = []; folds = []; results = []; allpred = []
for outer in ORIGINS:
    tr = d[d.STRM < outer].copy(); te = d[d.STRM == outer].copy(); inner = []
    for term in sorted(tr.STRM.unique())[-3:]:
        fit = tr[tr.STRM < term]; val = tr[tr.STRM == term]
        if len(fit) < 500 or len(val) < 20: continue
        inner.append((fit, val)); folds.append(dict(outer=outer, inner=int(term), n_train=len(fit), n_val=len(val)))
    ranked = []
    for c in cands:
        sse = 0; n = 0
        for fit, val in inner:
            m = cand_model(c); m.fit(fit, fit.target); err = float(((val.target - m.predict(val)) ** 2).sum()); sse += err; n += len(val)
            cv.append(dict(outer=outer, inner=int(val.STRM.iloc[0]), candidate=c['tag'], n=len(val), sse=err, rmse=float(np.sqrt(err / len(val)))))
        ranked.append(dict(**c, inner_rmse=float(np.sqrt(sse / n)), outer=outer))
    pred = {'Prior cumulative GPA': te.CUM_GPA_PREV.to_numpy(), 'Last semester GPA': te.last_semester.fillna(te.CUM_GPA_PREV).to_numpy(),
            'Historical semester mean': te.observed_history_mean.fillna(te.CUM_GPA_PREV).to_numpy(), 'Training mean': np.repeat(tr.target.mean(), len(te)),
            'Programme mean': te.ACAD_PROG_PREV.map(tr.groupby('ACAD_PROG_PREV').target.mean()).fillna(tr.target.mean()).to_numpy()}
    for fam in ['Ridge', 'XGBoost']:
        best = min((c for c in ranked if c['family'] == fam), key=lambda c: c['inner_rmse']); choices.append(best); m = cand_model(best); m.fit(tr, tr.target); pred['Selected ' + fam] = m.predict(te)
    for fam in ['Ridge', 'XGBoost']:
        m = cand_model(dict(family=fam, scenario='A', alpha=1, config=XGB_CONFIGS[0])); m.fit(tr, tr.target); pred['Original ' + fam] = m.predict(te)
    for name, p in list(pred.items()):
        if name.startswith(('Selected ', 'Original ')): pred[name + ' clipped'] = np.clip(p, 0, 4)
    z = te[['id_student', 'target', 'STRM', 'ACAD_PROG_PREV']].copy()
    for name, p in pred.items(): z[name] = p; results.append(dict(term=outer, model=name, n=len(te), fallback_n=int(te.last_semester.isna().sum()), **metric(te.target, p)))
    allpred.append(z); print('origin', outer, [(c['tag'], round(c['inner_rmse'], 4)) for c in choices if c['outer'] == outer], flush=True)
S = OUT / 'strengthening'; S.mkdir(exist_ok=True)
pd.DataFrame(cv).to_csv(S / 'all_inner_candidate_scores.csv', index=False); pd.DataFrame(folds).to_csv(S / 'inner_fold_composition.csv', index=False)
(S / 'selected_configs.json').write_text(json.dumps(choices, indent=2, default=str)); pd.DataFrame(results).to_csv(S / 'outer_context_metrics.csv', index=False)
frame = pd.concat(allpred, ignore_index=True); models = [c for c in frame if c not in ['id_student', 'target', 'STRM', 'ACAD_PROG_PREV']]
comps = [('Selected ' + f, b) for f in ['Ridge', 'XGBoost'] for b in ['Prior cumulative GPA', 'Last semester GPA', 'Historical semester mean', 'Original ' + f]] + [('Selected XGBoost', 'Selected Ridge')]
pooled = clustered_report(frame, models, S, comps); clustered_report(frame[frame.STRM == EVAL], models, S / f'term{EVAL}', comps)
# distribution: cluster bootstrap for recent periods
panel = d[d.STRM.isin(ORIGINS)].copy(); panel['n'] = 1; panel['y2'] = panel.target ** 2; ids = np.sort(panel.id_student.unique()); arr = np.zeros((len(ids), 4, 3))
for j, t in enumerate(ORIGINS): arr[:, j, :] = panel[panel.STRM == t].groupby('id_student')[['n', 'target', 'y2']].sum().reindex(ids, fill_value=0).to_numpy()
n, sy, sy2 = arr.sum(axis=0).T; mean = sy / n; sd = np.sqrt((sy2 - sy ** 2 / n) / (n - 1)); rng = np.random.default_rng(20261024); bm = []; bs = []
for start in range(0, 2000, 50):
    ix = rng.integers(0, len(ids), size=(50, len(ids))); tot = arr[ix].sum(axis=1); bn, bsy, bsy2 = tot[:, :, 0], tot[:, :, 1], tot[:, :, 2]; bm.append(bsy / bn); bs.append(np.sqrt(np.maximum(0, (bsy2 - bsy ** 2 / bn) / (bn - 1))))
bm = np.concatenate(bm); bs = np.concatenate(bs)
pd.DataFrame([dict(term=t, n=int(n[j]), mean=float(mean[j]), sd=float(sd[j]), mean_lo=float(np.percentile(bm[:, j], 2.5)), mean_hi=float(np.percentile(bm[:, j], 97.5)), sd_lo=float(np.percentile(bs[:, j], 2.5)), sd_hi=float(np.percentile(bs[:, j], 97.5))) for j, t in enumerate(ORIGINS)]).to_csv(S / 'period_cluster_bootstrap.csv', index=False)
pd.DataFrame([dict(earlier=ORIGINS[a], later=ORIGINS[b], delta_mean=float(mean[b] - mean[a]), mean_lo=float(np.percentile(bm[:, b] - bm[:, a], 2.5)), mean_hi=float(np.percentile(bm[:, b] - bm[:, a], 97.5)), delta_sd=float(sd[b] - sd[a]), sd_lo=float(np.percentile(bs[:, b] - bs[:, a], 2.5)), sd_hi=float(np.percentile(bs[:, b] - bs[:, a], 97.5))) for a, b in itertools.combinations(range(4), 2)]).to_csv(S / 'all_pairwise_period_contrasts.csv', index=False)
prog = []
for (t, pg), x in frame.groupby(['STRM', 'ACAD_PROG_PREV']):
    if len(x) < 30: continue
    for name in ['Selected Ridge', 'Selected XGBoost', 'Historical semester mean']: prog.append(dict(term=t, programme=str(pg), n=len(x), model=name, **metric(x.target, x[name])))
pd.DataFrame(prog).to_csv(S / 'programme_descriptive_errors_n30.csv', index=False)
cov = [dict(term=t, n=int((d.STRM == t).sum()), seen_students=int(d[d.STRM == t].EMPLID.isin(d[d.STRM < t].EMPLID).sum()), new_programme=int((~d[d.STRM == t].ACAD_PROG_PREV.isin(d[d.STRM < t].ACAD_PROG_PREV)).sum()), new_level=int((~d[d.STRM == t].ACAD_LEVEL_PREV.isin(d[d.STRM < t].ACAD_LEVEL_PREV)).sum()), history_fallback=int(d[d.STRM == t].last_semester.isna().sum())) for t in ORIGINS]
pd.DataFrame(cov).to_csv(S / 'coverage_and_unseen_categories.csv', index=False)
(OUT / 'analysis_summary.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(), rows=len(d), students=int(d.EMPLID.nunique()), train_n=len(train), eval_n=len(test), eval_students=int(test.EMPLID.nunique()), versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__)), indent=1))
print(primary.round(3).to_string(index=False)); print(pd.read_csv(S / f'term{EVAL}/paired_differences.csv').round(3).to_string(index=False)); print(pooled[['model', 'r2', 'rmse', 'mae']].round(3).to_string(index=False))
