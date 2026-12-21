"""Generate LaTeX tables/figures for the UHB sections from the result CSVs (no hand-typed numbers)."""
import sys, json
from pathlib import Path
import pandas as pd
R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); S = R / 'strengthening'
def f(x, k=3): return f'{x:.{k}f}'
def table(caption, header, rows, label=None):
    cols = '@{}' + '>{\\raggedright\\arraybackslash}X' * len(header) + '@{}'
    body = ' \\\\\n'.join(' & '.join(r) for r in rows)
    return ('\\begin{table}[htbp]\\centering\\small\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.18}\n'
            f'\\caption{{{caption}}}\n\\begin{{tabularx}}{{\\linewidth}}{{{cols}}}\n\\toprule\n' + ' & '.join(f'\\textbf{{{h}}}' for h in header) +
            f' \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\\end{{tabularx}}\\end{{table}}\n')
def axis(opts, plots, caption):
    return ('\\begin{figure}[htbp]\\centering\n\\begin{tikzpicture}\n\\begin{axis}[width=.94\\linewidth,height=6.2cm,font=\\small,legend style={font=\\scriptsize,at={(.5,1.04)},anchor=south,legend columns=3},' + opts + ']\n'
            + plots + '\n\\end{axis}\n\\end{tikzpicture}\n\\caption{' + caption + '}\\end{figure}\n')
blocks = {}; summ = json.loads((R / 'analysis_summary.json').read_text())
pm = pd.read_csv(R / 'primary_metrics.csv'); order = ['XGBoost A', 'XGBoost B', 'Ridge', 'Linear regression', 'Prior cumulative GPA', 'Programme mean', 'Training mean']
pm = pm.set_index('model').loc[order].reset_index()
blocks['table2'] = table(f'STRM 2242, n = {summ["eval_n"]:,}; fixed configurations; conditional 95\\% percentile bootstrap intervals.', ['Model', 'R\\textsuperscript{2} [95\\% CI]', 'RMSE [95\\% CI]', 'MAE'],
    [[r.model, f'{f(r.r2)} [{f(r.r2_lo)}, {f(r.r2_hi)}]', f'{f(r.rmse)} [{f(r.rmse_lo)}, {f(r.rmse_hi)}]', f(r.mae)] for r in pm.itertuples()])
s = pm.sort_values('r2').reset_index(drop=True)
coords = ' '.join(f'({r.r2:.8g},{i}) += ({r.r2_hi - r.r2:.8g},0) -= ({r.r2 - r.r2_lo:.8g},0)' for i, r in s.iterrows())
blocks['figure1'] = axis(f'xlabel={{Evaluation R-squared (95\\% CI)}},ytick={{{",".join(map(str, range(len(s))))}}},yticklabels={{{",".join(s.model)}}},enlarge y limits=.15',
    f'\\addplot+[only marks,error bars/.cd,x dir=both,x explicit] coordinates {{{coords}}};', f'Fixed-configuration UHB evaluation in term 2242 ({summ["eval_n"]:,} students): R\\textsuperscript{{2}} with 95\\% percentile intervals from 2,000 paired student bootstrap samples.')
pdiff = pd.read_csv(R / 'paired_differences.csv')
blocks['table3'] = table('Exploratory paired differences for fixed XGBoost A on the same 2242 evaluation students.', ['Comparator', 'Delta R\\textsuperscript{2}', 'Paired 95\\% CI', 'Delta RMSE', 'Paired 95\\% CI'],
    [[r.comparator, f(r.delta_r2), f'[{f(r.r2_lo)}, {f(r.r2_hi)}]', f(r.delta_rmse), f'[{f(r.rmse_lo)}, {f(r.rmse_hi)}]'] for r in pdiff.itertuples()])
roll = pd.read_csv(R / 'rolling_metrics.csv'); terms = sorted(roll.term.unique()); pv = roll.pivot(index='term', columns='model', values='r2'); nt = roll.groupby('term')[['n_train', 'n_test']].first()
blocks['table4'] = table('Identical fixed specifications at each expanding-window origin.', ['Term', 'Training n', 'Evaluation n', 'XGBoost A R\\textsuperscript{2}', 'Ridge R\\textsuperscript{2}', 'Prior cumulative GPA R\\textsuperscript{2}'],
    [[str(t), f'{nt.loc[t, "n_train"]:,}', f'{nt.loc[t, "n_test"]:,}', f(pv.loc[t, 'XGBoost A']), f(pv.loc[t, 'Ridge']), f(pv.loc[t, 'Prior cumulative GPA'])] for t in terms])
plots = '\n'.join(f'\\addplot+[mark=*] coordinates {{{" ".join(f"({i},{pv.loc[t, m]:.8g})" for i, t in enumerate(terms))}}};\\addlegendentry{{{m}}}' for m in ['XGBoost A', 'Ridge', 'Prior cumulative GPA'])
blocks['figure2'] = axis(f'xlabel={{Evaluation term}},ylabel={{R-squared}},xtick={{{",".join(map(str, range(len(terms))))}}},xticklabels={{{",".join(map(str, terms))}}},enlarge x limits=.06', plots, 'Fixed-configuration R\\textsuperscript{2} across four expanding-window UHB evaluation origins; 2235 is a summer term.')
fe = pd.read_csv(R / 'future_exposure_stress_test.csv'); fe = fe[fe.future_training_n > 0]; g = fe.groupby('term')
blocks['table5'] = table('Deliberately invalid future-exposure stress test, five seeds per origin. Ranges are seed variation, not confidence intervals. The specified 2241 origin had no later pre-2242 records and is omitted as uninformative.', ['Term', 'Chronological R\\textsuperscript{2}', 'Future-exposure mean R\\textsuperscript{2}', 'Seed range R\\textsuperscript{2}', 'Mean future training rows'],
    [[str(t), f(pv.loc[t, 'XGBoost A']), f(x.r2.mean()), f'{f(x.r2.min())} to {f(x.r2.max())}', f'{x.future_training_n.mean():.1f}'] for t, x in g])
pc = pd.read_csv(S / 'period_cluster_bootstrap.csv')
blocks['table6'] = table('Recent UHB period means and standard deviations with student-cluster percentile intervals; all six pairwise contrasts are supplied separately.', ['Term', 'n', 'Mean GPA [95\\% CI]', 'SD [95\\% CI]'],
    [[str(r.term), f'{r.n:,}', f'{f(r.mean)} [{f(r.mean_lo)}, {f(r.mean_hi)}]', f'{f(r.sd)} [{f(r.sd_lo)}, {f(r.sd_hi)}]'] for r in pc.itertuples()])
ps = pd.read_csv(R / 'period_summary.csv'); xs = list(range(len(ps)))
plots = '\n'.join(f'\\addplot+[mark=*] coordinates {{{" ".join(f"({i},{v:.8g})" for i, v in zip(xs, ps[c]))}}};\\addlegendentry{{{lab}}}' for c, lab in [('mean', 'Mean GPA'), ('sd', 'Standard deviation')])
blocks['figure3'] = axis(f'xlabel={{Observed term}},ylabel={{GPA}},xtick={{{",".join(map(str, xs))}}},xticklabels={{{",".join(ps.STRM.astype(str))}}},x tick label style={{rotate=50,anchor=east,font=\\scriptsize}},enlarge x limits=.06', plots, 'Observed-term mean semester GPA and standard deviation in the authorized UHB panel.')
t9 = pd.read_csv(S / 'term2242/pooled_metrics.csv').set_index('model'); o9 = ['Selected XGBoost', 'Selected Ridge', 'Original XGBoost', 'Original Ridge', 'Last semester GPA', 'Historical semester mean', 'Prior cumulative GPA']
blocks['table9'] = table(f'UHB STRM 2242 after forward selection; n = {summ["eval_n"]:,}. Specifications were frozen before these records were analysed.', ['Model', 'R\\textsuperscript{2} [95\\% CI]', 'RMSE [95\\% CI]', 'MAE'],
    [[m, f'{f(t9.loc[m, "r2"])} [{f(t9.loc[m, "r2_lo"])}, {f(t9.loc[m, "r2_hi"])}]', f'{f(t9.loc[m, "rmse"])} [{f(t9.loc[m, "rmse_lo"])}, {f(t9.loc[m, "rmse_hi"])}]', f(t9.loc[m, 'mae'])] for m in o9])
oc = pd.read_csv(S / 'outer_context_metrics.csv').pivot(index='term', columns='model', values='r2'); pl = pd.read_csv(S / 'pooled_metrics.csv').set_index('model'); ns = pd.read_csv(S / 'outer_context_metrics.csv').groupby('term').n.first()
cols = ['Original XGBoost', 'Selected Ridge', 'Selected XGBoost', 'Historical semester mean', 'Last semester GPA']
rows = [[str(t), f'{ns.loc[t]:,}'] + [f(oc.loc[t, c]) for c in cols] for t in oc.index] + [['Pooled', f'{int(pl.iloc[0].n):,}'] + [f(pl.loc[c, 'r2']) for c in cols]]
blocks['table10'] = table('All UHB outer origins. Pooled values weight records and are not an average of fold R\\textsuperscript{2} values; common student resamples retain repeated outcomes.', ['Term', 'n', 'XGB fixed R\\textsuperscript{2}', 'Ridge selected R\\textsuperscript{2}', 'XGB selected R\\textsuperscript{2}', 'History mean R\\textsuperscript{2}', 'Last semester R\\textsuperscript{2}'], rows)
for k, v in blocks.items(): (OUT / f'{k}.tex').write_text(v, encoding='utf-8')
print('written', list(blocks))
