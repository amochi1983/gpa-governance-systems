"""Five manuscript figures as 600-dpi PNG files, plotted directly from the result CSVs (no hand-typed values)."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

UHB = Path(sys.argv[1]); OUL = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'savefig.dpi': 600, 'axes.spines.top': False, 'axes.spines.right': False})

# Figure 1: UHB fixed models in 2242
pm = pd.read_csv(UHB / 'primary_metrics.csv').sort_values('r2')
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.errorbar(pm.r2, range(len(pm)), xerr=[pm.r2 - pm.r2_lo, pm.r2_hi - pm.r2], fmt='o', capsize=3, color='#1f4e79')
ax.set_yticks(range(len(pm)), pm.model); ax.axvline(0, color='grey', lw=.8)
ax.set_xlabel('R$^2$ in evaluation term 2242 (95% student-bootstrap CI)'); fig.tight_layout(); fig.savefig(OUT / 'figure1.png'); plt.close(fig)

# Figure 2: rolling origins
r = pd.read_csv(UHB / 'rolling_metrics.csv'); terms = sorted(r.term.unique())
fig, ax = plt.subplots(figsize=(7, 3.6))
for m, mk in [('XGBoost A', 'o'), ('Ridge', 's'), ('Prior cumulative GPA', '^')]:
    z = r[r.model == m].set_index('term').loc[terms]; ax.plot(range(len(terms)), z.r2, marker=mk, label=m)
ax.set_xticks(range(len(terms)), [f'{t}\n(summer)' if str(t).endswith('5') else str(t) for t in terms]); ax.axhline(0, color='grey', lw=.8)
ax.set_xlabel('Evaluation term'); ax.set_ylabel('R$^2$'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / 'figure2.png'); plt.close(fig)

# Figure 3: term-level distribution
p = pd.read_csv(UHB / 'period_summary.csv')
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(range(len(p)), p['mean'], 'o-', label='Mean semester GPA'); ax.plot(range(len(p)), p['sd'], 's-', label='Standard deviation')
ax.set_xticks(range(len(p)), p.STRM.astype(str), rotation=55); ax.set_xlabel('Observed term'); ax.set_ylabel('GPA'); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'figure3.png'); plt.close(fig)

# Figure 4: OULAD contexts
c = pd.read_csv(OUL / 'external_context_metrics.csv'); ctx = sorted(c.context.unique())
fig, ax = plt.subplots(figsize=(7, 3.8))
for m, lab, mk in [('Ordinal mean', 'Ordinal mean', 'o'), ('Original XGBoost score-free', 'Fixed XGBoost', 's'), ('Selected XGBoost score-free', 'Selected XGBoost', '^')]:
    z = c[c.model == m].set_index('context').loc[ctx]; ax.plot(range(len(ctx)), z.r2, marker=mk, label=lab)
ax.set_xticks(range(len(ctx)), ctx, rotation=50, ha='right'); ax.axhline(0, color='grey', lw=.8)
ax.set_xlabel('2014 module-season context'); ax.set_ylabel('R$^2$'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / 'figure4.png'); plt.close(fig)

# Figure 5: OULAD provenance controls
e = pd.read_csv(OUL / 'external/pooled_metrics.csv').set_index('model').loc[['Fixed XGBoost lag14', 'INVALID future excluding target', 'INVALID full including target']]
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(range(3), e.r2, yerr=[e.r2 - e.r2_lo, e.r2_hi - e.r2], capsize=4, color=['#1f4e79', '#c55a11', '#a50021'])
ax.set_xticks(range(3), ['Conditional history', 'Future, target\nexcluded (prohibited)', 'Full aggregate incl.\ntarget (prohibited)'])
ax.set_ylabel('R$^2$ (95% student-bootstrap CI)'); ax.set_ylim(0, .6); fig.tight_layout(); fig.savefig(OUT / 'figure5.png'); plt.close(fig)
print('figures written to', OUT)
