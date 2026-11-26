from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'analysis_summary.json').read_text())
fig,ax=plt.subplots(figsize=(7.2,4.4),layout='constrained')
for kind,color,marker in [('random','#0072B2','o'),('local','#D55E00','^')]:
    rows=[row for row in data['cells'] if row['batch_kind']==kind]
    ax.scatter([100*row['state_reduction'] for row in rows],[row['speedup'] for row in rows],
               color=color,marker=marker,s=33,alpha=.75,label=f'{kind} batches ({len(rows)} configurations)')
ax.axhline(1,color='#555555',lw=1,linestyle='--')
ax.set(xlabel='Reduction in first-layer states (%)',ylabel='End-to-end speedup over cached disjoint evaluation',
       title='Less repeated computation does not guarantee faster inference',ylim=(.96,1.12))
ax.grid(alpha=.15);ax.legend(frameon=False,loc='upper left')
for suffix in ['png','pdf','svg']:fig.savefig(ROOT/f'work_vs_latency.{suffix}',dpi=220)
(ROOT/'plot_environment.json').write_text(json.dumps({'matplotlib':matplotlib.__version__,'points':len(data['cells'])}))
