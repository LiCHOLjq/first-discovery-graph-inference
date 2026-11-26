"""Render saved measurements only; no data generation or outcome exclusion."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
O=ROOT/'results';F=ROOT/'figures';F.mkdir(exist_ok=True)
u=json.loads((O/'uncertainty_audit.json').read_text())
s=json.loads((O/'distribution_summary.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(10.8,4.2),layout='constrained')
colors=['#0072B2','#D55E00'];markers=['o','^']
for gi,graph in enumerate(['cora','citeseer']):
    for fi,fan in enumerate([[2,8],[8,2],[4,4]]):
        group=next(z for z in u['groups'] if z['graph']==graph and z['fanout']==fan)
        cells=[z for z in u['cells'] if z['graph']==graph and z['fanout']==fan]
        x=fi+(gi-.5)*.28
        axs[0].scatter(x+np.linspace(-.04,.04,len(cells)),[z['variance_ratio'] for z in cells],s=12,alpha=.32,c=colors[gi],marker=markers[gi],edgecolors='none')
        lo,hi=group['fixed_cells_mc_median_ratio_ci95'];v=group['median_variance_ratio']
        axs[0].errorbar(x,v,yerr=[[v-lo],[hi-v]],fmt=markers[gi],color=colors[gi],capsize=4,markersize=7,label=graph.title() if fi==0 else None)
    contexts=['near','far','isolated_near','random32']
    vals=[next(z['median_variance_ratio'] for z in s if z['graph']==graph and z['fanout']==[8,2] and z['context']==ctx) for ctx in contexts]
    axs[1].scatter(np.arange(4)+(gi-.5)*.16,vals,c=colors[gi],marker=markers[gi],s=55,label=graph.title())
for ax in axs:
    ax.axhline(1,color='#555555',lw=1,ls='--');ax.grid(axis='y',alpha=.2)
    ax.set_ylabel('Prediction covariance trace / singleton')
    ax.set_ylim(0,1.7)
axs[0].set_xticks([0,1,2],['[2, 8]','[8, 2]','[4, 4]']);axs[0].set_xlabel('Outward fanouts')
axs[0].set_title('(a) Neighbor-containing batch');axs[0].legend(frameon=False)
axs[1].set_xticks(range(4),['Neighbors','Far nodes','Disjoint\nneighbors','Random 32'])
axs[1].set_title('(b) Context controls, fanouts [8, 2]')
fig.savefig(F/'batch_effect.png',dpi=220)
fig.savefig(F/'batch_effect.pdf')
plt.close(fig)
print(json.dumps({'matplotlib':matplotlib.__version__,'outputs':['figures/batch_effect.png','figures/batch_effect.pdf']}))
