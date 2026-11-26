from pathlib import Path
import json,numpy as np
from scipy.stats import ks_2samp
ROOT=Path(__file__).resolve().parent;O=ROOT/'results'
cells=[];summary=[]
for graph in ['cora','citeseer']:
 for seed in [107,211]:
  rows=json.loads((O/f'{graph}_{seed}_confirm_rows.json').read_text());pilot=json.loads((O/f'{graph}_{seed}_rows.json').read_text());values=np.load(O/f'{graph}_{seed}_confirm_predictions.npz')
  for row in rows:
   if row['context']=='single':continue
   root=row['root'];fan=row['fanout'];fi=[[2,8],[8,2],[4,4]].index(fan)
   base=next(z for z in rows if z['root']==root and z['fanout']==fan and z['context']=='single')
   full=next(z['full_prob'] for z in pilot if z['root']==root);label=int(np.argmax(full))
   x=values[f'{root}_{fi}_single'];y=values[f"{root}_{fi}_{row['context']}"]
   test=ks_2samp(x[:,label],y[:,label],method='asymp')
   ratio=float(np.sum(row['var'])/np.sum(base['var']))
   near=next(z for z in rows if z['root']==root and z['fanout']==fan and z['context']=='near')
   iso=next(z for z in rows if z['root']==root and z['fanout']==fan and z['context']=='isolated_near')
   cells.append({'graph':graph,'seed':seed,'root':root,'fanout':fan,'context':row['context'],'variance_ratio':ratio,'max_mean_shift':float(np.max(np.abs(np.array(row['mean'])-base['mean']))),'ks_D':float(test.statistic),'p':float(test.pvalue),'full_prediction_class':label,'isolated_node_ratio':iso['mean_nodes']/near['mean_nodes'],'isolated_edge_ratio':iso['mean_edges']/near['mean_edges']})
assert len(cells)==384
for x in cells:x['p_bonferroni']=min(1.,x['p']*len(cells))
for graph in ['cora','citeseer']:
 for fan in [[2,8],[8,2],[4,4]]:
  for ctx in ['near','far','isolated_near','random32']:
   s=[r for r in cells if r['graph']==graph and r['fanout']==fan and r['context']==ctx]
   summary.append({'graph':graph,'fanout':fan,'context':ctx,'cells':len(s),'median_variance_ratio':float(np.median([r['variance_ratio'] for r in s])),'median_max_mean_shift':float(np.median([r['max_mean_shift'] for r in s])),'median_ks_D':float(np.median([r['ks_D'] for r in s])),'significant_bonferroni_05':sum(r['p_bonferroni']<.05 for r in s),'median_isolated_node_ratio':float(np.median([r['isolated_node_ratio'] for r in s])),'median_isolated_edge_ratio':float(np.median([r['isolated_edge_ratio'] for r in s]))})
(O/'distribution_cells.json').write_text(json.dumps(cells,indent=2));(O/'distribution_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
