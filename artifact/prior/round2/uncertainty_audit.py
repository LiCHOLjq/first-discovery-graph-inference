"""Post-followup uncertainty analysis; no new model or target selection."""
from pathlib import Path
import json
import numpy as np

O=Path(__file__).resolve().parent/'results'
rng=np.random.default_rng(692031)
B=2000
def tracevar(a):
    return float(a.var(axis=0,ddof=1).sum())
def bootstrap_variance(a):
    a=np.asarray(a,dtype=np.float64)
    a=a-a.mean(0)  # stabilize E||X||^2-||EX||^2 for confident predictions
    square=np.einsum('ij,ij->i',a,a)
    out=[]
    for start in range(0,B,100):
        ids=rng.integers(0,len(a),size=(min(100,B-start),len(a)))
        means=a[ids].mean(1)
        out.extend((square[ids].mean(1)-np.einsum('ij,ij->i',means,means))*len(a)/(len(a)-1))
    return np.array(out)

cells=[];groups=[];full_errors=[]
for graph in ['cora','citeseer']:
    for seed in [107,211]:
        pilot=json.loads((O/f'{graph}_{seed}_rows.json').read_text())
        for row in pilot:
            if row['fanout']==[-1,-1]:
                full_errors.append(max(abs(np.array(row['mean'])-row['full_prob'])))
        rows=json.loads((O/f'{graph}_{seed}_confirm_rows.json').read_text())
        raw=np.load(O/f'{graph}_{seed}_confirm_predictions.npz')
        for row in rows:
            if row['context']!='near':continue
            root=row['root'];fan=row['fanout'];fi=[[2,8],[8,2],[4,4]].index(fan)
            a=raw[f'{root}_{fi}_single'].astype(np.float64)
            b=raw[f'{root}_{fi}_near'].astype(np.float64)
            va=tracevar(a);vb=tracevar(b)
            ba=bootstrap_variance(a);bb=bootstrap_variance(b)
            ratio=bb/ba
            cells.append({'graph':graph,'seed':seed,'root':root,'fanout':fan,
                'singleton_trace_variance':va,'near_trace_variance':vb,
                'variance_ratio':vb/va,'pointwise_mc_ratio_ci95':np.quantile(ratio,[.025,.975]).tolist(),
                '_bootstrap_ratio':ratio})
    for fan in [[2,8],[8,2],[4,4]]:
        ss=[c for c in cells if c['graph']==graph and c['fanout']==fan]
        rr=np.array([c['variance_ratio'] for c in ss])
        fixed_mc=np.median(np.stack([c['_bootstrap_ratio'] for c in ss]),axis=0)
        roots=sorted(set(c['root'] for c in ss))
        pair=np.array([[c['variance_ratio'] for c in ss if c['root']==root] for root in roots])
        assert pair.shape==(8,2)
        cluster_ids=rng.integers(0,8,size=(10000,8))
        root_medians=np.median(pair[cluster_ids].reshape(10000,16),axis=1)
        groups.append({'graph':graph,'fanout':fan,'cells':len(ss),'unique_roots':len(roots),
            'median_singleton_trace_variance':float(np.median([c['singleton_trace_variance'] for c in ss])),
            'min_singleton_trace_variance':float(min(c['singleton_trace_variance'] for c in ss)),
            'median_near_trace_variance':float(np.median([c['near_trace_variance'] for c in ss])),
            'median_variance_ratio':float(np.median(rr)),
            'ratio_iqr':np.quantile(rr,[.25,.75]).tolist(),
            'fixed_cells_mc_median_ratio_ci95':np.quantile(fixed_mc,[.025,.975]).tolist(),
            'exploratory_root_cluster_median_ratio_ci95':np.quantile(root_medians,[.025,.975]).tolist()})
for c in cells:del c['_bootstrap_ratio']
result={'bootstrap_replicates':B,'bootstrap_rng_seed':692031,
    'interval_scope':'Pointwise percentile MC bootstrap with fixed selected targets/models. Median MC intervals independently resample each cell, keeping all 16 cells fixed. Root-cluster intervals (8 roots, both model seeds kept together) are exploratory target-heterogeneity summaries, not population coverage guarantees. No simultaneous CI claim.',
    'full_fanout_checks':len(full_errors),'max_full_fanout_probability_error':float(max(full_errors)),
    'groups':groups,'cells':cells}
assert max(full_errors)<2e-6
(O/'uncertainty_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='cells'},indent=2))
