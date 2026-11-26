"""Paired analysis; configuration summaries are not independent-population inference."""
import csv, hashlib, itertools, json, math, statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
METHODS=('disjoint_cache','generic_cse','count_key')
MIB=2**20

def median(values): return float(statistics.median(values))
def geomean(values): return math.exp(statistics.mean(math.log(v) for v in values))
def key(row): return tuple(row[k] for k in ('dataset','batch_kind','k0','k1','replicate'))
def cellkey(row): return key(row)[:-1]

rows=[]
for path in (ROOT/'raw').glob('*.json'):
    if path.name.endswith('_tensor_timeline.json'): continue
    row=json.loads(path.read_text())
    rows.append(row)
assert len(rows)==180, len(rows)
assert len({r['environment']['pid'] for r in rows})==180
assert all(r['environment']['affinity']==[2] and r['environment']['torch_threads']==1 for r in rows)
grouped={}
for row in rows:
    grouped.setdefault(key(row),{})[row['method']]=row
assert len(grouped)==60
checks=[]; paired=[]; conflicts=[]
for ident, block in sorted(grouped.items()):
    assert set(block)==set(METHODS), ident
    base=block['disjoint_cache']; generic=block['generic_cse']; count=block['count_key']
    baseoutput=np.load(ROOT/base['output_file'])
    check={'dataset':ident[0],'batch_kind':ident[1],'k0':ident[2],'k1':ident[3],'replicate':ident[4]}
    for method in METHODS[1:]:
        output=np.load(ROOT/block[method]['output_file'])
        error=float(np.max(np.abs(baseoutput-output)))
        equal=bool(np.array_equal(baseoutput,output))
        assert np.allclose(baseoutput,output,rtol=1e-5,atol=2e-6),(ident,method,error)
        check[method+'_max_abs_error']=error;check[method+'_bitwise_equal']=equal
    assert generic['work']==count['work'], (ident,'CSE/count work differs')
    assert generic['memory']['forward_added_peak_bytes']==count['memory']['forward_added_peak_bytes']
    assert all(r['conflicts']==base['conflicts'] for r in block.values())
    assert all(r['projection_cache_bytes']==base['projection_cache_bytes'] for r in block.values())
    assert count['work']['states']==base['conflicts']['expected_unique_states']
    assert count['work']['states']==base['conflicts']['required_vertices']+base['conflicts']['conflicting_vertices']
    assert base['work']['states']==base['conflicts']['required_occurrences']
    checks.append(check)
    c={k:v for k,v in base['conflicts'].items() if k!='two_state_vertex_ids'}
    c.update({k:base[k] for k in ('dataset','batch_kind','k0','k1','replicate')})
    conflicts.append(c)
    p={k:base[k] for k in ('dataset','batch_kind','k0','k1','replicate')}
    p.update(warm_speedup=base['warm_median']['total_s']/count['warm_median']['total_s'],
             cold_speedup=base['cold']['total_s']/count['cold']['total_s'],
             forward_speedup=base['warm_median']['forward_s']/count['warm_median']['forward_s'],
             count_vs_cse_warm_speedup=generic['warm_median']['total_s']/count['warm_median']['total_s'],
             count_vs_cse_plan_speedup=generic['warm_median']['plan_s']/count['warm_median']['plan_s'],
             state_reduction=1-count['work']['states']/base['work']['states'],
             first_message_reduction=1-count['work']['messages_first']/base['work']['messages_first'],
             pipeline_rss_reduction=1-count['memory']['pipeline_peak_rss_bytes']/base['memory']['pipeline_peak_rss_bytes'],
             pipeline_rss_saved_MiB=(base['memory']['pipeline_peak_rss_bytes']-count['memory']['pipeline_peak_rss_bytes'])/MIB,
             forward_tensor_reduction=1-count['memory']['forward_added_peak_bytes']/base['memory']['forward_added_peak_bytes'],
             common_time_share=(count['warm_median']['sampling_s']+count['warm_median']['input_cache_s'])/count['warm_median']['total_s'])
    paired.append(p)

cells=[]
for ck in sorted({cellkey(r) for r in rows}):
    blockrows=[r for r in rows if cellkey(r)==ck]
    cp=[r for r in paired if cellkey(r)==ck]
    cc=[r for r in conflicts if cellkey(r)==ck]
    cell=dict(zip(('dataset','batch_kind','k0','k1'),ck));cell['replicates']=len(cp)
    sums={key:sum(r[key] for r in cc) for key in ('required_occurrences','required_vertices',
          'root_and_neighbor_vertices','conflicting_vertices','conflicting_occurrences','root_count')}
    cell['conflict_summed_counts']=sums
    cell['conflict_fractions']={
       'over_required_vertices':sums['conflicting_vertices']/sums['required_vertices'],
       'over_both_context_vertices':sums['conflicting_vertices']/sums['root_and_neighbor_vertices'],
       'over_roots':sums['conflicting_vertices']/sums['root_count'],
       'occurrences_over_all_occurrences':sums['conflicting_occurrences']/sums['required_occurrences']}
    cell['paired_medians']={k:median(r[k] for r in cp) for k in cp[0] if k not in ('dataset','batch_kind','k0','k1','replicate')}
    cell['methods']={}
    for method in METHODS:
        mr=[r for r in blockrows if r['method']==method]
        cell['methods'][method]={
           'cold_ms':median(r['cold']['total_s']*1000 for r in mr),
           'warm_ms':median(r['warm_median']['total_s']*1000 for r in mr),
           'sampling_ms':median(r['warm_median']['sampling_s']*1000 for r in mr),
           'input_cache_ms':median(r['warm_median']['input_cache_s']*1000 for r in mr),
           'plan_ms':median(r['warm_median']['plan_s']*1000 for r in mr),
           'forward_ms':median(r['warm_median']['forward_s']*1000 for r in mr),
           'states':median(r['work']['states'] for r in mr),
           'messages_first':median(r['work']['messages_first'] for r in mr),
           'feature_rows':median(r['work']['feature_rows'] for r in mr),
           'projection_cache_MiB':median(r['projection_cache_bytes']/MIB for r in mr),
           **{key.replace('_bytes','_MiB'):median(r['memory'][key]/MIB for r in mr)
              for key in ('startup_peak_rss_bytes','baseline_rss_bytes','pipeline_peak_rss_bytes',
                          'pipeline_peak_increment_bytes','process_peak_through_inference_bytes',
                          'forward_added_peak_bytes')},
           'pipeline_peak_rss_range_MiB':[min(r['memory']['pipeline_peak_rss_bytes']/MIB for r in mr),
                                         max(r['memory']['pipeline_peak_rss_bytes']/MIB for r in mr)]}
    cells.append(cell)

summary={'rows':len(rows),'fresh_pids':len({r['environment']['pid'] for r in rows}),
    'paired_instances':len(paired),'configuration_cells':len(cells),
    'graph_traffic_draw_combinations':30,'replicate_seed_indices':5,
    'seed_indices_reused_across_graph_traffic_strata':True,'reused_across_fanouts':True,
    'max_abs_error':max(r[m+'_max_abs_error'] for r in checks for m in METHODS[1:]),
    'all_bitwise_equal':all(r[m+'_bitwise_equal'] for r in checks for m in METHODS[1:]),
    'all_cse_count_work_equal':True,'all_state_count_formula_exact':True,
    'all_cse_count_forward_tensor_peaks_equal':True,
    'post_reset_hwm_exceeds_recorded_rss_count':sum(r['memory']['reset_hwm_bytes']>r['memory']['baseline_rss_bytes'] for r in rows),
    'max_post_reset_hwm_rss_gap_MiB':max((r['memory']['reset_hwm_bytes']-r['memory']['baseline_rss_bytes'])/MIB for r in rows),
    'paired_warm_speedup_geomean':geomean(r['warm_speedup'] for r in paired),
    'cell_median_warm_speedup_geomean':geomean(r['paired_medians']['warm_speedup'] for r in cells),
    'cell_median_cold_speedup_geomean':geomean(r['paired_medians']['cold_speedup'] for r in cells),
    'cell_median_count_vs_cse_warm_speedup_geomean':geomean(r['paired_medians']['count_vs_cse_warm_speedup'] for r in cells),
    'warm_slower_paired_instances':sum(r['warm_speedup']<1 for r in paired),
    'warm_slower_cells':sum(r['paired_medians']['warm_speedup']<1 for r in cells),
    'rss_worse_paired_instances':sum(r['pipeline_rss_saved_MiB']<0 for r in paired),
    'rss_worse_cells':sum(r['paired_medians']['pipeline_rss_saved_MiB']<0 for r in cells),
    'cell_median_speedup_range':[min(r['paired_medians']['warm_speedup'] for r in cells),max(r['paired_medians']['warm_speedup'] for r in cells)],
    'cells':cells,'paired':paired,'checks':checks,'conflict_counts':conflicts}
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
for name,data in [('paired',paired),('conflicts',conflicts)]:
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
flat=[]
for c in cells:
    for method,metrics in c['methods'].items():
        flat.append({k:c[k] for k in ('dataset','batch_kind','k0','k1')}|{'method':method}|
                     {k:v for k,v in metrics.items() if not isinstance(v,list)})
with (ROOT/'cells.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
print(json.dumps({k:v for k,v in summary.items() if k not in ('cells','paired','checks','conflict_counts')},indent=2))
