import csv, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'raw_results.json').read_text())
fields=('dataset','batch_kind','batch_size','k0','k1','hidden')
lookup={tuple(row[field] for field in fields)+(row['replicate'],row['method']):row for row in rows}
groups=defaultdict(list)
for row in rows:
    if row['method']=='count_key':groups[tuple(row[field] for field in fields)].append(row)
summaries=[]
rng=np.random.default_rng(92021)
for key, selected in sorted(groups.items()):
    pairs=[]
    for current in selected:
        base=lookup[key+(current['replicate'],'disjoint_cache')]
        generic=lookup[key+(current['replicate'],'generic_cse')]
        assert current['states']==generic['states'] and current['messages_first']==generic['messages_first']
        pairs.append({'speedup':base['total_s']/current['total_s'],
                      'cse_speedup':generic['total_s']/current['total_s'],
                      'forward_speedup':base['forward_s']/current['forward_s'],
                      'state_reduction':1-current['states']/base['states'],
                      'message_reduction':1-current['messages_first']/base['messages_first'] if base['messages_first'] else 0,
                      'plan_reduction':1-current['plan_array_bytes']/base['plan_array_bytes'],
                      'common_fraction':(current['sampling_s']+current['input_cache_s'])/current['total_s'],
                      'baseline_ms':base['total_s']*1000,'count_ms':current['total_s']*1000,
                      'generic_ms':generic['total_s']*1000,
                      'sampling_ms':current['sampling_s']*1000,'input_ms':current['input_cache_s']*1000,
                      'plan_ms':current['plan_s']*1000,'forward_ms':current['forward_s']*1000})
    summary=dict(zip(fields,key))
    for metric in pairs[0]:summary[metric]=float(np.median([pair[metric] for pair in pairs]))
    logs=np.log([pair['speedup'] for pair in pairs]);boot=np.exp(rng.choice(logs,size=(10000,len(logs)),replace=True).mean(1))
    summary['geomean_speedup']=float(np.exp(logs.mean()))
    summary['paired_bootstrap_ci95']=np.quantile(boot,[.025,.975]).tolist()
    summaries.append(summary)
aggregates=[]
for dataset in ('cora','citeseer','enron'):
    for kind in ('random','local'):
        cells=[row for row in summaries if row['dataset']==dataset and row['batch_kind']==kind]
        aggregates.append({'dataset':dataset,'batch_kind':kind,'cells':len(cells),
                           'geomean_speedup':float(np.exp(np.mean(np.log([row['geomean_speedup'] for row in cells])))),
                           'median_state_reduction':float(np.median([row['state_reduction'] for row in cells])),
                           'median_message_reduction':float(np.median([row['message_reduction'] for row in cells])),
                           'median_forward_speedup':float(np.median([row['forward_speedup'] for row in cells])),
                           'median_common_fraction':float(np.median([row['common_fraction'] for row in cells])),
                           'slow_cells':sum(row['speedup']<1 for row in cells)})
result={'configs':len(summaries),'batch_replicates':len(rows)//3,'records':len(rows),
        'maximum_output_error':max(row['max_abs_error'] for row in rows),
        'generic_cse_identical_work_all_cases':True,
        'geomean_speedup_all':float(np.exp(np.mean([np.log(row['total_s']/lookup[tuple(row[f] for f in fields)+(row['replicate'],'count_key')]['total_s']) for row in rows if row['method']=='disjoint_cache']))),
        'slow_cells':sum(row['speedup']<1 for row in summaries),
        'cells_speedup_above_1_05':sum(row['speedup']>1.05 for row in summaries),
        'cells_ci_above_one':sum(row['paired_bootstrap_ci95'][0]>1 for row in summaries),
        'cells_ci_below_one':sum(row['paired_bootstrap_ci95'][1]<1 for row in summaries),
        'aggregates':aggregates,'cells':summaries}
(ROOT/'analysis_summary.json').write_text(json.dumps(result,indent=2))
with (ROOT/'all_cells.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
print(json.dumps({key:value for key,value in result.items() if key!='cells'},indent=2))
