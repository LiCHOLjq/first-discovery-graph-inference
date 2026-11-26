"""One method/configuration/draw in one fresh process; diagnostics follow measurements."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.sched_setaffinity(0, {2})
import argparse, ctypes, gc, hashlib, json, platform, re, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import core

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

def status():
    text = Path('/proc/self/status').read_text()
    return {key: int(re.search(r'^' + key + r':\s+(\d+)', text, re.M).group(1)) * 1024
            for key in ('VmRSS','VmHWM')}

def conflict_counts(prepared, roots, adjacency, fanout):
    keys = prepared['keys']
    root_vertices = set(map(int, roots))
    root_indices = set(prepared['self_indices'].tolist())
    neighbor_vertices = {int(keys[i][0]) for i in prepared['output_sources'] if i not in root_indices}
    both = root_vertices & neighbor_vertices
    conflict = {v for v in both if min(fanout[0], len(adjacency[v])) != min(fanout[1], len(adjacency[v]))}
    all_vertices = {key[0] for key in keys}
    key_counts = Counter(keys)
    conflicting_occurrences = sum(count for (v, _), count in key_counts.items() if v in conflict)
    return {'required_occurrences':len(keys), 'required_vertices':len(all_vertices),
            'root_and_neighbor_vertices':len(both), 'conflicting_vertices':len(conflict),
            'conflicting_occurrences':conflicting_occurrences, 'root_count':len(roots),
            'conflicting_over_required_vertices':len(conflict)/len(all_vertices),
            'conflicting_over_both_context_vertices':len(conflict)/len(both) if both else 0.,
            'conflicting_over_roots':len(conflict)/len(roots),
            'conflicting_over_occurrences':conflicting_occurrences/len(keys),
            'expected_unique_states':len(all_vertices)+len(conflict),
            'two_state_vertex_ids':sorted(conflict)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec',required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec)
    name, method, kind, replicate = [spec[key] for key in ('dataset','method','batch_kind','replicate')]
    fanout = [spec['k0'], spec['k1']]
    ident = f"{name}_{kind}_{fanout[0]}_{fanout[1]}_{replicate}_{method}"
    out = ROOT/'raw'; out.mkdir(exist_ok=True)
    graph = np.load(ROOT/'data'/(name+'_graph.npz'))
    indices, indptr = graph['indices'], graph['indptr']
    adjacency = [indices[indptr[i]:indptr[i+1]] for i in range(len(indptr)-1)]
    x = torch.from_numpy(np.load(ROOT/'data'/(name+'_x.npy')))
    model = core.weights(x.shape[1], spec['hidden'])
    roots = core.choose_batch(adjacency,spec['batch_size'],kind,170001+replicate)
    draw = 190071+replicate
    # Initialize generic kernels without preparing or running this request batch.
    a = torch.ones((16,x.shape[1])); b = a @ model[0]
    c = torch.zeros_like(b); c.index_add_(0,torch.arange(16),b)
    del a,b,c
    gc.collect()
    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes = [ctypes.c_size_t]; trim.restype = ctypes.c_int
    trim_result = int(trim(0))
    startup = status()
    Path('/proc/self/clear_refs').write_text('5\n')
    baseline = status()
    t0 = time.perf_counter()
    prepared = core.prepare(adjacency,roots,fanout,draw); t1 = time.perf_counter()
    cached = core.project(x,prepared,model); t2 = time.perf_counter()
    compiled, metrics = core.plan(prepared,method); t3 = time.perf_counter()
    output = core.forward(cached,compiled,model,len(roots)); t4 = time.perf_counter()
    measured = status()
    cold = dict(sampling_s=t1-t0,input_cache_s=t2-t1,plan_s=t3-t2,forward_s=t4-t3,total_s=t4-t0)
    output_path = out/(ident+'_output.npy')
    np.save(output_path,output.numpy())
    conflicts = conflict_counts(prepared,roots,adjacency,fanout)
    cache_bytes = sum(t.numel()*t.element_size() for t in cached)
    del output,prepared,cached,compiled
    gc.collect()
    warm = []
    for _ in range(5):
        output, timing = core.pipeline(adjacency,x,roots,fanout,draw,model,method)
        warm.append({key:timing[key] for key in cold})
        del output
    # All latency/RSS measurements above are finished before profiler setup.
    prepared = core.prepare(adjacency,roots,fanout,draw)
    cached = core.project(x,prepared,model)
    compiled, _ = core.plan(prepared,method)
    gc.collect()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True,record_shapes=True,with_stack=True) as profiler:
        output = core.forward(cached,compiled,model,len(roots))
    timeline = out/(ident+'_tensor_timeline.json')
    profiler.export_memory_timeline(str(timeline),device='cpu')
    times,sizes = json.loads(timeline.read_text())
    totals = [sum(row) for row in sizes]
    result = dict(spec,ident=ident,draw=draw,root_seed=170001+replicate,roots=roots,
        conflicts=conflicts,work=metrics,projection_cache_bytes=cache_bytes,
        cold=cold,warm_raw=warm,warm_median={key:float(np.median([r[key] for r in warm])) for key in cold},
        memory={'startup_peak_rss_bytes':startup['VmHWM'],'baseline_rss_bytes':baseline['VmRSS'],
                'reset_hwm_bytes':baseline['VmHWM'],'pipeline_peak_rss_bytes':measured['VmHWM'],
                'pipeline_final_rss_bytes':measured['VmRSS'],
                'pipeline_peak_increment_bytes':measured['VmHWM']-baseline['VmRSS'],
                'process_peak_through_inference_bytes':max(startup['VmHWM'],measured['VmHWM']),
                'malloc_trim_return':trim_result,
                'forward_preexisting_tracked_bytes':totals[0],
                'forward_peak_tracked_bytes':max(totals),
                'forward_added_peak_bytes':max(totals)-totals[0],
                'forward_timeline_points':len(times)},
        output_file=str(output_path.relative_to(ROOT)),tensor_timeline=str(timeline.relative_to(ROOT)),
        environment={'pid':os.getpid(),'affinity':sorted(os.sched_getaffinity(0)),
                     'torch_threads':torch.get_num_threads(),'python':platform.python_version(),
                     'torch':torch.__version__,'numpy':np.__version__,
                     'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     'core_sha256':hashlib.sha256((ROOT/'core.py').read_bytes()).hexdigest()})
    (out/(ident+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps({'ident':ident,'rss_MiB':measured['VmHWM']/2**20,
                      'cold_ms':cold['total_s']*1000,'warm_ms':result['warm_median']['total_s']*1000,
                      'conflicts':conflicts['conflicting_vertices']}),flush=True)

if __name__=='__main__': main()
