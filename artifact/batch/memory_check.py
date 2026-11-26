"""Measured CPU tensor-allocation timeline for the forward phase only.

Excludes Python/NumPy planning allocations and static model/input caches.
Not used for latency timings because profiling introduces overhead.
"""
import gc, json
from pathlib import Path
import torch
import study

torch.set_grad_enabled(False)
outdir = study.ROOT / 'memory'; outdir.mkdir(exist_ok=True)
rows = []
for name in ('cora','enron'):
    adjacency, x, _ = study.dataset(name)
    model = study.weights(x.shape[1], 128)
    for kind in ('random','local'):
        roots = study.choose_batch(adjacency,512,kind,70001)
        prepared = study.prepare(adjacency,roots,[8,8],90071)
        cached = study.project(x,prepared,model)
        for method in ('disjoint_cache','generic_cse','count_key'):
            compiled, metrics = study.plan(prepared,method)
            warm = study.forward(cached,compiled,model,len(roots)); del warm; gc.collect()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        profile_memory=True,record_shapes=True,with_stack=True) as profiler:
                output = study.forward(cached,compiled,model,len(roots))
            path = outdir / f'{name}_{kind}_{method}.json'
            profiler.export_memory_timeline(str(path),device='cpu')
            times,sizes = json.loads(path.read_text())
            totals = [sum(size) for size in sizes]
            rows.append({'dataset':name,'batch_kind':kind,'method':method,'batch_size':512,'fanout':[8,8],'hidden':128,
                         'preexisting_tracked_bytes':totals[0], 'peak_tracked_bytes':max(totals),
                         'peak_added_tracked_bytes':max(totals)-totals[0],
                         'timeline_points':len(times),'plan_array_bytes':metrics['plan_array_bytes'],
                         'scope':'forward-only torch CPU tensor allocations; excludes Python/NumPy allocator and caches',
                         'timeline':str(path.relative_to(study.ROOT))})
            del output,profiler,compiled
    del x,adjacency
(study.ROOT/'memory_summary.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
