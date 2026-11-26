import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, csv, gzip, hashlib, itertools, json, platform, tarfile, time, urllib.request
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
try: os.sched_setaffinity(0, {2, 3})
except AttributeError: pass


def dataset(name):
    inputs = ROOT / 'inputs'; inputs.mkdir(exist_ok=True)
    if name in ('cora', 'citeseer'):
        path = inputs / (name + '.tgz')
        with tarfile.open(path) as archive:
            content = next(item for item in archive.getmembers() if item.name.endswith('.content'))
            cites = next(item for item in archive.getmembers() if item.name.endswith('.cites'))
            records = [line.split() for line in archive.extractfile(content).read().decode().splitlines() if line.strip()]
            ids = {record[0]: index for index, record in enumerate(records)}
            x = np.array([[float(item) for item in record[1:-1]] for record in records], dtype=np.float32)
            x /= np.maximum(x.sum(axis=1, keepdims=True), 1)
            edges = set()
            for line in archive.extractfile(cites).read().decode().splitlines():
                source, destination = line.split()
                if source in ids and destination in ids and source != destination:
                    u, v = ids[source], ids[destination]
                    edges.add((u, v)); edges.add((v, u))
        feature_note = 'original normalized bag-of-words features'
    else:
        path = inputs / 'email-Enron.txt.gz'
        if not path.exists():
            urllib.request.urlretrieve('https://snap.stanford.edu/data/email-Enron.txt.gz', path)
        edges = set()
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                if line.startswith('#') or not line.strip(): continue
                u, v = map(int, line.split())
                if u != v: edges.add((u, v)); edges.add((v, u))
        n = max(max(edge) for edge in edges) + 1
        x = np.random.default_rng(8123).normal(size=(n, 128)).astype(np.float32) / np.float32(np.sqrt(128))
        feature_note = 'synthetic seeded Gaussian features; real topology; no accuracy claim'
    adjacency = [[] for _ in range(len(x))]
    for u, v in sorted(edges): adjacency[v].append(u)
    adjacency = [np.array(row, dtype=np.int64) for row in adjacency]
    meta = {'name': name, 'nodes': len(x), 'directed_arcs': len(edges), 'feature_dim': x.shape[1],
            'features': feature_note, 'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return adjacency, torch.from_numpy(x), meta


class Orders:
    def __init__(self, adjacency, draw):
        self.adjacency, self.draw, self.orders, self.prefixes = adjacency, draw, {}, {}

    def prefix(self, vertex, requested):
        degree = len(self.adjacency[vertex])
        effective = degree if requested < 0 else min(requested, degree)
        key = (int(vertex), int(effective))
        if key not in self.prefixes:
            if vertex not in self.orders:
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.draw, int(vertex)])))
                self.orders[vertex] = rng.permutation(self.adjacency[vertex])
            self.prefixes[key] = self.orders[vertex][:effective]
        return key, self.prefixes[key]


def prepare(adjacency, roots, fanout, draw):
    orders = Orders(adjacency, draw)
    keys, self_indices, output_sources, output_destinations = [], [], [], []
    for destination, root in enumerate(roots):
        key, first_hop = orders.prefix(int(root), fanout[0])
        root_index = len(keys); self_indices.append(root_index); keys.append(key)
        for neighbor in first_hop:
            if neighbor == root:
                index = root_index
            else:
                neighbor_key, _ = orders.prefix(int(neighbor), fanout[1])
                index = len(keys); keys.append(neighbor_key)
            output_sources.append(index); output_destinations.append(destination)
    center_ids = np.array([key[0] for key in keys], dtype=np.int64)
    # One shared input cache across the entire batch for every method.
    all_input = [center_ids] + list(orders.prefixes.values())
    feature_ids = np.unique(np.concatenate(all_input))
    mapping = np.full(len(adjacency), -1, dtype=np.int64); mapping[feature_ids] = np.arange(len(feature_ids))
    return {'keys': keys, 'prefixes': orders.prefixes, 'self_indices': np.array(self_indices, dtype=np.int64),
            'output_sources': np.array(output_sources, dtype=np.int64),
            'output_destinations': np.array(output_destinations, dtype=np.int64),
            'feature_ids': feature_ids, 'feature_map': mapping, 'roots': len(roots),
            'ordered_vertices': len(orders.orders),
            'order_array_bytes': sum(array.nbytes for array in orders.orders.values())}


def plan(prepared, method):
    keys = prepared['keys']; prefixes = prepared['prefixes']
    if method == 'disjoint_cache':
        unique = keys; inverse = np.arange(len(keys), dtype=np.int64)
    else:
        lookup, unique, inv = {}, [], []
        signatures = {}
        for key in keys:
            if method == 'generic_cse':
                if key not in signatures:
                    signatures[key] = (key[0], tuple(int(v) for v in prefixes[key]))
                signature = signatures[key]
            else:
                signature = key
            state = lookup.get(signature)
            if state is None:
                state = len(unique); lookup[signature] = state; unique.append(key)
            inv.append(state)
        inverse = np.array(inv, dtype=np.int64)
    lengths = np.array([key[1] for key in unique], dtype=np.int64)
    centers = np.array([key[0] for key in unique], dtype=np.int64)
    source = np.concatenate([prefixes[key] for key in unique]) if unique else np.empty(0, dtype=np.int64)
    destination = np.repeat(np.arange(len(unique), dtype=np.int64), lengths)
    feature_map = prepared['feature_map']
    arrays = {'center': feature_map[centers], 'source': feature_map[source], 'destination': destination,
              'degree': np.maximum(lengths, 1), 'root_self': inverse[prepared['self_indices']],
              'root_source': inverse[prepared['output_sources']],
              'root_destination': prepared['output_destinations'],
              'root_degree': np.maximum(np.bincount(prepared['output_destinations'], minlength=prepared['roots']), 1)}
    metrics = {'states': len(unique), 'messages_first': len(source), 'messages_second': len(arrays['root_source']),
               'feature_rows': len(prepared['feature_ids']), 'plan_array_bytes': sum(a.nbytes for a in arrays.values()),
               'ordered_vertices': prepared['ordered_vertices'], 'order_array_bytes': prepared['order_array_bytes']}
    return {key: torch.from_numpy(value) for key, value in arrays.items()}, metrics


def weights(input_dim, hidden):
    generator = torch.Generator().manual_seed(19017 + hidden)
    def matrix(rows, cols): return torch.randn(rows, cols, generator=generator) / np.sqrt(rows)
    return matrix(input_dim, hidden), matrix(input_dim, hidden), torch.randn(hidden, generator=generator) * .02, matrix(hidden, 7), matrix(hidden, 7)


def project(x, prepared, model):
    values = x[torch.from_numpy(prepared['feature_ids'])]
    return values @ model[0] + model[2], values @ model[1]


def forward(cached, compiled, model, batch_size):
    p, q = cached
    h = p[compiled['center']].clone()
    aggregate = torch.zeros_like(h)
    aggregate.index_add_(0, compiled['destination'], q[compiled['source']])
    h = (h + aggregate / compiled['degree'].unsqueeze(1)).relu()
    aggregate2 = h.new_zeros((batch_size, h.shape[1]))
    aggregate2.index_add_(0, compiled['root_destination'], h[compiled['root_source']])
    return h[compiled['root_self']] @ model[3] + (aggregate2 / compiled['root_degree'].unsqueeze(1)) @ model[4]


def pipeline(adjacency, x, roots, fanout, draw, model, method):
    start = time.perf_counter()
    prepared = prepare(adjacency, roots, fanout, draw); after_sampling = time.perf_counter()
    cached = project(x, prepared, model); after_projection = time.perf_counter()
    compiled, metrics = plan(prepared, method); after_plan = time.perf_counter()
    output = forward(cached, compiled, model, len(roots)); end = time.perf_counter()
    metrics.update(sampling_s=after_sampling-start, input_cache_s=after_projection-after_sampling,
                   plan_s=after_plan-after_projection, forward_s=end-after_plan, total_s=end-start,
                   hidden_state_bytes=metrics['states']*cached[0].shape[1]*4,
                   edge_message_scratch_bytes=metrics['messages_first']*cached[0].shape[1]*4,
                   feature_projection_bytes=len(prepared['feature_ids'])*cached[0].shape[1]*4*2)
    return output, metrics


def choose_batch(adjacency, size, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == 'random': return rng.choice(len(adjacency), size=size, replace=False).tolist()
    chosen, known, frontier = [], set(), []
    while len(chosen) < size:
        if not frontier:
            root = int(rng.integers(len(adjacency)))
            if root in known: continue
            frontier = [root]; known.add(root)
        current = frontier.pop(0); chosen.append(current)
        neighbors = rng.permutation(adjacency[current])
        for neighbor in neighbors:
            vertex = int(neighbor)
            if vertex not in known:
                known.add(vertex); frontier.append(vertex)
    return chosen


def tiny_check():
    # A literal per-root first-discovery graph, independent of optimized keys.
    adjacency = [np.array(row, dtype=np.int64) for row in ([0,1,2],[0,2,3],[1,3],[0,2])]
    x = torch.tensor([[-1.,.3],[2.,-.5],[.7,1.2],[-.2,3.]])
    model = weights(2, 5); records = []
    for fanout in ([1,2],[2,1],[2,2],[-1,2],[2,-1]):
        for draw in range(5):
            orders = Orders(adjacency, draw)
            expected = []
            for root in range(4):
                known, frontier, sampled = {root}, [root], {}
                for budget in fanout:
                    new = []
                    for node in frontier:
                        _, neighbors = orders.prefix(node, budget); sampled[node] = list(neighbors)
                        for child in neighbors:
                            child = int(child)
                            if child not in known: known.add(child); new.append(child)
                    frontier = new
                p, q = x @ model[0] + model[2], x @ model[1]
                hidden = {}
                for node in known:
                    neighbors = sampled.get(node, [])
                    average = sum((q[child] for child in neighbors), torch.zeros(5)) / max(1,len(neighbors))
                    hidden[node] = (p[node] + average).relu()
                neighbors = sampled.get(root, [])
                average = sum((hidden[child] for child in neighbors), torch.zeros(5)) / max(1,len(neighbors))
                expected.append(hidden[root] @ model[3] + average @ model[4])
            expected = torch.stack(expected)
            for method in ('disjoint_cache','generic_cse','count_key'):
                observed, _ = pipeline(adjacency,x,list(range(4)),fanout,draw,model,method)
                error = float((observed-expected).abs().max())
                assert torch.allclose(observed,expected,rtol=1e-5,atol=2e-6), (fanout,draw,method,error)
                records.append({'fanout':fanout,'draw':draw,'method':method,'max_abs_error':error})
    (ROOT/'tiny_correctness.json').write_text(json.dumps(records,indent=2))
    return max(row['max_abs_error'] for row in records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', default='cora,citeseer,enron')
    parser.add_argument('--replicates',type=int,default=5)
    parser.add_argument('--timings',type=int,default=3)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    torch.set_grad_enabled(False)
    tiny_error=tiny_check()
    environment={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
                 'torch_threads':torch.get_num_threads(),'affinity':sorted(os.sched_getaffinity(0)),
                 'cpu':platform.processor(),'tiny_max_abs_error':tiny_error,
                 'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'arguments':vars(args)}
    (ROOT/'environment.json').write_text(json.dumps(environment,indent=2))
    rows=[]; metadatas=[]
    methods=['disjoint_cache','generic_cse','count_key']
    for name in args.datasets.split(','):
        adjacency,x,metadata=dataset(name);metadatas.append(metadata)
        batches=[128,512] if args.pilot else [32,128,512]
        fanouts=[[8,2]] if args.pilot else [[8,2],[2,8],[8,8]]
        hiddens=[128] if args.pilot else [32,128]
        for size,fanout,hidden,kind in itertools.product(batches,fanouts,hiddens,['random','local']):
            model=weights(x.shape[1],hidden)
            for replicate in range(args.replicates):
                roots=choose_batch(adjacency,size,kind,70001+replicate)
                draw=90071+replicate
                timings={method:[] for method in methods}; outputs={}
                for method in methods:
                    output,_=pipeline(adjacency,x,roots,fanout,draw,model,method)
                    outputs[method]=output
                error=max(float((outputs[method]-outputs['disjoint_cache']).abs().max()) for method in methods)
                assert error < 2e-5
                for method in methods: assert torch.allclose(outputs[method],outputs['disjoint_cache'],rtol=1e-5,atol=2e-6)
                for timing in range(args.timings):
                    order=np.random.default_rng(replicate*100+timing).permutation(methods)
                    for method in order:
                        _,metrics=pipeline(adjacency,x,roots,fanout,draw,model,str(method))
                        timings[str(method)].append(metrics)
                for method in methods:
                    result={key:float(np.median([metric[key] for metric in timings[method]])) for key in timings[method][0]}
                    result.update(dataset=name,batch_kind=kind,batch_size=size,k0=fanout[0],k1=fanout[1],
                                  hidden=hidden,replicate=replicate,method=method,max_abs_error=error,
                                  input_dim=x.shape[1],raw_timings=timings[method])
                    rows.append(result)
                (ROOT/'raw_results.json').write_text(json.dumps(rows))
            print(json.dumps({'dataset':name,'batch':size,'fanout':fanout,'hidden':hidden,'kind':kind,'rows':len(rows)}),flush=True)
        (ROOT/'data_manifest.json').write_text(json.dumps(metadatas,indent=2))
    flat=[{k:v for k,v in row.items() if k!='raw_timings'} for row in rows]
    with (ROOT/'raw_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    print('COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
