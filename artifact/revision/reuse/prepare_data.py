"""Build resident-input artifacts from the original, hash-recorded source data."""
import hashlib, json
from pathlib import Path
import numpy as np
import core

ROOT = Path(__file__).resolve().parent
out = ROOT / 'data'; out.mkdir(exist_ok=True)
rows = []
for name in ('cora', 'citeseer', 'enron'):
    adjacency, x, metadata = core.dataset(name)
    indptr = np.r_[0, np.cumsum([len(row) for row in adjacency])].astype(np.int64)
    indices = np.concatenate(adjacency)
    feature_path = out / (name + '_x.npy')
    graph_path = out / (name + '_graph.npz')
    np.save(feature_path, x.numpy())
    np.savez(graph_path, indptr=indptr, indices=indices)
    metadata['prepared_sha256'] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (feature_path, graph_path)}
    rows.append(metadata)
    print(json.dumps(metadata), flush=True)
(ROOT / 'data_manifest.json').write_text(json.dumps(rows, indent=2))
