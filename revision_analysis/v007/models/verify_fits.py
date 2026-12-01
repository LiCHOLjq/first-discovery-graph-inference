"""Evaluate six hash-identified state dictionaries on the original held-out splits."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.nn.functional import linear


def graph_arrays(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            def matrix(prefix):
                return csr_matrix((data[prefix+"_data"], data[prefix+"_indices"], data[prefix+"_indptr"]),
                                  shape=tuple(data[prefix+"_shape"]))
            graph = matrix("adj")
            graph = graph.maximum(graph.T).tocsr()
            graph.setdiag(0)
            graph.eliminate_zeros()
            graph.sort_indices()
            coo = graph.tocoo()
            return matrix("attr").toarray(), data["labels"], coo.col, coo.row
    with tarfile.open(path) as archive:
        def rows(suffix):
            member = next(k for k in archive.getmembers() if k.name.endswith(suffix))
            return [line.split() for line in archive.extractfile(member).read().decode().splitlines() if line.strip()]
        data = rows(".content")
        ids = {row[0]: i for i,row in enumerate(data)}
        labels = {v:i for i,v in enumerate(sorted({row[-1] for row in data}))}
        arcs = set()
        for a,b in rows(".cites"):
            if a in ids and b in ids and a != b:
                arcs.update(((ids[a],ids[b]),(ids[b],ids[a])))
        src,dst = zip(*sorted(arcs,key=lambda uv:(uv[1],uv[0])))
        return np.array([r[1:-1] for r in data],dtype=np.float32), np.array([labels[r[-1]] for r in data]), src, dst


def evaluate(inputs, weights, manifest, input_manifest):
    checked = {item["filename"]: item["sha256"] for item in input_manifest}
    result = []
    torch.set_num_threads(1)
    for label, fname in (("cora","cora.tgz"),("citeseer","citeseer.tgz"),("amazon","amazon_verified.npz")):
        path = inputs/fname
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checked[fname]
        x, y, source, dest = graph_arrays(path)
        x = torch.tensor(x,dtype=torch.float32)
        x = x / x.sum(1,keepdim=True).clamp(min=1)
        src, dst = torch.as_tensor(source,dtype=torch.long), torch.as_tensor(dest,dtype=torch.long)
        degree = torch.bincount(dst,minlength=len(y)).clamp(min=1)[:,None]
        def mean(h):
            return h.new_zeros((len(y),h.shape[1])).index_add_(0,dst,h[src]) / degree
        split = np.random.default_rng(17019)
        held = []
        for cls in np.unique(y):
            idx = np.flatnonzero(y==cls)
            split.shuffle(idx)
            held.extend(idx[len(idx)//2:])
        for seed in (107,211):
            file = next(k for k in manifest if Path(k).name.startswith(f"{label}_{seed}"))
            checkpoint = weights/Path(file).name
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            assert digest == manifest[file]
            pars = torch.load(checkpoint,map_location="cpu",weights_only=True)
            assert set(pars) == {"self1.weight","self1.bias","neigh1.weight","self2.weight","self2.bias","neigh2.weight"}
            with torch.inference_mode():
                def layer(z,k):
                    return (linear(z,pars[f"self{k}.weight"],pars[f"self{k}.bias"])
                            + mean(linear(z,pars[f"neigh{k}.weight"])))
                pred = layer(layer(x,1).relu(),2).argmax(1)
                hits = int((pred[held].numpy()==y[held]).sum())
            result.append(dict(graph=label,seed=seed,held_out=len(held),correct=hits,accuracy=hits/len(held),sha256=digest,arcs=len(src)))
    return dict(pytorch=str(torch.__version__),numpy=np.__version__,threads=1,split_seed=17019,fits=result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--repo",type=Path,required=True,help="Public root with checkpoint_hashes.json and inputs.json")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.inputs,args.weights,json.loads((args.repo/"checkpoint_hashes.json").read_text()),json.loads((args.repo/"inputs.json").read_text()))
    args.output.write_text(json.dumps(result,indent=2)+"\n")

