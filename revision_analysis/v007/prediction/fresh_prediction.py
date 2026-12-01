"""Exploratory Cora follow-up. Run once with an artifact root and matching original input/checkpoint."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def explicit_enriched(ev, rng, size):
    """Sample actual companion IDs under the declared enriched request policy."""
    nn = len(ev.adj)
    order = np.argsort(rng.random((size, len(ev.neighbors))), axis=1)
    selected = ev.neighbors[order[:, :ev.s]]
    forced = rng.choice(ev.neighbors, size=size)
    # Sample without replacement in compressed IDs then skip the two excluded IDs.
    others = np.stack([rng.choice(nn - 2, size=30, replace=False) for _ in range(size)])
    small = np.minimum(forced, ev.root)[:, None]
    big = np.maximum(forced, ev.root)[:, None]
    others += others >= small
    others += others >= big
    companions = np.concatenate((forced[:, None], others), axis=1)
    if np.any(companions == ev.root) or np.any(np.diff(np.sort(companions, axis=1), axis=1) == 0):
        raise ValueError("Invalid companion set")
    migrated = np.isin(selected, ev.good) & (selected[:, :, None] == companions[:, None, :]).any(2)
    single, merged = ev.outputs(selected, migrated, rng)
    dif = ev.metrics(merged)[:, 1] - ev.metrics(single)[:, 1]
    exposed = migrated.any(1)
    if np.any(dif[~exposed] != 0):
        raise ValueError("Difference outside exposure")
    return dif, exposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    a = parser.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    src = a.artifact.resolve()
    prior = src / "prior/round2"
    audit = src / "revision/sampling_audit"
    sys.path.insert(0, str(audit))
    # study.py and its original dependencies set affinity on import.
    import study
    from native_study import dataset, SAGE, sample, torch, pyg_lib
    os.sched_setaffinity(0, {a.cpu})
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    start = time.monotonic()
    manifest = json.loads((audit / "manifest.json").read_text())
    weights = prior / "results/cora_107_model.pt"
    if sha(weights) != manifest["model_sha256"] or sha(prior/"inputs/cora.tgz") != manifest["graph"]["sha256"]:
        raise ValueError("Mismatch in Cora input or frozen model")
    x, y, ptr, ids, edges_s, edges_t, adjacency, graph = dataset("cora")
    model = SAGE(x.shape[1], int(y.max())+1)
    model.load_state_dict(torch.load(weights, weights_only=True))
    model.eval()
    proj_s, proj_n = model.projected(x)
    full = model(x, edges_s, edges_t).softmax(1).numpy().astype(float)
    roots = manifest["roots"]
    native_n, independent_n, batch = 4096, 65536, 512
    native = np.empty((2,2,len(roots),native_n,2), dtype=np.uint8)
    ordinary = np.empty((len(roots),independent_n), dtype=np.int8)
    exposed = np.empty_like(ordinary, dtype=bool)
    direct = np.empty_like(ordinary, dtype=float)
    qs = []
    for ri, r in enumerate(roots):
        for fi, fan in enumerate(((8,2),(2,8))):
            for li, policy in enumerate(("uniform","neighbor_enriched")):
                rng = np.random.default_rng([20261201, 7413, ri, fi, li])
                native_phase = 550000000 + ri*100000 + fi*30000 + li*10000
                for i in range(native_n):
                    seeds = study.companions(rng, adjacency, r, policy)
                    for mi in rng.permutation(2):
                        torch.manual_seed(native_phase+i)
                        sr, dt, vs = sample(ptr, ids, [r] if mi==0 else seeds, fan, False)
                        prob = model.from_projected(proj_s, proj_n, vs, sr, dt)[0].softmax(0).numpy().astype(float)
                        native[fi,li,ri,i,mi] = np.max(np.abs(prob-full[r])) > .05
        ev = study.Evaluator(adjacency,r,(2,8),model,x,full,proj_s.numpy().astype(float),
                             proj_n.numpy().astype(float),"neighbor_enriched")
        qs.append(ev.hit)
        ordinary_rng = np.random.default_rng([20261201, 8017, ri, 0])
        direct_rng = np.random.default_rng([20261201, 8017, ri, 1])
        for idx in range(0,independent_n,batch):
            block = slice(idx,idx+batch)
            ordinary[ri,block], exposed[ri,block] = explicit_enriched(ev,ordinary_rng,batch)
            direct[ri,block] = ev.draw(direct_rng,batch,'conditional')[0][:,1]
        print("finished root",ri+1,"of",len(roots),flush=True)
    path=out/"prediction_draws.npz"
    np.savez_compressed(path, native=native, explicit=ordinary, explicit_exposure=exposed,
                        conditional=direct, q=np.asarray(qs), roots=np.asarray(roots))
    record=dict(roots=roots, fanouts=[[8,2],[2,8]], policies=["uniform","neighbor_enriched"],
                cutoff=.05,native_replicates_per_mode_cell=native_n,native_calls=native.size,
                followup_q1_draws_per_estimator_root=independent_n,followup_q1_roots=len(roots),
                data_sha256=graph["sha256"],checkpoint_sha256=sha(weights),
                draw_sha256=sha(path),source_sha256=sha(Path(__file__)),cpu_affinity=sorted(os.sched_getaffinity(0)),
                torch_threads=torch.get_num_threads(),platform=platform.system()+" "+platform.machine(),
                python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                pyg_lib=pyg_lib.__version__,elapsed_seconds=time.monotonic()-start,
                source_hashes={str(p.relative_to(src)):sha(p) for p in [audit/"study.py",audit/"manifest.json",
                               src/"audit/random_requests.py",prior/"native_study.py"]})
    (out/"prediction_run.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()

