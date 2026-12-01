"""Paired CiteSeer CPU timings and the missing equal-budget memory controls.

Use the archived artifact/batch/study.py with its original CiteSeer input.
Benchmarks are single-threaded. No files are written to the baseline directory.
"""
import argparse
import datetime
import gc
import hashlib
import importlib.util
import json
import os
import platform
import random
import tempfile
from pathlib import Path
from statistics import median

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch

METHODS = ("disjoint_cache", "generic_cse", "count_key")
STAGES = ("sampling_s", "input_cache_s", "plan_s", "forward_s", "total_s")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def time_block(study, adj, x, weights, size, kind, draw):
    roots = study.choose_batch(adj, size, kind, 210001 + draw)
    salt = 220001 + draw
    out = {}
    timings = {m: [] for m in METHODS}
    order = list(METHODS)
    rand = random.Random(230001 + draw * 1009 + size * 7 + int(kind == "local"))
    rand.shuffle(order)
    states = {}
    for m in order:
        y, metrics = study.pipeline(adj, x, roots, [8, 2], salt, weights, m)
        out[m] = y.detach().numpy().tobytes()
        states[m] = metrics["states"]
    equal = len(set(out.values())) == 1
    if not equal or states["count_key"] != states["generic_cse"]:
        raise ValueError("Output or state-count mismatch")
    orders = []
    for _ in range(9):
        rand.shuffle(order)
        orders.append(list(order))
        for m in order:
            y, metrics = study.pipeline(adj, x, roots, [8, 2], salt, weights, m)
            timings[m].append({s: metrics[s] for s in STAGES})
    return {"size": size, "policy": kind, "draw": draw, "states": states,
            "warmup_output_bits_equal": equal, "method_orders": orders,
            "raw_times_s": timings}


def memory_controls(study, adj, x, weights):
    rows = []
    for kind in ("random", "local"):
        roots = study.choose_batch(adj, 512, kind, 70001)
        prepared = study.prepare(adj, roots, [8, 8], 90071)
        cached = study.project(x, prepared, weights)
        byte_arrays = []
        for m in METHODS:
            compiled, _ = study.plan(prepared, m)
            warm = study.forward(cached, compiled, weights, len(roots))
            del warm
            gc.collect()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        profile_memory=True, record_shapes=True, with_stack=True) as profile:
                pred = study.forward(cached, compiled, weights, len(roots))
            byte_arrays.append(pred.detach().numpy().tobytes())
            with tempfile.TemporaryDirectory() as scratch:
                timeline = Path(scratch) / "tensor.json"
                profile.export_memory_timeline(str(timeline), device="cpu")
                times, sizes = json.loads(timeline.read_text())
            totals = [sum(s) for s in sizes]
            rows.append({"policy": kind, "method": m, "timeline_events": len(times),
                         "tracked_live_bytes": totals, "incremental_peak_bytes": max(totals)-totals[0]})
            del pred, profile, compiled
        if len(set(byte_arrays)) != 1:
            raise ValueError("Memory-control output mismatch")
    return rows


def summarize(blocks):
    result = []
    for size in (3, 7, 32):
        for kind in ("random", "local"):
            selected = [r for r in blocks if r["size"] == size and r["policy"] == kind]
            def per_draw(row, method):
                return 1000 * median(t["total_s"] for t in row["raw_times_s"][method])
            d = [per_draw(r, METHODS[0]) for r in selected]
            c = [per_draw(r, METHODS[2]) for r in selected]
            result.append({"size": size, "policy": kind, "n_draws": len(d),
                           "disjoint_ms": median(d), "count_key_ms": median(c),
                           "paired_ms_saved": median(x-y for x, y in zip(d,c)),
                           "paired_speedup": median(x/y for x,y in zip(d,c)),
                           "states_removed_percent": median(100*(1-r["states"][METHODS[2]] /
                                                               r["states"][METHODS[0]]) for r in selected)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    path = args.batch_dir / "study.py"
    archive = args.batch_dir / "inputs/citeseer.tgz"
    if digest(path) != "5e56e043bb3dd85be04b6de2889c4226f150431c1c90a431505f16c805ef484b":
        raise ValueError("Unexpected executor source")
    if digest(archive) != "b02ee7b5d83130f8fd45b59017a76fdae3e998629a1904c2c5e07343a9664685":
        raise ValueError("Unexpected graph archive")
    spec = importlib.util.spec_from_file_location("study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    os.sched_setaffinity(0, {args.cpu})
    torch.set_grad_enabled(False)
    adj, x, meta = study.dataset("citeseer")
    weights = study.weights(x.shape[1], 128)
    conditions = [(s, p, r) for s in (3,7,32) for p in ("random","local") for r in range(20)]
    random.Random(240001).shuffle(conditions)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blocks = [time_block(study, adj, x, weights, *cond) for cond in conditions]
    mem = memory_controls(study, adj, x, weights)
    cpu = next((s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    result = {"python": platform.python_version(), "numpy":np.__version__, "torch":torch.__version__,
              "start_utc":start,"end_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "cpu_model":cpu,"affinity":sorted(os.sched_getaffinity(0)),"torch_threads":torch.get_num_threads(),
              "study_sha256":digest(path),"graph_sha256":digest(archive),"script_sha256":digest(Path(__file__)),
              "graph":meta, "small_batch_fanouts":[8,2],"hidden_width":128, "timing_summary":summarize(blocks),
              "equal_budget_memory":mem,"timing_blocks":blocks}
    args.result.write_text(json.dumps(result, separators=(",", ":"))+"\n",encoding="utf8")
    print(json.dumps({"timing_blocks":len(blocks),"memory_rows":len(mem),
                      "all_warmup_outputs_bitwise_equal":all(r["warmup_output_bits_equal"] for r in blocks),
                      "affinity":result["affinity"],"torch_threads":result["torch_threads"]}))


if __name__ == "__main__":
    main()
