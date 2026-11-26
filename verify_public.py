"""Verify saved evidence using Python 3.11+ and NumPy, without running inference."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import csv
import gzip
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifact"

def read(path):
    return json.loads(path.read_bytes())

def check(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def check_files():
    for name, hashcode in read(ROOT / "checksums.json").items():
        check(digest(ROOT / name) == hashcode, f"Checksum mismatch in {name}")

def check_batch():
    rows = read(ART / "batch/raw_results.json")
    cells = read(ART / "batch/analysis_summary.json")["cells"]
    check(len(rows) == 1620 and len(cells) == 108, "Execution matrix size")
    directory = ART / "revision/reuse"
    workers = read(directory / "worker_measurements.json")
    groups = defaultdict(dict)
    fields = ("dataset", "batch_kind", "k0", "k1", "replicate")
    for row in workers:
        groups[tuple(row[k] for k in fields)][row["method"]] = row
    pairs = {}
    with (directory / "paired.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] if i < 2 else int(row[k]) for i, k in enumerate(fields))
            pairs[key] = row
    check(len(workers) == 180 and len(groups) == len(pairs) == 60, "Worker matrix")
    for key, block in groups.items():
        d, c = (block[m] for m in ("disjoint_cache", "count_key"))
        check(c["work"] == block["generic_cse"]["work"], "CSE work")
        for k, field in [("forward_tensor_reduction", "forward_added_peak_bytes"), ("pipeline_rss_reduction", "pipeline_peak_rss_bytes")]:
            estimate = 1 - c["memory"][field] / d["memory"][field]
            check(math.isclose(estimate, float(pairs[key][k]), abs_tol=1e-12), f"Paired {k}")
    for cell in read(directory / "summary.json")["cells"]:
        selected = [v for k, v in pairs.items() if k[:4] == tuple(cell[f] for f in fields[:4])]
        for metric in ("forward_tensor_reduction", "pipeline_rss_reduction", "warm_speedup"):
            check(math.isclose(median(float(r[metric]) for r in selected), cell["paired_medians"][metric], abs_tol=1e-12), "Cell median")

def check_service():
    directory = ART / "revision/sampling_audit"
    cells = read(directory / "cells.json")
    report = read(directory / "service_summary.json")
    metrics = ("squared_discrepancy", "probability_fidelity_failure", "argmax_disagreement", "confidence_ge_0_8")
    check(len(cells) == 48 and len(report["panels"]) == 4, "Service cells")
    for cell in cells:
        rec = next(r for r in report["root_records"] if r["name"] == cell["name"])
        with np.load(directory / "draws" / cell["path"], allow_pickle=False) as arrays:
            for name, shape in [("native", (1024, 3, 5)), ("ordinary", (16384, 2, 5)), ("conditional", (32768, 4))]:
                check(arrays[name].shape == shape, f"{name} sample shape")
            means = arrays["conditional"].mean(axis=0)
            for m, value in zip(metrics, means):
                check(math.isclose(value, rec["metrics"][m]["conditional_shift"]["mean"], abs_tol=1e-12), m)
    for p in report["panels"]:
        rr = [r for r in report["root_records"] if r["law"] == p["law"] and r["fanout"] == p["fanout"]]
        estimate = sum(r["metrics"][metrics[1]]["conditional_shift"]["mean"] for r in rr)/len(rr)
        radius = math.sqrt(2 * math.log(2 / 0.0125) * sum(r["q"]**2 for r in rr) / (len(rr)**2 * 32768))
        check(np.allclose(p["primary_hoeffding_bonferroni_ci"], [estimate-radius, estimate+radius], atol=1e-12, rtol=0), "Simultaneous interval")

def check_replay():
    directory = ART / "revision/traffic_bound"
    summary = read(directory / "summary.json")
    with gzip.open(directory / "daily.csv.gz", "rt", newline="") as file:
        days = list(csv.DictReader(file))
    for name, schedules in {"timestamp":summary["original"], **summary["permutations"]}.items():
        for fan, rec in zip(summary["fanouts"], schedules):
            rows = [r for r in days if r["order"] == name and int(r["first_fanout"]) == fan[0]]
            check(len(rows) == 129, "Replay days")
            for field in ("events", "zero_certified", "one_pp_certified"):
                check(sum(int(r[field]) for r in rows) == rec[field], f"Replay {field}")

if __name__ == "__main__":
    check_files()
    check_batch()
    check_service()
    check_replay()
    print("PASS: release hashes, 1,620 executions, 180 fresh workers, 48 sampling cells and 21 trace orderings")
