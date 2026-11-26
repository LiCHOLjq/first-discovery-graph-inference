"""Summarize archived two-layer CPU inference timings using only the standard library.

From the root of the public first-discovery-graph-inference repository, run
python /path/to/summarize_stage_timings.py artifact/batch/raw_results.json
The program writes JSON to standard output. The two illustrative configurations
use CiteSeer, batch size 512, hidden width 128, and outward fanouts [8,2].
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, median


METHODS = ("disjoint_cache", "generic_cse", "count_key")
STAGES = ("sampling_s", "input_cache_s", "plan_s", "forward_s", "total_s")
DESIGN = ("dataset", "batch_kind", "batch_size", "hidden", "k0", "k1", "replicate")
FIXED = {"dataset": "citeseer", "batch_size": 512, "hidden": 128, "k0": 8, "k1": 2}


def index_draws(rows):
    """Recompute the archived per-method draw medians from all three timings."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in DESIGN)
        methods = groups.setdefault(key, {})
        method = row["method"]
        timings = row["raw_timings"]
        if method not in METHODS or method in methods or len(timings) != 3:
            raise ValueError(f"Unexpected records at {key}, method {method}")
        for t in timings:
            if not math.isclose(sum(t[k] for k in STAGES[:-1]), t["total_s"],
                                rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Stage boundaries do not add to total time at {key}")
        times = {k: median(t[k] for t in timings) for k in STAGES}
        if any(not math.isclose(times[k], row[k], rel_tol=1e-12) for k in STAGES):
            raise ValueError(f"Raw timing medians disagree with archived row at {key}")
        methods[method] = {"ms": {k[:-2]: 1000 * times[k] for k in STAGES},
                           "states": row["states"], "messages_first": row["messages_first"]}
    if len(groups) != 540 or len({key[:-1] for key in groups}) != 108:
        raise ValueError("Expected the complete 108-configuration, 540-draw matrix")
    for key, methods in groups.items():
        if set(methods) != set(METHODS):
            raise ValueError(f"Incomplete method triplet at {key}")
        for metric in ("states", "messages_first"):
            if methods["generic_cse"][metric] != methods["count_key"][metric]:
                raise ValueError(f"Generic CSE and count-key work counts differ at {key}")
    return groups


def summarize_policy(groups, policy):
    matching = []
    for key, methods in sorted(groups.items()):
        design = dict(zip(DESIGN, key))
        if design["batch_kind"] == policy and all(design[k] == v for k, v in FIXED.items()):
            matching.append((design["replicate"], methods))
    if [rep for rep, _ in matching] != list(range(5)):
        raise ValueError(f"Missing batch/neighbor-order draws for {policy}")
    stages = [k[:-2] for k in STAGES]
    medians = {
        method: {stage: median(row[method]["ms"][stage] for _, row in matching)
                 for stage in stages} for method in METHODS
    }
    comparisons = {}
    for method in METHODS[:-1]:
        diffs = {s: [row[method]["ms"][s] - row["count_key"]["ms"][s]
                     for _, row in matching] for s in stages}
        comparisons[method] = {
            "paired_median_comparator_minus_count_key_ms": {s: median(v) for s, v in diffs.items()},
            "paired_total_differences_ms_in_replicate_order": diffs["total"],
            "difference_of_marginal_total_medians_ms":
                medians[method]["total"] - medians["count_key"]["total"],
        }
    common = [r["count_key"]["ms"] for _, r in matching]
    return {
        "repetitions_per_draw_and_method": 3,
        "paired_draws": len(matching),
        "stage_and_total_ms_medians": medians,
        "comparisons_to_count_key": comparisons,
        "median_count_key_sampling_and_input_fraction":
            median((t["sampling"] + t["input_cache"]) / t["total"] for t in common),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_results", type=Path, help="Path to artifact/batch/raw_results.json")
    args = parser.parse_args()
    raw_data = args.raw_results.read_bytes()
    groups = index_draws(json.loads(raw_data))
    pooled = {}
    for method in METHODS[:-1]:
        ratios = [m[method]["ms"]["total"] / m["count_key"]["ms"]["total"]
                  for m in groups.values()]
        pooled[method] = {"median": median(ratios), "geometric_mean": geometric_mean(ratios)}
    result = {
        "input_file": args.raw_results.name,
        "sha256": hashlib.sha256(raw_data).hexdigest(),
        "configuration": FIXED,
        "number_of_matrix_pairs": len(groups),
        "method_total_ratio_to_count_key_all_pairs": pooled,
        "illustrative_workloads": {p: summarize_policy(groups, p) for p in ("random", "local")},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
