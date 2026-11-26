"""Reanalyze public records for fixed companions and prediction-fidelity thresholds.

Requires Python 3.10+ and NumPy. The graph archives can be supplied separately
with --inputs or obtained as described in the public repository.
"""
import argparse
import csv
import hashlib
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np


FANOUTS = [(8, 2), (2, 8)]
POLICIES = ["uniform", "neighbor_enriched"]
THRESHOLDS = [0.025, 0.05, 0.10]
BLOCKS = 32
T975_DF31 = 2.0395134463964077


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def read_graph(path):
    with tarfile.open(path, "r:gz") as tar:
        def lines(suffix):
            obj = next(obj for obj in tar.getmembers() if obj.name.endswith(suffix))
            return tar.extractfile(obj).read().decode("utf-8").splitlines()
        labels, index = [], {}
        for row in lines(".content"):
            if row.strip():
                fields = row.split()
                index[fields[0]] = len(labels)
                labels.append(fields[-1])
        adjacency = [set() for _ in labels]
        for row in lines(".cites"):
            a, b = row.split()
            if a in index and b in index and a != b:
                adjacency[index[a]].add(index[b])
                adjacency[index[b]].add(index[a])
    return np.array(labels), adjacency


def first_eight_roots(labels, adjacency):
    split_rng = np.random.default_rng(17019)
    heldout = []
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        split_rng.shuffle(ids)
        heldout.extend(ids[len(ids) // 2:].tolist())
    candidates = [r for r in heldout if 8 <= len(adjacency[r]) <= 20]
    np.random.default_rng(881).shuffle(candidates)
    return candidates[:8]


def fixed_exposure(repo, input_dir):
    result = []
    ratio_rows = []
    graph_hashes = {row["filename"]: row["sha256"] for row in read_json(repo / "inputs.json")}
    studies = repo / "artifact/prior/round2/results"
    for graph in ("cora", "citeseer"):
        archive = input_dir / (graph + ".tgz")
        if file_hash(archive) != graph_hashes[archive.name]:
            raise ValueError(f"Input checksum mismatch for {graph}")
        labels, adjacency = read_graph(archive)
        roots = first_eight_roots(labels, adjacency)
        for model_seed in (107, 211):
            rows = read_json(studies / f"{graph}_{model_seed}_confirm_rows.json")
            recorded = list(dict.fromkeys(row["root"] for row in rows))
            if roots != recorded:
                raise ValueError(f"Reconstructed roots differ from public observations for {graph}")
        # confirmation.py starts this stream afresh for each graph and fit and
        # uses a new set in each schedule, in the order [2,8], [8,2], [4,4].
        rng = np.random.default_rng(6607)
        for root in roots:
            pool = [i for i in range(len(labels)) if i != root]
            for k0, k1 in [(2, 8), (8, 2), (4, 4)]:
                companions = rng.choice(pool, size=31, replace=False).tolist()
                d = len(adjacency[root])
                a = sum(min(k0, len(adjacency[u])) != min(k1, len(adjacency[u]))
                        for u in adjacency[root].intersection(companions))
                s = min(k0, d)
                den = math.comb(d, s)
                num = den - math.comb(d - a, s)
                result.append(dict(graph=graph, root=root, k0=k0, k1=k1, degree=d,
                                   eligible_companions=a, exposure_numerator=num,
                                   exposure_denominator=den, exposure=num / den))
        for seed in (107, 211):
            with np.load(studies / f"{graph}_{seed}_confirm_predictions.npz") as pred:
                for root in roots:
                    # Index 1 in the confirmatory run identifies fanouts [8,2].
                    ref = pred[f"{root}_1_single"].astype(np.float64)
                    comp = pred[f"{root}_1_random32"].astype(np.float64)
                    if len(ref) != 1024 or comp.shape != ref.shape:
                        raise ValueError("Incomplete paired context records")
                    ref_var = ref.var(axis=0, ddof=1).sum()
                    comp_var = comp.var(axis=0, ddof=1).sum()
                    ratio_rows.append(dict(graph=graph, model_seed=seed, root=root,
                                           singleton_trace=ref_var, fixed_batch_trace=comp_var,
                                           ratio=comp_var / ref_var))
    return result, ratio_rows


def block_interval(root_differences):
    # Each independent block gives one estimate averaged over the SAME 12 roots.
    # Within a draw a merged and singleton output are always kept together.
    grid = np.array(root_differences)
    R, draws = grid.shape
    if R != 12 or draws % BLOCKS:
        raise ValueError("Expected 12 roots and equally sized blocks")
    estimates = grid.reshape(R, BLOCKS, draws // BLOCKS).mean(axis=(0, 2))
    mean = 100 * estimates.mean()
    mcse = 100 * estimates.std(ddof=1) / math.sqrt(BLOCKS)
    return float(mean), float(mcse), float(mean - T975_DF31 * mcse), float(mean + T975_DF31 * mcse)


def threshold_study(repo):
    folder = repo / "artifact/revision/sampling_audit"
    cells = read_json(folder / "cells.json")
    published = {(tuple(row["fanout"]), row["law"]): row
                 for row in read_json(folder / "service_summary.json")["panels"]}
    if len(cells) != 48:
        raise ValueError("Expected 48 root/policy/schedule cells")
    sensitivity, primary = [], []
    for fan in FANOUTS:
        for policy in POLICIES:
            panel = [row for row in cells if tuple(row["fanout"]) == fan and row["law"] == policy]
            if len({row["root"] for row in panel}) != 12 or len(panel) != 12:
                raise ValueError("Incomplete root panel")
            by_cutoff = defaultdict(list)
            counts = defaultdict(lambda: np.zeros(4, dtype=np.int64))
            native_primary, direct_primary = [], []
            for cell in panel:
                path = folder / "draws" / cell["path"]
                if file_hash(path) != cell["sha256"]:
                    raise ValueError(f"Observation checksum mismatch in {path.name}")
                with np.load(path) as z:
                    ordinary, native, direct = z["ordinary"], z["native"], z["conditional"]
                if ordinary.shape != (16384, 2, 5) or native.shape != (1024, 3, 5) or direct.shape != (32768, 4):
                    raise ValueError(f"Unexpected array shapes in {path.name}")
                # The last coordinate is L-infinity distance in ordinary/native.
                # The conditional array stores q-weighted differences, not distances.
                for samples in (ordinary, native):
                    np.testing.assert_array_equal(samples[:, :, 4] > 0.05, samples[:, :, 1])
                native_primary.append(native[:, 1, 1] - native[:, 0, 1])
                direct_primary.append(direct[:, 1])
                for t in THRESHOLDS:
                    ref, merged = (ordinary[:, :, 4] > t).T
                    by_cutoff[t].append(merged.astype(np.int8) - ref.astype(np.int8))
                    counts[t] += [ref.sum(), merged.sum(),
                                  np.count_nonzero(merged & ~ref), np.count_nonzero(ref & ~merged)]
            for t, draws in by_cutoff.items():
                mean, mcse, low, high = block_interval(draws)
                n = sum(map(len, draws))
                ref, merged, plus, minus = map(int, counts[t])
                np.testing.assert_allclose(mean, 100 * (plus - minus) / n, atol=1e-12)
                sensitivity.append(dict(k0=fan[0], k1=fan[1], policy=policy, cutoff=t,
                    paired_draws=n, singleton_failures=ref, merged_failures=merged,
                    merged_only=plus, singleton_only=minus, singleton_risk_pct=100*ref/n,
                    merged_risk_pct=100*merged/n, difference_pp=mean, mcse_pp=mcse,
                    pointwise_95_low_pp=low, pointwise_95_high_pp=high))
            record = published[fan, policy]
            direct_mean, direct_se, direct_lo, direct_hi = block_interval(direct_primary)
            native_mean, native_se, native_lo, native_hi = block_interval(native_primary)
            radius = 100 * math.sqrt(2 * math.log(2 / .0125) * sum(c["q"]**2 for c in panel)
                                     / (12**2 * 32768))
            lower, upper = direct_mean - radius, direct_mean + radius
            metric = record["metrics"]["probability_fidelity_failure"]
            np.testing.assert_allclose([lower, upper], 100*np.array(record["primary_hoeffding_bonferroni_ci"]))
            np.testing.assert_allclose([direct_mean, direct_se, direct_lo, direct_hi],
                                      100*np.array([metric["conditional_shift"]["mean"],
                                                    metric["conditional_shift"]["se"],
                                                    *metric["conditional_shift"]["ci"]]))
            np.testing.assert_allclose([native_mean, native_se, native_lo, native_hi],
                                      100*np.array([metric["native_shift"]["mean"], metric["native_shift"]["se"],
                                                    *metric["native_shift"]["ci"]]))
            primary.append(dict(k0=fan[0], k1=fan[1], policy=policy, cutoff=0.05,
                direct_shift_pp=direct_mean, direct_mcse_pp=direct_se,
                direct_simultaneous_low_pp=lower, direct_simultaneous_high_pp=upper,
                direct_wholly_in_band=lower >= -1 and upper <= 1,
                native_shift_pp=native_mean, native_mcse_pp=native_se,
                native_pointwise_low_pp=native_lo, native_pointwise_high_pp=native_hi,
                native_wholly_in_band=native_lo >= -1 and native_hi <= 1))
    return sensitivity, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Root of the public observation repository")
    parser.add_argument("--inputs", type=Path, help="Directory containing cora.tgz and citeseer.tgz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = args.inputs if args.inputs is not None else args.repo / "artifact/prior/round2/inputs"
    exposure, ratios = fixed_exposure(args.repo, inputs)
    sensitivity, primary = threshold_study(args.repo)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, records in [("fixed_exposure.csv", exposure), ("fixed_trace_ratios.csv", ratios),
                              ("threshold_sensitivity.csv", sensitivity), ("primary_intervals.csv", primary)]:
        write_csv(args.output / filename, records)
    for graph in ("cora", "citeseer"):
        rows = [r for r in exposure if r["graph"] == graph and r["k0"] == 8]
        median_ratio = np.median([r["ratio"] for r in ratios if r["graph"] == graph])
        print(f"{graph}: {sum(r['exposure']==0 for r in rows)}/{len(rows)} roots with zero exposure; "
              f"observed median trace ratio {median_ratio:.5f}")
    print(f"Primary intervals wholly inside +/-1 pp: {sum(r['direct_wholly_in_band'] for r in primary)}/4 "
          f"direct simultaneous, {sum(r['native_wholly_in_band'] for r in primary)}/4 native pointwise")
    print(f"Recomputed {len(sensitivity)} paired ordinary-simulator threshold comparisons.")


if __name__ == "__main__":
    main()

