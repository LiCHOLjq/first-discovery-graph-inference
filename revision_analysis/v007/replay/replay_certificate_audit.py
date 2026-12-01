"""Rerun the timestamp-order, within-day shuffle, timeout and certificate-cost audits.

Python 3.9+ and NumPy. Supply SNAP's email-Eu-core-temporal.txt.gz unchanged.
Example: python replay_certificate_audit.py input.txt.gz result.json --cpu 8
Only aggregate measurements are written. No network access is used.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
from math import comb
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np


INPUT_SHA = "f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6"
CAP, DAY = 32, 86400
FIRST_FANOUTS = (8, 2)


def time_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def percentiles(values):
    return dict(zip(("p50", "p90", "p95", "p99"),
                    np.quantile(values, [.50, .90, .95, .99]).tolist()))


def make_index(first_half, vertices):
    incoming = [set() for _ in range(vertices)]
    for sender, recipient, _ in first_half:
        if sender != recipient:
            incoming[recipient].add(sender)
    return incoming, [len(neighbors) for neighbors in incoming]


def batches(days, origin, timeout=None, rng=None):
    for day, events in days.items():
        end = origin + (day + 1) * DAY
        ordered = events
        if rng is not None:
            if timeout is not None:
                raise ValueError("Shuffles are only used for the size-only control")
            indices = rng.permutation(len(events))
            ordered = [(events[int(j)][0], timestamp, events[int(j)][2])
                       for j, (_, timestamp, _) in zip(indices, events)]
        start = 0
        while start < len(ordered):
            deadline = end if timeout is None else min(end, ordered[start][1] + timeout)
            stop = start + 1
            while stop < len(ordered) and stop - start < CAP and ordered[stop][1] <= deadline:
                stop += 1
            group = ordered[start:stop]
            dispatch = group[-1][1] if len(group) == CAP else deadline
            yield group, dispatch
            start = stop


def overlap(root, members, incoming, degree):
    neighbors = incoming[root]
    # For both schedules the eligible vertices are exactly those with degree > 2.
    # No self-loops remain, so probing the root itself adds no eligible match.
    return sum(v in neighbors and degree[v] > 2 for v in members)


def hit_counts(d, a, k):
    """Return the exact numerator and denominator of the exposure probability."""
    if a == 0:
        return 0, 1
    s = min(k, d)
    total = comb(d, s)
    return total - comb(d - a, s), total


def probability(root, members, incoming, degree, first_fanout):
    hit, total = hit_counts(degree[root], overlap(root, members, incoming, degree), first_fanout)
    return hit / total


def policy_summary(groups, incoming, degree, n_events):
    certified = np.zeros(n_events, dtype=bool)
    seen = np.zeros(n_events, dtype=bool)
    counts = Counter()
    waits, per_batch = [], []
    for group, dispatch in groups:
        members = tuple(dict.fromkeys(sender for sender, _, _ in group))
        per_batch.append(len(members))
        counts["batches"] += 1
        counts["events"] += len(group)
        counts["distinct_sender_batch_pairs"] += len(members)
        passing = set()
        for root in members:
            a = overlap(root, members, incoming, degree)
            for k in FIRST_FANOUTS:
                hits, total = hit_counts(degree[root], a, k)
                if (hits * 100 <= total) != (a == 0):
                    raise ValueError("The degree-limited equivalence failed")
            if not a:
                passing.add(root)
        for sender, timestamp, i in group:
            if seen[i]:
                raise ValueError("Reused held-out event")
            seen[i] = True
            passed = sender in passing
            certified[i] = passed
            counts["zero_degree_events"] += degree[sender] == 0
            counts["zero_degree_certified"] += degree[sender] == 0 and passed
            waits.append(dispatch - timestamp)
    if not seen.all():
        raise ValueError("Incomplete replay")
    counts["certified_events"] = int(certified.sum())
    positive = counts["events"] - counts["zero_degree_events"]
    positive_certs = counts["certified_events"] - counts["zero_degree_certified"]
    return dict(counts, positive_degree_events=positive, positive_degree_certified=positive_certs,
                positive_degree_coverage=positive_certs / positive, coverage=counts["certified_events"] / n_events,
                events_per_batch=n_events / counts["batches"], batch_unique_senders=percentiles(per_batch),
                wait_seconds=percentiles(waits)), certified


def paired_comparison(records, base, new, base_mask, new_mask):
    extra = new["distinct_sender_batch_pairs"] - base["distinct_sender_batch_pairs"]
    gross = int((new_mask & ~base_mask).sum())
    lost = int((base_mask & ~new_mask).sum())
    delta = gross - lost
    if delta != new["certified_events"] - base["certified_events"]:
        raise ValueError("Certificate counts differ from transition table")
    records.update(additional_distinct_sender_batch_pairs=extra, newly_certified_events=gross,
                   previously_certified_events_now_uncertified=lost, net_added_certified_events=delta,
                   additional_pairs_per_net_added_certificate=extra / delta,
                   additional_pairs_per_newly_certified_event=extra / gross,
                   distinct_item_ratio=new["distinct_sender_batch_pairs"] / base["distinct_sender_batch_pairs"])


def numerical_witnesses():
    # Root has d distinct incoming neighbors; exactly one is a co-seed. Give
    # that co-seed 3 incoming leaves so min(2,3) differs from min(8,3).
    rows = []
    for k in FIRST_FANOUTS:
        for d in (100*k-1, 100*k, 100*k+1):
            root, co_seed = d, 0
            source_rows = [(v, root, 0) for v in range(d)] + [(v, co_seed, 0) for v in range(d+1,d+4)]
            incoming, degree = make_index(source_rows, d+4)
            a = overlap(root, (root, co_seed), incoming, degree)
            hits, total = hit_counts(d, a, k)
            if a != 1 or hits*d != k*total:
                raise ValueError("Realized one-companion identity failed")
            rows.append(dict(first_fanout=k, root_degree=d, eligible_companions=a, q=hits/total,
                             positive_q_certified_at_one_pp=(100*hits <= total)))
    return rows


def score_batch(events, incoming, degree, k):
    # Assemble the batch from raw sender IDs. A dict both deduplicates senders
    # and restores the event multiplicities when producing the event output.
    members = tuple(dict.fromkeys(events))
    scores = {root: probability(root, members, incoming, degree, k) for root in members}
    return [scores[v] for v in events]


def benchmark(raw_batches, incoming, degree, repeat):
    prepared = [tuple(dict.fromkeys(events)) for events in raw_batches]
    out = {}
    for k in FIRST_FANOUTS:
        # Both paths return identical event results before timing.
        for events, members in zip(raw_batches, prepared):
            ref = {r: probability(r, members, incoming, degree, k) for r in members}
            if score_batch(events, incoming, degree, k) != [ref[r] for r in events]:
                raise ValueError("Per-root and per-batch paths disagree")
        roots, batches_ns, timer_calls, rounds = [], [], [], []
        for run in range(-2, repeat):
            # Alternate path order across passes to reduce time-order effects.
            root_ns, batch_ns = [], []
            for path in (("root", "batch") if run % 2 == 0 else ("batch", "root")):
                if path == "root":
                    for members in prepared:
                        for root in members:
                            begin = perf_counter_ns()
                            value = probability(root, members, incoming, degree, k)
                            elapsed = perf_counter_ns() - begin
                            root_ns.append(elapsed)
                else:
                    for events in raw_batches:
                        begin = perf_counter_ns()
                        value = score_batch(events, incoming, degree, k)
                        elapsed = perf_counter_ns() - begin
                        batch_ns.append(elapsed)
            if run < 0:
                continue
            empty = []
            for _ in range(len(root_ns)):
                start = perf_counter_ns()
                empty.append(perf_counter_ns() - start)
            roots.extend(root_ns)
            batches_ns.extend(batch_ns)
            timer_calls.extend(empty)
            rounds.append(dict(pass_index=run+1, per_root_ns=percentiles(root_ns),
                               per_batch_ns=percentiles(batch_ns)))
        out[str(k)] = dict(single_root_calls=len(roots), batch_calls=len(batches_ns),
                           single_root_ns=percentiles(roots), batch_ns=percentiles(batches_ns),
                           adjacent_timer_calls_ns=percentiles(timer_calls), passes=rounds)
    return out


def run(source, cpu, repeats):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    started = time_now()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != INPUT_SHA:
        raise ValueError("Unexpected upstream archive checksum")
    with gzip.open(source, "rt", encoding="ascii") as stream:
        data = [tuple(map(int, line.split())) for line in stream if line.strip() and not line.startswith("#")]
    data.sort(key=lambda row: row[2])
    origin = data[0][2]
    cutoff = origin + (data[-1][2]-origin+2)//2
    first_half = [r for r in data if r[2] < cutoff]
    second_half = [r for r in data if r[2] >= cutoff]
    days = defaultdict(list)
    for event_id, (sender, _, t) in enumerate(second_half):
        days[(t-origin)//DAY].append((sender, t, event_id))
    n = 1+max(max(s, t) for s, t, _ in data)
    build_ns = []
    for i in range(9):
        gc.collect()
        start = perf_counter_ns()
        index = make_index(first_half, n)
        elapsed = perf_counter_ns() - start
        if i > 1:
            build_ns.append(elapsed)
        del index
    incoming, degree = make_index(first_half, n)
    policies = []
    for timeout in (None, 300, 60):
        summary, mask = policy_summary(batches(days, origin, timeout), incoming, degree, len(second_half))
        if timeout is None:
            baseline, baseline_mask = summary, mask
        else:
            paired_comparison(summary, baseline, summary, baseline_mask, mask)
        summary["timeout_seconds"] = timeout
        policies.append(summary)
    shuffles = []
    for seed in range(33000,33020):
        row, _ = policy_summary(batches(days,origin,rng=np.random.default_rng(seed)),
                                incoming,degree,len(second_half))
        row["seed"] = seed
        shuffles.append({key:row[key] for key in ("seed","distinct_sender_batch_pairs","certified_events",
                         "zero_degree_certified","positive_degree_certified","positive_degree_coverage")})
    pc = [r["positive_degree_certified"] for r in shuffles]
    distinct = [r["distinct_sender_batch_pairs"] for r in shuffles]
    sc = dict(positive_certificates_min_median_max=[min(pc),median(pc),max(pc)],
              order_to_shuffle_ratio=baseline["positive_degree_certified"]/median(pc),
              order_to_shuffle_ratio_min_max=[baseline["positive_degree_certified"]/max(pc),
                                              baseline["positive_degree_certified"]/min(pc)],
              shuffle_median_positive_coverage=median(pc)/baseline["positive_degree_events"],
              distinct_pairs_min_median_max=[min(distinct),median(distinct),max(distinct)])
    raw_batches = [[int(v) for v,_,_ in group] for group,_ in batches(days, origin)]
    machine = dict(os=platform.system(), architecture=platform.machine(), cpu_model="unrecorded",
                   affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                   python=platform.python_version(), numpy=np.__version__)
    cpuinfo=Path("/proc/cpuinfo")
    if cpuinfo.exists():
        model = next((line.split(":",1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith("model name") and ":" in line), None)
        if model:
            machine["cpu_model"] = model
    timings = benchmark(raw_batches,incoming,degree,repeats)
    return dict(input_sha256=digest, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                start_utc=started, finish_utc=time_now(), environment=machine,
                historical_events=len(first_half), historical_edges=sum(degree), max_degree=max(degree),
                cutoff=cutoff, policies=policies, timestamp_vs_shuffle=sc, shuffled_controls=shuffles,
                positive_q_witnesses=numerical_witnesses(), index_build_ns=build_ns,
                index_build_ns_quantiles=percentiles(build_ns), timed_passes=repeats,
                warmup_passes=2, certificate_timings=timings)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cpu",type=int)
    parser.add_argument("--passes",type=int,default=11)
    args=parser.parse_args()
    if args.passes < 1:
        parser.error("The number of timed passes must be positive.")
    report=run(args.input,args.cpu,args.passes)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
