"""Reproduce the finite email-trace batching sensitivity reported in the paper.

Input: the upstream SNAP email-Eu-core-temporal.txt.gz (source, recipient,
timestamp). Output: aggregate JSON only. Python 3.9+ standard library.
Example, from a repository checkout:
    python replay_deadlines.py artifact/inputs/email-Eu-core-temporal.txt.gz result.json
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from math import ceil, comb, floor
from pathlib import Path


INPUT_SHA256 = "f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6"
DAY = 86400
CAP = 32
SCHEDULES = ((8, 2), (2, 8))


def quantiles(values):
    """Median and 95th percentile using linear interpolation on all observations."""
    ordered = sorted(values)

    def estimate(p):
        index = (len(ordered) - 1) * p
        low, high = floor(index), ceil(index)
        return ordered[low] + (index - low) * (ordered[high] - ordered[low])

    return {"p50": estimate(0.5), "p95": estimate(0.95)}


@lru_cache(maxsize=None)
def certified(degree, eligible_companions, fanout):
    sample_size = min(degree, fanout)
    denominator = comb(degree, sample_size)
    favorable = denominator - comb(degree - eligible_companions, sample_size)
    # Compare exactly to 1/100, including at the boundary.
    return 100 * favorable <= denominator


def closed_batches(events, day_end, max_wait):
    """Ties at the timeout are admitted before closing; day_end is exclusive."""
    start = 0
    while start < len(events):
        deadline = day_end if max_wait is None else min(events[start][1] + max_wait, day_end)
        stop = start + 1
        while stop < len(events) and stop - start < CAP and events[stop][1] <= deadline:
            stop += 1
        group = events[start:stop]
        dispatch = group[-1][1] if len(group) == CAP else deadline
        yield group, dispatch
        start = stop


def evaluate(days, origin, incoming, eligible, timeout):
    zero_count = distinct_items = n_batches = 0
    pass_counts = {first: 0 for first, _ in SCHEDULES}
    modeled_waits, earliest_waits, spans = [], [], []
    for day, events in days.items():
        end = origin + (day + 1) * DAY
        for group, dispatch in closed_batches(events, end, timeout):
            multiplicities = Counter(sender for sender, _ in group)
            members = set(multiplicities)
            distinct_items += len(members)
            for root, weight in multiplicities.items():
                overlap = len(eligible[root] & members)
                degree = len(incoming[root])
                zero_count += weight * (overlap == 0)
                for k, _ in SCHEDULES:
                    passes = certified(degree, overlap, k)
                    if passes != (overlap == 0):
                        raise ValueError("Trace-specific zero-exposure equivalence failed")
                    pass_counts[k] += weight * passes
            last = group[-1][1]
            earliest_waits.extend(last - t for _, t in group)
            modeled_waits.extend(dispatch - t for _, t in group)
            spans.append(last - group[0][1])
            n_batches += 1
    n_events = len(modeled_waits)
    return {
        "timeout_seconds": timeout,
        "batches": n_batches,
        "events": n_events,
        "events_per_batch_mean": n_events / n_batches,
        "distinct_sender_batch_pairs": distinct_items,
        "distinct_senders_per_batch_mean": distinct_items / n_batches,
        "certified_at_zero": zero_count,
        "certified_at_one_percentage_point": {
            f"[{first},{second}]": pass_counts[first] for first, second in SCHEDULES
        },
        "certified_event_percent": 100 * zero_count / n_events,
        "first_to_last_span_seconds_per_batch": quantiles(spans),
        "last_arrival_minus_arrival_seconds_per_event": quantiles(earliest_waits),
        "modeled_dispatch_minus_arrival_seconds_per_event": quantiles(modeled_waits),
    }


def analyze(path):
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != INPUT_SHA256:
        raise ValueError("Input differs from the recorded SNAP temporal email archive")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        rows = [tuple(map(int, line.split())) for line in stream if line.strip() and not line.startswith("#")]
    rows.sort(key=lambda event: event[2])  # stable, retaining file order on ties
    origin = rows[0][2]
    cutoff = origin + (rows[-1][2] - origin + 2) // 2
    incoming, days = defaultdict(set), defaultdict(list)
    for sender, recipient, timestamp in rows:
        if timestamp < cutoff:
            if sender != recipient:
                incoming[recipient].add(sender)
        else:
            days[(timestamp - origin) // DAY].append((sender, timestamp))
    degrees = {root: len(neighbors) for root, neighbors in incoming.items()}
    eligible = defaultdict(set)
    for root, neighbors in incoming.items():
        eligible[root] = {v for v in neighbors if min(8, degrees.get(v, 0)) != min(2, degrees.get(v, 0))}
    settings = [evaluate(days, origin, incoming, eligible, timeout) for timeout in (None, 300, 60)]
    return {
        "input_sha256": checksum,
        "time_unit": "seconds",
        "cutoff_timestamp": cutoff,
        "active_heldout_days": len(days),
        "historical_nonself_edges": sum(degrees.values()),
        "maximum_historical_in_degree": max(degrees.values()),
        "batch_cap_events": CAP,
        "tie_and_day_rule": "Stable chronological order. Days are half-open 86400-second bins from the first timestamp. Arrivals exactly at a timeout join the open batch up to the cap.",
        "modeled_dispatch": "At the 32nd event for a full batch, otherwise at the earlier of first-event time plus timeout and elapsed-day end. Without a timeout, partial batches dispatch at day end, including the final day.",
        "last_arrival_minus_arrival": "Earliest feasible wait for the realized membership if dispatched at the last constituent event, not a measured service wait.",
        "schedules": settings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
