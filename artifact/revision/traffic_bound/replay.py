"""Exact per-request bounds for the predeclared temporal email replay."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


def exposure(degree, eligible_companions, fanout):
    count = min(degree,fanout)
    return 1 - math.comb(degree-eligible_companions,count) / math.comb(degree,count)


def make_lookup(max_degree, fanout):
    # A batch has at most 31 companion IDs.
    table = np.full((max_degree+1,32), np.nan)
    for degree in range(max_degree+1):
        for overlap in range(min(31,degree)+1):
            table[degree,overlap] = exposure(degree,overlap,fanout)
    return table


def exact_checks():
    checks = 0
    for d in range(9):
        for a in range(d+1):
            for k in [2,8]:
                selections = list(combinations(range(d),min(k,d)))
                hits = sum(any(u<a for u in row) for row in selections)
                assert abs(exposure(d,a,k)-hits/len(selections)) < 1e-12
                checks += 1
    return checks


def summarize(values, positive):
    return dict(events=len(values),mean_q=float(values.mean()),median_q=float(np.median(values)),
                p95_q=float(np.quantile(values,.95)),zero_certified=int((values==0).sum()),
                one_pp_certified=int((values<=.01+1e-13).sum()),positive_degree_events=int(positive.sum()),
                positive_one_pp=int(((values<=.01+1e-13)&positive).sum()))


def compute(days, degrees, eligible, lookups, seed, batch_writer, daily_writer):
    rng = np.random.default_rng(seed) if seed is not None else None
    full = [[],[]]
    masks = []
    for day, ids in sorted(days.items()):
        requests = np.asarray(ids,dtype=int)
        if rng is not None:
            requests = rng.permutation(requests)
        positive = degrees[requests]>0
        masks.append(positive)
        daily = np.empty((2,len(requests)),dtype=float)
        for start in range(0,len(requests),32):
            events = requests[start:start+32]
            nodes,inverse = np.unique(events,return_inverse=True)
            overlap = eligible[np.ix_(nodes,nodes)].sum(axis=1)
            for fi,fanout in enumerate([8,2]):
                bounds = lookups[fi][degrees[nodes],overlap][inverse]
                assert np.isfinite(bounds).all()
                daily[fi,start:start+len(events)] = bounds
                if seed is None:
                    batch_writer.writerow([day,start//32,fanout,len(nodes),len(events),
                                           int((bounds==0).sum()),int((bounds<=.01+1e-13).sum()),float(bounds.mean())])
        for fi,fanout in enumerate([8,2]):
            daily_writer.writerow([seed if seed is not None else 'timestamp',day,fanout,*summarize(daily[fi],positive).values()])
            full[fi].append(daily[fi])
    return [summarize(np.concatenate(x),np.concatenate(masks)) for x in full]


def run(source, out):
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(source,'rt') as stream:
        events = [tuple(map(int,line.split())) for line in stream if line.strip() and not line.startswith('#')]
    events.sort(key=lambda e:e[2])  # stable on ties
    origin = events[0][2]
    span = events[-1][2]-origin+1
    cutoff = origin + (span+1)//2
    edges = {(s,r) for s,r,t in events if t<cutoff and s!=r}
    n = 1+max(max(s,r) for s,r,_ in events)
    incoming = np.zeros((n,n),dtype=bool)
    for s,r in edges:
        incoming[r,s] = True
    degrees = incoming.sum(axis=1)
    eligible = incoming & (np.minimum(2,degrees)!=np.minimum(8,degrees))[None,:]
    days = defaultdict(list)
    for sender,_,t in events:
        if t>=cutoff: days[(t-origin)//86400].append(sender)
    lookups = [make_lookup(int(degrees.max()),k) for k in [8,2]]
    totals = []
    with gzip.open(out/'daily.csv.gz','wt',newline='') as fd, gzip.open(out/'batches.csv.gz','wt',newline='') as fb:
        daily,batches = csv.writer(fd),csv.writer(fb)
        daily.writerow(['order','day','first_fanout','events','mean_q','median_q','p95_q','zero_certified','one_pp_certified','positive_degree_events','positive_one_pp'])
        batches.writerow(['day','batch','first_fanout','distinct_senders','events','zero_certified','one_pp_certified','mean_q'])
        for seed in [None,*range(33000,33020)]:
            totals.append(compute(days,degrees,eligible,lookups,seed,batches,daily))
    total = sum(map(len,days.values()))
    for pair in totals:
        for row in pair:
            assert row['events']==total and row['zero_certified']<=row['one_pp_certified']<=total
    output = dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  protocol_sha256=hashlib.sha256((Path(__file__).parent/'protocol.md').read_bytes()).hexdigest(),
                  affinity=sorted(os.sched_getaffinity(0)),numpy=np.__version__,enumeration_checks=exact_checks(),
                  raw_events=len(events),historical_edges=len(edges),cutoff=cutoff,heldout_events=total,
                  days=len(days),batches=sum((len(ids)+31)//32 for ids in days.values()),fanouts=[[8,2],[2,8]],
                  original=totals[0],permutations={str(i):rows for i,rows in zip(range(33000,33020),totals[1:],strict=True)})
    (out/'summary.json').write_text(json.dumps(output,indent=2))
    print('verified',total,'events',len(totals),'orderings',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    run(args.input,args.out)
