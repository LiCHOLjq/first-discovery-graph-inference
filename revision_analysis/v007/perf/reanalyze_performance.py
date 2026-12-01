"""Recompute the schedule, forward-only ceiling, and paired CPU-memory summaries.

Usage: python reanalyze_performance.py <artifact/batch/raw_results.json>
       <artifact/revision/reuse/worker_measurements.json> <output.json>
These inputs are in the public observation release (537a2d0).
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, geometric_mean, stdev

DISJOINT = "disjoint_cache"
COUNT = "count_key"
MIB = 2**20
STAGES = ("sampling_s", "input_cache_s", "plan_s", "forward_s", "total_s")


def latency(rows):
    cells = defaultdict(lambda: defaultdict(dict))
    grid = ("dataset", "batch_kind", "batch_size", "hidden", "k0", "k1")
    for r in rows:
        for stage in STAGES:
            v = median(e[stage] for e in r["raw_timings"])
            assert math.isclose(v, r[stage], rel_tol=1.e-12)
        key = tuple(r[k] for k in grid)
        assert r["method"] not in cells[key][r["replicate"]]
        cells[key][r["replicate"]][r["method"]] = r
    assert len(cells) == 108 and len(rows) == 1620
    schedules = defaultdict(list)
    log_blocks = defaultdict(list)
    fixed = {}
    config_stats = []
    for key, block in sorted(cells.items()):
        assert set(block) == set(range(5))
        ratios, state_diff, state_frac = [], [], []
        sum_d = sum_c = 0
        for rep, m in sorted(block.items()):
            d, c = m[DISJOINT], m[COUNT]
            ratios.append(d["total_s"]/c["total_s"])
            state_diff.append(d["states"]-c["states"])
            state_frac.append((d["states"]-c["states"])/d["states"])
            sum_d += d["states"]
            sum_c += c["states"]
            log_blocks[rep].append(math.log(ratios[-1]))
        stat = {"speedups":ratios, "state_differences":state_diff, "state_fractions":state_frac,
                "disjoint_states":sum_d, "count_key_states":sum_c}
        schedules[key[-2:]].append(stat)
        config_stats.append(median(ratios))
        if (key[0],) + key[2:] == ("citeseer",512,128,8,2):
            def paired(metric, method=DISJOINT):
                return [1000*(m[method][metric]-m[COUNT][metric]) for _,m in sorted(block.items())]
            per_method = {}
            for method in (DISJOINT, COUNT, "generic_cse"):
                med = {s:1000*median(m[method][s] for m in block.values()) for s in STAGES}
                share = med["forward_s"]/med["total_s"]
                per_method[method] = {"marginal_medians_ms":med,
                    "forward_fraction_ratio_of_medians":share,
                    "forward_only_ceiling_ratio_of_medians":1/(1-share),
                    "forward_fraction_median_of_draw_ratios":median(m[method]["forward_s"]/
                                                               m[method]["total_s"] for m in block.values()),
                    "paired_forward_difference_ms":median(paired("forward_s",method)),
                    "paired_total_difference_ms":median(paired("total_s",method))}
            per_method["paired_disjoint_minus_count_ms"] = {s:median(paired(s)) for s in STAGES}
            per_method["paired_total_savings_fraction_of_baseline_median_forward"] = (
                median(paired("total_s"))/per_method[DISJOINT]["marginal_medians_ms"]["forward_s"])
            fixed[key[1]] = per_method
    by_sched = {}
    for schedule, recs in sorted(schedules.items()):
        sumd = sum(r["disjoint_states"] for r in recs); sumc = sum(r["count_key_states"] for r in recs)
        assert len(recs)==36
        by_sched[str(list(schedule))] = {
            "configurations":len(recs),"pairs":sum(len(r["speedups"]) for r in recs),
            "geometric_mean_of_36_config_medians":geometric_mean(median(r["speedups"]) for r in recs),
            "geometric_mean_of_180_paired_speedups":geometric_mean(v for r in recs for v in r["speedups"]),
            "median_of_36_config_median_state_differences":median(median(r["state_differences"]) for r in recs),
            "median_of_36_config_median_state_fractions":median(median(r["state_fractions"]) for r in recs),
            "summed_disjoint_state_occurrences":sumd,"summed_count_key_state_occurrences":sumc,
            "summed_removed_state_occurrences":sumd-sumc,"summed_removed_fraction":1-sumc/sumd}
    logs = [mean(log_blocks[r]) for r in range(5)]
    # Five replicate indices are reused in all configurations. Keep all 108
    # same-index observations together. An interval describes seed/timing
    # variation conditional on this CPU and the fixed matrix.
    center=mean(logs)
    margin=2.7764451051977987*stdev(logs)/math.sqrt(5)
    wins=sum(v>1 for v in config_stats);ties=sum(v==1 for v in config_stats);n=len(config_stats)-ties
    sign_p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,n-wins)+1))/2**n)
    return {"schedules":by_sched,"fixed_citeseer_stage_bounds":fixed,
            "geometric_mean_540_paired_totals":math.exp(center),
            "same_seed_block_geomeans":[math.exp(v) for v in logs],
            "approximate_95pct_t_interval_across_five_seed_blocks":[math.exp(center-margin),math.exp(center+margin)],
            "favorable_configs":wins,"unfavorable_configs":n-wins,"ties":ties,
            "reference_two_sided_sign_p_if_independent":sign_p}


def memory(rows):
    groups=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        key=tuple(r[k] for k in ("dataset","batch_kind","k0","k1"))
        assert r["method"] not in groups[key][r["replicate"]]
        groups[key][r["replicate"]][r["method"]] = r["memory"]
    assert len(groups)==12 and len(rows)==180
    result=[]
    for key, block in sorted(groups.items()):
        assert set(block)==set(range(5))
        f="forward_added_peak_bytes"; rss="pipeline_peak_rss_bytes"
        record=dict(zip(("graph","policy","k0","k1"),key))
        for col,field in (("rss",rss),("forward",f)):
            for method in (DISJOINT,COUNT):
                record[method+"_"+col+"_MiB"] = median(m[method][field]/MIB for m in block.values())
            record[col+"_paired_saving_percent"] = median(100*(1-m[COUNT][field]/m[DISJOINT][field])
                                                          for m in block.values())
            record[col+"_saving_from_separate_medians_percent"] = 100*(1 - record[COUNT+"_"+col+"_MiB"]
                                                                        /record[DISJOINT+"_"+col+"_MiB"])
        record["disjoint_forward_share_ratio_of_medians_percent"]= (
            100*record[DISJOINT+"_forward_MiB"]/record[DISJOINT+"_rss_MiB"])
        result.append(record)
    return result


def verify_small_batch(path):
    experiment=json.loads(path.read_bytes())
    blocks=experiment["timing_blocks"]
    assert len(blocks)==120 and all(b["warmup_output_bits_equal"] for b in blocks)
    times={}
    for block in blocks:
        totals={}
        assert len(block["method_orders"])==9 and all(sorted(o)==sorted(block["raw_times_s"])
                                                     for o in block["method_orders"])
        for method,observations in block["raw_times_s"].items():
            assert len(observations)==9
            assert all(math.isclose(sum(t[k] for k in STAGES[:-1]),t["total_s"],
                                    abs_tol=1.e-12) and min(t.values())>=0 for t in observations)
            totals[method]=1000*median(t["total_s"] for t in observations)
        key=(block["size"],block["policy"])
        times.setdefault(key,[]).append((totals[DISJOINT],totals[COUNT],
                                      100*(1-block["states"][COUNT]/block["states"][DISJOINT])))
    for r in experiment["timing_summary"]:
        ds,cs,rem=zip(*times[r["size"],r["policy"]])
        assert len(ds)==20
        for x,k in [(median(ds),"disjoint_ms"),(median(cs),"count_key_ms"),
                    (median(rem),"states_removed_percent"),(median(x/y for x,y in zip(ds,cs)),"paired_speedup"),
                    (median(x-y for x,y in zip(ds,cs)),"paired_ms_saved")]:
            assert math.isclose(x,r[k],abs_tol=1.e-12)
    for r in experiment["equal_budget_memory"]:
        v=r["tracked_live_bytes"]
        assert r["incremental_peak_bytes"]==max(v)-v[0] and len(v)==r["timeline_events"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_timings",type=Path)
    parser.add_argument("memory_workers",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--small-batches",type=Path,help="Verify a fresh or archived small-batch output.")
    args=parser.parse_args()
    inputs=[args.batch_timings,args.memory_workers]
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    result={"input_sha256":source,"latency":latency(json.loads(inputs[0].read_bytes())),
            "memory":memory(json.loads(inputs[1].read_bytes()))}
    if args.small_batches:
        verify_small_batch(args.small_batches)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
