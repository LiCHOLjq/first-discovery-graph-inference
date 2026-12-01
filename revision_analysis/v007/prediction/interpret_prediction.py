"""Compare archived exposure effects, panel variances and independent shift estimates."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t as student


def read(path):
    return json.loads(path.read_text())


def outjson(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def blocks(draws, nblock=32):
    draws = np.asarray(draws, dtype=float)
    return draws.reshape(len(draws), nblock, -1).mean(axis=(0,2))


def stats(v):
    v = np.asarray(v)
    mean = float(v.mean())
    se = float(v.std(ddof=1)/math.sqrt(len(v)))
    h = se * student.ppf(.975,len(v)-1)
    return dict(estimate=mean, se=se, interval=[mean-h,mean+h])


def diff(a,b):
    a,b = np.asarray(a),np.asarray(b)
    v1,v2 = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    v = v1+v2
    dof = v*v / (v1*v1/(len(a)-1)+v2*v2/(len(b)-1))
    est = float(a.mean()-b.mean())
    se = math.sqrt(v)
    half = student.ppf(.975,dof)*se
    return dict(estimate=est, se=se, t=est/se, df=dof,
                p=2*student.sf(abs(est/se), dof), interval=[est-half,est+half])


def holm(results):
    ordered = sorted(results,key=lambda r:r["p"])
    previous = 0.0
    for i,row in enumerate(ordered):
        previous = min(1.,max(previous,row["p"]*(len(ordered)-i)))
        row["holm_p"] = previous


def exposure_analysis(artifact, out):
    ar = artifact/"audit"
    source = read(ar/"blocks.json")
    results = []
    cell_rows = []
    for group in read(ar/"summary.json")["groups"]:
        graph,fan=group["graph"],group["fanout"]
        pop=[r for r in source if r["graph"]==graph and r["fanout"]==fan]
        ordinary=np.array([r["coupled_skip"] for r in pop])
        conditional=np.array([r["conditional"] for r in pop])
        q=np.array([r["exposure"] for r in pop])
        delta=float(conditional.mean())
        var_c=conditional.var(axis=1,ddof=1)
        var_o=ordinary.var(axis=1,ddof=1)
        keep=(q>0)&(var_c>0)
        goodq=q>0
        floor=sum(var_c[goodq]/q[goodq])/sum(var_c)
        empirical=ordinary.mean(0).var(ddof=1)/conditional.mean(0).var(ddof=1)
        np.testing.assert_allclose(empirical,group["replicate_variance_ratio"])
        np.testing.assert_allclose(delta,group["conditional"]["mean"])
        # Divide by the same panel weights used for the signed change.
        qbar=float(q.mean())
        row=dict(graph=graph,fanout=fan,exposure=qbar,delta=delta,singleton_mse=group["singleton_mse"],
                 covered_effect=delta/qbar,relative_change_percent=100*delta/group["singleton_mse"],
                 observed_panel_variance_ratio=empirical,reciprocal_mean_exposure=1/qbar,
                 estimated_variance_weighted_floor=floor,
                 unconditional_valid_panel_floor=1/q.max(),
                 informative_ratio_cells=int(keep.sum()),
                 cells_total=len(pop),zero_q_cells=int((q==0).sum()),
                 empirical_cell_ratios_below_cell_floor=int((var_o[keep]/var_c[keep]<1/q[keep]).sum()))
        results.append(row)
        for ix,r in enumerate(pop):
            cell_rows.append(dict(graph=graph,k0=fan[0],k1=fan[1],root=r["root"],fit=r["model_seed"],
                                  q=q[ix],ordinary_block_variance=var_o[ix],conditional_block_variance=var_c[ix],
                                  observed_ratio=var_o[ix]/var_c[ix] if keep[ix] else "",
                                  root_floor=1/q[ix] if goodq[ix] else ""))
    amazon=read(ar/"amazon_summary.json")
    rows=read(ar/"amazon_blocks.json")
    for g in amazon["summaries"]:
        fan=g["fan"]; qbar=delta=base=0.
        for h, size in enumerate(amazon["strata"]):
            a=[r for r in rows if r["fan"]==fan and r["stratum"]==h]
            assert len(a)==48 and len({r["root"] for r in a})==24
            w=size/sum(amazon["strata"])
            delta+=w*np.mean([np.mean(r["blocks"]) for r in a])
            qbar+=w*np.mean([r["exposure"] for r in a])
            base+=w*np.mean([r["singleton_mse"] for r in a])
        np.testing.assert_allclose([qbar,delta,base],[g["weighted_exposure"],g["delta"],g["singleton_mse"]],rtol=1e-10)
        results.append(dict(graph="amazon",fanout=fan,exposure=qbar,delta=delta,singleton_mse=base,
                            covered_effect=delta/qbar,relative_change_percent=100*delta/base))
    ratios=[]
    for g in ("cora","citeseer","amazon"):
        a,b=[next(r for r in results if r["graph"]==g and r["fanout"]==f) for f in ([8,2],[2,8])]
        ratios.append(dict(graph=g, exposure_ratio=a["exposure"]/b["exposure"],
                           raw_abs_effect_ratio=abs(b["delta"]/a["delta"]),
                           per_exposure_abs_effect_ratio=abs(b["covered_effect"]/a["covered_effect"])))
    with (out/"root_variances.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(cell_rows[0]));wr.writeheader();wr.writerows(cell_rows)
    tr=read(artifact/"revision/traffic_bound/summary.json")["original"]
    trace={k:tr[0][k]/tr[1][k] for k in ("mean_q","median_q","p95_q")}
    outjson(out/"exposure_effects.json",dict(panels=results,ratios=ratios,trace_ratio=trace))


def shift_analysis(artifact, out, draws, run):
    folder=artifact/"revision/sampling_audit"
    panels=read(folder/"service_summary.json")["panels"]
    cells=read(folder/"cells.json")
    q1_checks=[]; native_checks=[]; fresh_checks=[]; rows=[]
    rec=read(run)
    if rec["draw_sha256"]!=hashlib.sha256(draws.read_bytes()).hexdigest():
        raise ValueError("Follow-up observation hash mismatch")
    with np.load(draws) as new:
        roots=new["roots"].tolist()
        for p in panels:
            fan,law=p["fanout"],p["law"]
            meta=[next(c for c in cells if c["root"]==r and c["fanout"]==fan and c["law"]==law) for r in roots]
            d_native=[];d_ordinary=[];d_cond=[]
            for cell in meta:
                path=folder/"draws"/cell["path"]
                if hashlib.sha256(path.read_bytes()).hexdigest()!=cell["sha256"]:
                    raise ValueError("Archived observation hash mismatch")
                with np.load(path) as z:
                    n,o,c=z["native"],z["ordinary"],z["conditional"]
                    d_native.append(n[:,1,1]-n[:,0,1])
                    d_ordinary.append((o[:,1,4]>.05).astype(float)-(o[:,0,4]>.05).astype(float))
                    d_cond.append(c[:,1])
            nat,ordinary,cond=[100*blocks(a) for a in (d_native,d_ordinary,d_cond)]
            fi = 0 if fan==[8,2] else 1
            li = 0 if law=="uniform" else 1
            f=new["native"][fi,li].astype(float)
            native_new=100*blocks(f[:,:,1]-f[:,:,0])
            before=stats(nat);after=stats(native_new);sim=stats(cond);ord_s=stats(ordinary)
            bounds=np.array(p["primary_hoeffding_bonferroni_ci"])*100
            np.testing.assert_allclose(before["interval"],100*np.array(p["metrics"]["probability_fidelity_failure"]["native_shift"]["ci"]))
            welch_q=diff(ordinary,cond); welch_n=diff(nat,cond); welch_f=diff(native_new,cond)
            q1_checks.append(welch_q); native_checks.append(welch_n);fresh_checks.append(welch_f)
            row=dict(fanout=fan,law=law,original_native=before,original_conditional=sim,original_ordinary=ord_s,
                     direct_simultaneous_bounds=bounds.tolist(),
                     width_ratio=np.ptp(before["interval"])/np.ptp(bounds),
                     direct_inside_native=bool(before["interval"][0]<=sim["estimate"]<=before["interval"][1]),
                     fresh_native=after,original_ordinary_minus_direct=welch_q,original_native_minus_direct=welch_n,
                     fresh_native_minus_original_direct=welch_f)
            rows.append(row)
        natural=100*blocks(new["explicit"]);cond_new=100*blocks(new["conditional"])
        q=new["q"]; seen=new["explicit_exposure"].mean(axis=1)
        fresh_q=dict(ordinary_explicit=stats(natural),direct=stats(cond_new),
                     explicit_minus_direct=diff(natural,cond_new),
                     exact_panel_exposure=float(q.mean()),explicit_panel_exposure=float(seen.mean()),
                     root_exposures=[dict(root=r,q=float(x),observed=float(y)) for r,x,y in zip(roots,q,seen)])
    holm(q1_checks);holm(native_checks);holm(fresh_checks)
    outjson(out/"shift_precision.json",dict(units="percentage points",panels=rows,fresh_q1=fresh_q))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifact",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--draws",required=True,type=Path)
    cli.add_argument("--run",required=True,type=Path)
    a=cli.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    exposure_analysis(a.artifact,a.output)
    shift_analysis(a.artifact,a.output,a.draws,a.run)

