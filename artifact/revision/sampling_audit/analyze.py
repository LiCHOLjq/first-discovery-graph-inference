"""Analysis of retained observations; never reruns inference."""
from pathlib import Path
import csv,hashlib,json,math
import numpy as np
from scipy.stats import t as student_t,norm,binom
HERE=Path(__file__).resolve().parent
NAMES=['squared_discrepancy','probability_fidelity_failure','argmax_disagreement','confidence_ge_0_8']
read=lambda p:json.loads((HERE/p).read_text())
def dump(name,obj):(HERE/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def interval(values,confidence=.95):
    values=np.asarray(values);m=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(len(values)))
    radius=float(student_t.ppf((1+confidence)/2,len(values)-1))*se
    return dict(mean=m,se=se,ci=[m-radius,m+radius],p=float(2*student_t.sf(abs(m/se),len(values)-1)) if se else float(m==0),blocks=len(values))
def holm(rows,key='p'):
    previous=0.
    for i,row in enumerate(sorted(rows,key=lambda r:r[key])):
        previous=max(previous,min(1.,row[key]*(len(rows)-i)));row['holm_p']=previous
def quantile(values):
    v=np.sort(values);n=len(v)
    lo=max(0,int(binom.ppf(.025,n,.95))-1);hi=min(n-1,int(binom.ppf(.975,n,.95)))
    return dict(q95=float(np.quantile(v,.95)),order_stat_ci95=[float(v[lo]),float(v[hi])],draws=n)

def service_analysis():
    cells=read('cells.json');root_rows=[];data={};validations=[]
    for cell in cells:
        path=HERE/'draws'/cell['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==cell['sha256']
        with np.load(path) as archive:native=archive['native'];ordinary=archive['ordinary'];conditional=archive['conditional']
        assert native.shape==(1024,3,5) and ordinary.shape==(16384,2,5) and conditional.shape==(32768,4)
        assert np.isfinite(native).all() and np.isfinite(ordinary).all() and np.isfinite(conditional).all()
        nblocks=native.reshape(32,32,3,5).mean(1);oblocks=ordinary.reshape(32,512,2,5).mean(1);cblocks=conditional.reshape(32,1024,4).mean(1)
        row={k:cell[k] for k in ['name','root','degree','fanout','law','q','mse_bound','native_seconds']}
        row['metrics']={};row['tails']={}
        for mi,name in enumerate(NAMES):
            row['metrics'][name]=dict(conditional_shift=interval(cblocks[:,mi]),native_shift=interval(nblocks[:,1,mi]-nblocks[:,0,mi]),native_disjoint_shift=interval(nblocks[:,2,mi]-nblocks[:,0,mi]),simulator_singleton=float(ordinary[:,0,mi].mean()),simulator_merged=float(ordinary[:,1,mi].mean()))
            for mode in range(3):
                reference=oblocks[:,int(mode==1),mi]
                nv=nblocks[:,mode,mi];delta=float(nv.mean()-reference.mean())
                se=float(np.sqrt(nv.var(ddof=1)/32+reference.var(ddof=1)/32))
                z=delta/se if se else 0. if delta==0 else math.copysign(1e100,delta)
                validations.append(dict(cell=cell['name'],mode=['singleton','merged','disjoint'][mode],metric=name,difference=delta,se=se,z=z,p=float(2*norm.sf(abs(z)))))
        for mode in range(3):row['tails']['native_'+['singleton','merged','disjoint'][mode]]=quantile(native[:,mode,4])
        for mode in range(2):row['tails']['simulator_'+['singleton','merged'][mode]]=quantile(ordinary[:,mode,4])
        root_rows.append(row);data[cell['name']]=dict(meta=cell,n=nblocks,o=oblocks,c=cblocks)
    holm(validations)
    panels=[]
    for fan in ([8,2],[2,8]):
      for law in ('uniform','neighbor_enriched'):
        selected=[v for v in data.values() if list(v['meta']['fanout'])==fan and v['meta']['law']==law]
        assert len(selected)==12
        row=dict(fanout=fan,law=law,roots=[v['meta']['root'] for v in selected],mean_q=float(np.mean([v['meta']['q'] for v in selected])),metrics={})
        for mi,name in enumerate(NAMES):
            c=np.mean([v['c'][:,mi] for v in selected],axis=0)
            n=np.mean([v['n'][:,1,mi]-v['n'][:,0,mi] for v in selected],axis=0)
            d=np.mean([v['n'][:,2,mi]-v['n'][:,0,mi] for v in selected],axis=0)
            root_effects=[float(v['c'][:,mi].mean()) for v in selected]
            row['metrics'][name]=dict(conditional_shift=interval(c),native_shift=interval(n),native_disjoint_shift=interval(d),singleton=float(np.mean([v['o'][:,0,mi].mean() for v in selected])),root_min=min(root_effects),root_max=max(root_effects),root_abs_q90=float(np.quantile(np.abs(root_effects),.9)))
        primary=row['metrics'][NAMES[1]]['conditional_shift'];row['p']=primary['p']
        radius=math.sqrt(2*math.log(2/.0125)*sum(v['meta']['q']**2 for v in selected)/(12**2*32768))
        row['primary_hoeffding_bonferroni_ci']=[primary['mean']-radius,primary['mean']+radius]
        low,high=row['primary_hoeffding_bonferroni_ci']
        row['practical_band']='contained in +/-0.01' if low>-.01 and high<.01 else 'below -0.01' if high<-.01 else 'above +0.01' if low>.01 else 'unresolved relative to +/-0.01'
        panels.append(row)
    holm(panels)
    report=dict(primary_event='max_class_abs_probability_difference > 0.05',practical_scale=.01,conditional_ci_scope='fixed root/model-panel Monte Carlo uncertainty',additional_analysis='Distribution-free Hoeffding intervals were added before inspecting results; per-contrast alpha .0125 yields simultaneous family coverage >=.95 by Bonferroni.',panels=panels,root_records=root_rows)
    dump('service_summary.json',report)
    dump('native_validation.json',dict(comparisons=len(validations),holm_rejections_05=sum(r['holm_p']<.05 for r in validations),max_abs_z=max(abs(r['z']) for r in validations),note='Compatibility checks on native and simulated marginals; absence of rejection is not equivalence.',rows=validations))
    with (HERE/'root_primary.csv').open('w',newline='') as stream:
        names=['root','degree','k0','k1','law','q','conditional_delta','ci_low','ci_high','native_delta','native_ci_low','native_ci_high','singleton_failure_probability','native_single_q95','native_merged_q95']
        writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader()
        for row in root_rows:
            m=row['metrics'][NAMES[1]];ci=m['conditional_shift'];nv=m['native_shift']
            writer.writerow(dict(root=row['root'],degree=row['degree'],k0=row['fanout'][0],k1=row['fanout'][1],law=row['law'],q=row['q'],conditional_delta=ci['mean'],ci_low=ci['ci'][0],ci_high=ci['ci'][1],native_delta=nv['mean'],native_ci_low=nv['ci'][0],native_ci_high=nv['ci'][1],singleton_failure_probability=m['simulator_singleton'],native_single_q95=row['tails']['native_singleton']['q95'],native_merged_q95=row['tails']['native_merged']['q95']))
    print('SERVICE',[(p['fanout'],p['law'],p['metrics'][NAMES[1]]['conditional_shift']['mean'],p['practical_band']) for p in panels],flush=True)
    print('NATIVE_COMPATIBILITY',max(abs(r['z']) for r in validations),sum(r['holm_p']<.05 for r in validations),flush=True)

def efficiency_analysis():
    rows=read('timing_blocks.json');panels=[];methods=['conditional','skip','rejection'];all_ratios=[]
    for fan in ([8,2],[2,8]):
      for law in ('uniform','neighbor_enriched'):
        selected=[r for r in rows if list(r['fanout'])==fan and r['law']==law]
        result=dict(fanout=fan,law=law,methods={});values={};times={}
        for method in methods:
            picked=[r for r in selected if r['method']==method];assert len(picked)==80
            estimates=[];elapsed=[]
            for block in range(20):
                group=[r for r in picked if r['block']==block];assert len(group)==4
                estimates.append(np.mean([r['estimate'] for r in group],axis=0));elapsed.append(sum(r['elapsed_seconds'] for r in group))
            v=np.asarray(estimates);t=np.asarray(elapsed);values[method]=v;times[method]=t
            result['methods'][method]=dict(panel_mean_seconds=float(t.mean()),per_root_mean_seconds=float(np.mean([r['elapsed_seconds'] for r in picked])),per_root_min_seconds=min(r['elapsed_seconds'] for r in picked),per_root_max_seconds=max(r['elapsed_seconds'] for r in picked),mean_proposals=float(np.mean([r['proposals'] for r in picked])),mean_evaluated=float(np.mean([r['evaluated'] for r in picked])),event_generation_fraction=sum(r['event_seconds'] for r in picked)/sum(r['elapsed_seconds'] for r in picked),neural_fraction=sum(r['neural_seconds'] for r in picked)/sum(r['elapsed_seconds'] for r in picked),variance_time=(v.var(0,ddof=1)*t.mean()).tolist(),estimates=[interval(v[:,mi]) for mi in range(4)])
        comparisons=[]
        for other in ['skip','rejection']:
            rng=np.random.default_rng([2026112405,fan[0],int(law=='uniform'),methods.index(other)])
            ratio=(values[other][:,0].var(ddof=1)*times[other].mean())/(values['conditional'][:,0].var(ddof=1)*times['conditional'].mean())
            boots=[]
            for _ in range(2000):
                ix=rng.integers(0,20,20)
                denom=values['conditional'][ix,0].var(ddof=1)*times['conditional'][ix].mean()
                if denom:boots.append(values[other][ix,0].var(ddof=1)*times[other][ix].mean()/denom)
            comparisons.append(dict(other=other,variance_time_over_conditional=float(ratio),paired_block_bootstrap_ci95=np.quantile(boots,[.025,.975]).tolist(),time_over_conditional=float(times[other].mean()/times['conditional'].mean())))
            all_ratios.append(ratio)
        result['comparisons']=comparisons;panels.append(result)
    dump('efficiency_summary.json',dict(blocks=len(rows),panel_count=4,calibration_target_seconds=.1,variance_metric=NAMES[0],comparison_scope='20 independent block estimates; bootstrap intervals descriptive for this host and fixed roots',panels=panels))
    print('EFFICIENCY',[(p['fanout'],p['law'],p['comparisons']) for p in panels],flush=True)

if __name__=='__main__':
    service_analysis();efficiency_analysis()
