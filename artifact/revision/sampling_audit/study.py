"""Prospectively specified native-law and matched-time sampling audit."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',STUDY_CPU='4')
import argparse,hashlib,itertools,json,math,platform,sys,time
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parents[1]/'prior'/'round2'
AUDIT=HERE.parents[1]/'audit'
sys.path.insert(0,str(AUDIT))
from random_requests import RootEvaluator,draw_ordered,choose
from native_study import dataset,SAGE,torch,sample,mean,csc,pyg_lib
os.sched_setaffinity(0,{4});torch.set_num_threads(1)
torch.set_grad_enabled(False)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(name,value):(HERE/name).write_text(json.dumps(value,indent=2),encoding='utf-8')

def exposure(N,d,h,s,b,law):
    result={}
    for t in range(s+1):
        pt=Fraction(choose(h,t)*choose(d-h,s-t),choose(d,s))
        if not pt:continue
        for j in range(t+1):
            if law=='uniform':
                pj=Fraction(choose(t,j)*choose(N-t,b-j),choose(N,b))
            else:
                pj=Fraction(d-t,d)*Fraction(choose(t,j)*choose(N-1-t,b-1-j),choose(N-1,b-1))
                if t:
                    pj+=Fraction(t,d)*Fraction(choose(t-1,j-1)*choose(N-t,b-j),choose(N-1,b-1))
            if pt*pj:result[t,j]=pt*pj
    assert sum(result.values())==1
    return result

def exact_checks():
    checks=0
    for N in (4,6):
      for d in range(1,min(4,N)+1):
       for h in range(d+1):
        for s in range(1,d+1):
         for b in (1,3):
          for law in ('uniform','neighbor_enriched'):
            counts={};total=0
            for selected in itertools.combinations(range(d),s):
              eligible=set(selected)&set(range(h))
              if law=='uniform':companion_sets=itertools.combinations(range(N),b)
              else:
                companion_sets=(tuple([c])+others for c in range(d) for others in itertools.combinations([u for u in range(N) if u!=c],b-1))
              for co in companion_sets:
                key=len(eligible),len(eligible&set(co));counts[key]=counts.get(key,0)+1;total+=1
            observed={k:Fraction(v,total) for k,v in counts.items()}
            assert observed==exposure(N,d,h,s,b,law),(N,d,h,s,b,law)
            checks+=1
    return checks

class Evaluator(RootEvaluator):
    def __init__(self,adj,root,fans,model,x,full,p,q,law):
        super().__init__(adj,root,fans,model,x,full,p,q)
        self.masses=exposure(len(adj)-1,len(self.neighbors),len(self.good),self.s,31,law)
        self.hit=sum(float(v) for (_,j),v in self.masses.items() if j)
        self.keys=list(self.masses);self.probs=np.array([float(self.masses[k]) for k in self.keys])
        self.positive=np.array([i for i,k in enumerate(self.keys) if k[1]>0])
        self.conditional_probs=self.probs[self.positive]/self.hit
    def metrics(self,probs):
        delta=probs-self.full
        distance=np.max(np.abs(delta),axis=1)
        return np.column_stack(((delta**2).sum(1),distance>.05,probs.argmax(1)!=self.full.argmax(),probs.max(1)>=.8,distance))
    def draw(self,rng,size,method,retain=False):
        event_start=time.perf_counter();proposals=size
        if method=='conditional':states=rng.choice(self.positive,size=size,p=self.conditional_probs)
        elif method=='skip':states=rng.choice(len(self.keys),size=size,p=self.probs)
        elif method=='rejection':
            accepted=[];needed=size;proposals=0
            while needed:
                count=max(32,int(math.ceil(needed/self.hit*1.05)))
                trial=rng.choice(len(self.keys),size=count,p=self.probs);proposals+=count
                yes=trial[np.isin(trial,self.positive)][:needed]
                accepted.extend(yes.tolist());needed-=len(yes)
            states=np.array(accepted,dtype=int)
        else:raise ValueError(method)
        event_seconds=time.perf_counter()-event_start
        diff=np.zeros((size,4));baseline=np.zeros((size,5));changed=np.zeros((size,5))
        selection_seconds=0.;neural_seconds=0.;evaluated=0;exposed=0
        for index,(t,j) in enumerate(self.keys):
            ids=np.flatnonzero(states==index)
            if not len(ids) or (not j and not retain):continue
            start=time.perf_counter()
            selected=np.column_stack((draw_ordered(rng,self.good,t,len(ids)),draw_ordered(rng,self.rest,self.s-t,len(ids))))
            migrate=np.zeros_like(selected,dtype=bool);migrate[:,:j]=True
            selection_seconds+=time.perf_counter()-start
            start=time.perf_counter();pb,pm=self.outputs(selected,migrate,rng)
            vb,vm=self.metrics(pb),self.metrics(pm)
            neural_seconds+=time.perf_counter()-start
            baseline[ids]=vb;changed[ids]=vm;diff[ids]=vm[:,:4]-vb[:,:4]
            if not j:assert np.array_equal(vb,vm)
            evaluated+=len(ids);exposed+=len(ids)*bool(j)
        if method!='skip':diff*=self.hit
        counters=dict(proposals=proposals,evaluated=evaluated,exposed=exposed,event_seconds=event_seconds,selection_seconds=selection_seconds,neural_seconds=neural_seconds)
        return diff,baseline,changed,counters

def companions(rng,adj,root,law):
    n=len(adj)
    if law=='uniform':
        picked=rng.choice(n-1,31,replace=False);picked=picked+(picked>=root)
        return [root]+picked.tolist()
    first=int(rng.choice(adj[root]));pool=np.delete(np.arange(n),sorted((root,first)))
    return [root,first]+rng.choice(pool,30,replace=False).tolist()

def motif():
    ptr,src,_,_=csc(4,[(1,0),(2,1),(3,1)])
    x=torch.tensor([[0.],[0.],[-1.],[1.]])
    rows=[]
    for fan in ([1,2],[2,1],[1,1],[2,2],[-1,-1]):
      for seeds in ([0],[0,1]):
       for disjoint in (False,True):
        torch.manual_seed(2026112404);values=[]
        for _ in range(1024):
            s,t,ids=sample(ptr,src,seeds,fan,disjoint)
            h=mean(x[ids],s,t,len(ids)).relu();values.append(float(mean(h,s,t,len(ids))[0,0]))
        rows.append(dict(fanout=fan,seeds=seeds,disjoint=disjoint,zeros=values.count(0.),ones=values.count(1.),mean=float(np.mean(values))))
    dump('motif.json',dict(draws_per_cell=1024,rows=rows))

def load():
    x,y,ptr,src,s,t,adj,meta=dataset('cora')
    model=SAGE(x.shape[1],int(y.max())+1)
    checkpoint=PRIOR/'results/cora_107_model.pt'
    model.load_state_dict(torch.load(checkpoint,weights_only=True));model.eval()
    p,q=model.projected(x);full=model(x,s,t).softmax(1).numpy().astype(float)
    old=json.loads((PRIOR/'results/cora_107_rows.json').read_text())
    prior=json.loads((AUDIT/'blocks.json').read_text())
    excluded={r['root'] for r in old}|{r['root'] for r in prior if r['graph']=='cora'}
    split=np.random.default_rng(17019);held=[]
    for label in np.unique(y):
        ids=np.flatnonzero(y.numpy()==label);split.shuffle(ids);held.extend(ids[len(ids)//2:].tolist())
    pool=[u for u in held if u not in excluded and 8<=len(adj[u])<=20]
    roots=np.random.default_rng(2026112404).choice(pool,min(12,len(pool)),replace=False).tolist()
    dump('manifest.json',dict(graph=meta,model_sha256=sha(checkpoint),model_seed=107,eligible_pool=len(pool),excluded_roots=sorted(excluded),roots=roots,root_degrees=[len(adj[r]) for r in roots],python=sys.version,torch=torch.__version__,pyg_lib=pyg_lib.__version__,numpy=np.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),code_sha256=sha(__file__),protocol_sha256=sha(HERE/'protocol.md'),prior_evaluator_sha256=sha(AUDIT/'random_requests.py'),prior_model_code_sha256=sha(PRIOR/'native_study.py')))
    return x,y,ptr,src,adj,model,p,q,full,roots

def native_and_simulator():
    checks=exact_checks();dump('exact_checks.json',dict(status='PASS',tables=checks))
    motif()
    x,y,ptr,src,adj,model,p,q,full,roots=load()
    (HERE/'draws').mkdir(exist_ok=True);meta=[]
    for ri,root in enumerate(roots):
      for fi,fans in enumerate(((8,2),(2,8))):
       for li,law in enumerate(('uniform','neighbor_enriched')):
        name=f'r{root}_f{fans[0]}_{fans[1]}_{law}'
        ev=Evaluator(adj,root,fans,model,x,full,p.numpy().astype(float),q.numpy().astype(float),law)
        rng=np.random.default_rng([2026112404,ri,fi,li,1]);native=np.zeros((1024,3,5));started=time.perf_counter()
        for draw in range(1024):
            seeds=companions(rng,adj,root,law)
            seed=80000000+ri*100000+fi*10000+li*2000+draw
            for mode in rng.permutation(3):
                torch.manual_seed(seed)
                sr,dt,ids=sample(ptr,src,[root] if mode==0 else seeds,fans,bool(mode==2))
                probs=model.from_projected(p,q,ids,sr,dt)[0].softmax(0).numpy().astype(float)
                native[draw,mode]=ev.metrics(probs[None,:])[0]
        native_seconds=time.perf_counter()-started
        sim_rng=np.random.default_rng([2026112404,ri,fi,li,2]);ordinary=[];conditional=[];conditional_counts=[]
        for _ in range(64):
            _,bs,ms,_=ev.draw(sim_rng,256,'skip',True);ordinary.append(np.stack((bs,ms),axis=1))
        con_rng=np.random.default_rng([2026112404,ri,fi,li,3])
        for _ in range(128):
            ds,_,_,ct=ev.draw(con_rng,256,'conditional');conditional.append(ds);conditional_counts.append(ct)
        ordinary=np.concatenate(ordinary);conditional=np.concatenate(conditional)
        path=HERE/'draws'/(name+'.npz');np.savez_compressed(path,native=native,ordinary=ordinary,conditional=conditional)
        bound=float(1+np.sum(full[root]**2)-2*np.min(full[root]))
        row=dict(name=name,root=root,degree=len(adj[root]),fanout=fans,law=law,q=ev.hit,mse_bound=ev.hit*bound,native_seconds=native_seconds,native_draws=1024,ordinary_draws=len(ordinary),conditional_draws=len(conditional),path=path.name,sha256=sha(path))
        meta.append(row);dump('cells.json',meta)
        print('CELL',name,'q',round(ev.hit,6),'native_seconds',round(native_seconds,2),flush=True)
    print('NATIVE_SIMULATOR_COMPLETE',len(meta),flush=True)

def estimate(ev,rng,count,method):
    total=np.zeros(4);counters=dict(proposals=0,evaluated=0,exposed=0,event_seconds=0.,selection_seconds=0.,neural_seconds=0.)
    start=time.perf_counter()
    for at in range(0,count,256):
        ds,_,_,ct=ev.draw(rng,min(256,count-at),method)
        total+=ds.sum(0)
        for key in counters:counters[key]+=ct[key]
    return total/count,time.perf_counter()-start,counters

def efficiency():
    x,y,ptr,src,adj,model,p,q,full,roots=load();rows=[];calibrations=[]
    methods=['conditional','skip','rejection']
    for ri,root in enumerate(roots[:4]):
      for fi,fans in enumerate(((8,2),(2,8))):
       for li,law in enumerate(('uniform','neighbor_enriched')):
        ev=Evaluator(adj,root,fans,model,x,full,p.numpy().astype(float),q.numpy().astype(float),law)
        counts={}
        for mi,method in enumerate(methods):
            _,_,_=estimate(ev,np.random.default_rng([421,ri,fi,li,mi]),256,method)
            _,elapsed,_=estimate(ev,np.random.default_rng([422,ri,fi,li,mi]),1024,method)
            count=max(256,int(.1/elapsed*1024)//256*256);counts[method]=count
            calibrations.append(dict(root=root,fanout=fans,law=law,method=method,calibration_seconds=elapsed,fixed_draws=count,target_seconds=.1))
        dump('calibrations.json',calibrations)
        for block in range(20):
            order=np.random.default_rng([423,ri,fi,li,block]).permutation(methods).tolist()
            for method in order:
                mi=methods.index(method);rng=np.random.default_rng([424,ri,fi,li,mi,block])
                value,elapsed,ct=estimate(ev,rng,counts[method],method)
                rows.append(dict(root=root,fanout=fans,law=law,block=block,order=order,method=method,draws=counts[method],estimate=value.tolist(),elapsed_seconds=elapsed,q=ev.hit,**ct))
        dump('timing_blocks.json',rows)
        print('TIMING',root,list(fans),law,counts,flush=True)
    print('TIMING_COMPLETE',len(rows),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['native','efficiency']);args=parser.parse_args()
    if args.phase=='native':native_and_simulator()
    else:efficiency()
