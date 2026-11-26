"""Two-layer random co-request audit, with an integrated exact exposure sampler."""
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'prior'/'round2'
os.environ['STUDY_CPU']='6'
sys.path.insert(0,str(PRIOR))
from native_study import dataset, SAGE, torch

def choose(n,k):
    return math.comb(n,k) if 0<=k<=n else 0

def exposure_table(population,degree,eligible,cap,companions):
    """Joint PMF of eligible first neighbors and exposed first neighbors."""
    denominator=choose(degree,cap)*choose(population,companions)
    masses={}
    for count in range(cap+1):
        root_ways=choose(eligible,count)*choose(degree-eligible,cap-count)
        for hits in range(count+1):
            ways=root_ways*choose(count,hits)*choose(population-count,companions-hits)
            if ways:masses[count,hits]=Fraction(ways,denominator)
    assert sum(masses.values())==1
    return masses

def validate_exposure():
    tests=0
    for n in [4,6,8]:
        for d in range(1,min(4,n)+1):
            for h in range(d+1):
                for s in range(1,d+1):
                    for b in [0,1,3]:
                        tally={}
                        for sup in itertools.combinations(range(d),s):
                            eligible={u for u in sup if u<h}
                            for companions in itertools.combinations(range(n),b):
                                key=(len(eligible),len(eligible.intersection(companions)))
                                tally[key]=tally.get(key,0)+1
                        total=sum(tally.values())
                        assert {k:Fraction(v,total) for k,v in tally.items()}==exposure_table(n,d,h,s,b)
                        tests+=1
    return tests

def draw_ordered(rng,pool,count,num):
    if not count:return np.empty((num,0),dtype=int)
    ranking=rng.random((num,len(pool))).argsort(axis=1)[:,:count]
    return np.asarray(pool)[ranking]

def softmax(logits):
    x=np.exp(logits-logits.max(axis=1,keepdims=True))
    return x/x.sum(axis=1,keepdims=True)

class RootEvaluator:
    def __init__(self,adj,root,fans,model,x,full,p,q):
        self.adj=adj
        self.root=root
        self.neighbors=np.array(adj[root],dtype=int)
        self.fans=fans
        self.s=min(fans[0],len(self.neighbors))
        self.full=full[root]
        self.p,self.q=p,q
        self.model,self.x=model,x
        self.Ws=model.self2.weight.detach().numpy().T.astype(float)
        self.Wn=model.neigh2.weight.detach().numpy().T.astype(float)
        self.bias=model.self2.bias.detach().numpy().astype(float)
        mask=np.array([min(len(adj[u]),fans[0])!=min(len(adj[u]),fans[1]) for u in self.neighbors])
        self.good,self.rest=self.neighbors[mask],self.neighbors[~mask]
        self.masses=exposure_table(len(adj)-1,len(mask),sum(map(int,mask)),self.s,31)
        self.hit=sum(float(v) for (_,j),v in self.masses.items() if j)

    def outputs(self,selected,exposed,rng,verify=False):
        # Each row is a distinct random experiment. Distinct destinations use
        # independent orders, and both compared runs use their nested prefixes.
        h0=np.maximum(0,self.p[self.root]+self.q[selected].mean(axis=1))
        hidden=np.empty((*selected.shape,h0.shape[1]))
        joint=np.empty_like(hidden)
        records={False:[],True:[]}
        for u in self.neighbors:
            rr,cc=np.where(selected==u)
            if not len(rr):continue
            children=np.array(self.adj[u])
            m=min(len(children),self.fans[1])
            k=min(len(children),self.fans[0])
            ids=draw_ordered(rng,children,max(m,k),len(rr))
            base=np.maximum(0,self.p[u]+self.q[ids[:,:m]].mean(axis=1))
            hidden[rr,cc]=base
            adjust=exposed[rr,cc]
            joint[rr,cc]=base
            if adjust.any():
                joint[rr[adjust],cc[adjust]]=np.maximum(0,self.p[u]+self.q[ids[adjust,:k]].mean(axis=1))
            if verify:
                assert len(selected)==1
                for flag in [False,True]:
                    cnt=k if flag and adjust[0] else m
                    records[flag].extend((int(v),int(u)) for v in ids[0,:cnt])
        base_logits=h0@self.Ws+self.bias+hidden.mean(axis=1)@self.Wn
        joint_logits=h0@self.Ws+self.bias+joint.mean(axis=1)@self.Wn
        if verify:
            errors=[]
            for flag,logits in [(False,base_logits),(True,joint_logits)]:
                edges=records[flag]+[(int(u),self.root) for u in selected[0]]
                nodes=sorted({v for pair in edges for v in pair})
                local={u:i for i,u in enumerate(nodes)}
                s,t=zip(*[(local[u],local[v]) for u,v in edges])
                with torch.no_grad():
                    direct=self.model(self.x[nodes],torch.tensor(s),torch.tensor(t))[local[self.root]].numpy()
                errors.append(float(np.max(np.abs(logits[0]-direct))))
            assert max(errors)<1e-4,errors
            return max(errors)
        return softmax(base_logits),softmax(joint_logits)

    def difference(self,rng,size,conditional):
        diff=np.zeros(size)
        if self.hit==0:return diff
        table=[(key,float(v)) for key,v in self.masses.items() if not conditional or key[1]>0]
        probs=np.array([v for _,v in table])
        states=rng.choice(len(table),size=size,p=probs/probs.sum())
        for idx,((t,j),_) in enumerate(table):
            if not j:continue
            ids=np.flatnonzero(states==idx)
            if len(ids)==0:continue
            selected=np.column_stack((draw_ordered(rng,self.good,t,len(ids)),draw_ordered(rng,self.rest,self.s-t,len(ids))))
            migrate=np.zeros_like(selected,dtype=bool)
            migrate[:,:j]=True
            base,changed=self.outputs(selected,migrate,rng)
            diff[ids]=((changed-self.full)**2).sum(1)-((base-self.full)**2).sum(1)
        return diff*self.hit if conditional else diff

def interval(block):
    avg=float(np.mean(block));se=float(np.std(block,ddof=1)/np.sqrt(len(block)))
    margin=student_t.ppf(.975,len(block)-1)*se
    return {'mean':avg,'se':se,'ci95':[avg-margin,avg+margin],'p':float(2*student_t.sf(abs(avg/se),len(block)-1)) if se else float(avg==0)}

def run():
    rows=[];checks=validate_exposure();errors=[]
    for graph_idx,name in enumerate(['cora','citeseer']):
        x,y,ptr,src,s,t,adj,meta=dataset(name)
        old=json.loads((PRIOR/'results'/f'{name}_107_rows.json').read_text())
        excluded={v['root'] for v in old}
        split=np.random.default_rng(17019);held=[]
        for label in np.unique(y):
            ind=np.flatnonzero(y.numpy()==label)
            split.shuffle(ind);held.extend(ind[len(ind)//2:].tolist())
        pool=[u for u in held if u not in excluded and 8<=len(adj[u])<=20]
        np.random.default_rng(73219).shuffle(pool)
        for model_seed in [107,211]:
            model=SAGE(x.shape[1],int(y.max())+1)
            model.load_state_dict(torch.load(PRIOR/'results'/f'{name}_{model_seed}_model.pt',weights_only=True))
            model.eval()
            with torch.no_grad():
                p,q=[a.numpy().astype(float) for a in model.projected(x)]
                full=model(x,s,t).softmax(1).numpy().astype(float)
            for fidx,fans in enumerate([(8,2),(2,8)]):
                for ri,root in enumerate(pool[:16]):
                    ev=RootEvaluator(adj,root,fans,model,x,full,p,q)
                    init=[73219,graph_idx,model_seed,fidx,ri]
                    ref_rng=np.random.default_rng(init+[3])
                    selected=draw_ordered(ref_rng,ev.neighbors,ev.s,2048)
                    empty=np.zeros_like(selected,dtype=bool)
                    base,_=ev.outputs(selected,empty,ref_rng)
                    reference=float(np.mean(np.sum((base-full[root])**2,axis=1)))
                    if ri<2:
                        errors.append(ev.outputs(selected[:1],np.ones_like(selected[:1],dtype=bool),ref_rng,True))
                        equal=RootEvaluator(adj,root,(4,4),model,x,full,p,q)
                        assert equal.hit==0
                        sb,sm=equal.outputs(selected[:1,:min(4,ev.s)],np.ones_like(selected[:1,:min(4,ev.s)],dtype=bool),ref_rng)
                        assert np.array_equal(sb,sm)
                    row={'graph':name,'root':root,'model_seed':model_seed,'fanout':fans,'exposure':ev.hit,'singleton_mse':reference}
                    for mode in [bool(ri%2),not bool(ri%2)]:
                        rng=np.random.default_rng(init+[int(mode)])
                        started=time.perf_counter()
                        draws=np.concatenate([ev.difference(rng,1024,mode) for _ in range(8)])
                        tag='conditional' if mode else 'coupled_skip'
                        row[tag+'_seconds']=time.perf_counter()-started
                        row[tag]=draws.reshape(64,128).mean(axis=1).tolist()
                    rows.append(row)
            print(name,model_seed,'complete',flush=True)
    groups=[]
    for name in ['cora','citeseer']:
        for fan in [(8,2),(2,8)]:
            panel=[r for r in rows if r['graph']==name and r['fanout']==fan]
            c=np.mean([r['conditional'] for r in panel],axis=0)
            a=np.mean([r['coupled_skip'] for r in panel],axis=0)
            ct=sum(r['conditional_seconds'] for r in panel)
            at=sum(r['coupled_skip_seconds'] for r in panel)
            vratio=float(np.var(a,ddof=1)/np.var(c,ddof=1))
            groups.append({'graph':name,'fanout':fan,'cells':len(panel),'exposure_mean':np.mean([r['exposure'] for r in panel]),'singleton_mse':np.mean([r['singleton_mse'] for r in panel]),'conditional':interval(c),'coupled_skip':interval(a),'difference_of_estimators':interval(a-c),'replicate_variance_ratio':vratio,'conditional_seconds':ct,'skip_seconds':at,'inverse_variance_time_ratio':vratio*at/ct})
    sort=sorted(groups,key=lambda r:r['conditional']['p'])
    largest=0
    for idx,row in enumerate(sort):
        largest=max(largest,min(1.,row['conditional']['p']*(4-idx)))
        row['holm_p']=largest
    (HERE/'blocks.json').write_text(json.dumps(rows))
    report={'enumerated_exposure_tables':checks,'max_direct_logit_error':max(errors),'direct_graph_pairs':len(errors),'groups':groups}
    (HERE/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':run()
