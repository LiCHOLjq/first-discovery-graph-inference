"""External graph validation with target-stratified uncertainty."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import t as student_t
from random_requests import RootEvaluator,draw_ordered,SAGE,torch

HERE=Path(__file__).resolve().parent
def matrix(archive,prefix):
    return csr_matrix((archive[prefix+'_data'],archive[prefix+'_indices'],archive[prefix+'_indptr']),shape=tuple(archive[prefix+'_shape']))

def main():
    path=HERE/'amazon_verified.npz'
    archive=np.load(path,allow_pickle=False)
    graph=matrix(archive,'adj')
    graph=graph.maximum(graph.T).tocsr()
    graph.setdiag(0);graph.eliminate_zeros();graph.sort_indices()
    adj=[graph.indices[graph.indptr[i]:graph.indptr[i+1]] for i in range(graph.shape[0])]
    features=matrix(archive,'attr').toarray().astype('float32')
    x=torch.from_numpy(features);x=x/x.sum(1,keepdim=True).clamp(min=1)
    y=torch.from_numpy(archive['labels'].astype('int64'))
    coo=graph.tocoo()
    source=torch.from_numpy(coo.col.astype('int64'));dest=torch.from_numpy(coo.row.astype('int64'))
    split=np.random.default_rng(17019);train=[];test=[]
    for label in np.unique(y):
        ind=np.flatnonzero(y.numpy()==label);split.shuffle(ind)
        train.extend(ind[:len(ind)//2].tolist());test.extend(ind[len(ind)//2:].tolist())
    degree=np.diff(graph.indptr)
    strata=[[],[],[]]
    for u in test:strata[int(degree[u]>=8)+int(degree[u]>20)].append(u)
    ids_rng=np.random.default_rng(73221)
    selected=[ids_rng.choice(pool,min(24,len(pool)),replace=False).tolist() for pool in strata]
    rows=[];acc={}
    for seed in [107,211]:
        torch.manual_seed(seed);model=SAGE(x.shape[1],int(y.max())+1)
        opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4)
        for _ in range(100):
            opt.zero_grad();logits=model(x,source,dest)
            loss=torch.nn.functional.cross_entropy(logits[train],y[train]);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            p,q=[a.numpy().astype(float) for a in model.projected(x)]
            full=model(x,source,dest).softmax(1)
            acc[seed]=float((full[test].argmax(1)==y[test]).float().mean())
            full=full.numpy().astype(float)
        torch.save(model.state_dict(),HERE/f'amazon_{seed}.pt')
        for fi,fan in enumerate([(8,2),(2,8)]):
            for stratum,roots in enumerate(selected):
                for root in roots:
                    rng=np.random.default_rng([73221,seed,fi,root])
                    if len(adj[root]):
                        ev=RootEvaluator(adj,root,fan,model,x,full,p,q)
                        blocks=[ev.difference(rng,256,True).mean() for _ in range(8)]
                        sel=draw_ordered(rng,ev.neighbors,ev.s,512)
                        base,_=ev.outputs(sel,np.zeros_like(sel,dtype=bool),rng)
                        mse=float(np.mean(((base-full[root])**2).sum(1)));hit=ev.hit
                    else:blocks=[0.]*8;mse=0.;hit=0.
                    rows.append(dict(seed=seed,fan=list(fan),root=root,degree=int(degree[root]),stratum=stratum,exposure=hit,blocks=blocks,singleton_mse=mse))
        print('frozen model',seed,acc[seed],flush=True)
    summaries=[]
    for fan in [[8,2],[2,8]]:
        avg=0.;mse=0.;parts=[];dfs=[];exposure=0
        for index,roots in enumerate(selected):
            pool_size=len(strata[index]);sample_size=len(roots);weight=pool_size/len(test);fraction=sample_size/pool_size
            means=[];mc=[];baseline=[];hits=[]
            for u in roots:
                records=[r for r in rows if r['fan']==fan and r['root']==u]
                blocks=np.mean([r['blocks'] for r in records],axis=0)
                means.append(np.mean(blocks));mc.append(np.var(blocks,ddof=1)/len(blocks))
                baseline.append(np.mean([r['singleton_mse'] for r in records]))
                hits.append(records[0]['exposure'])
            avg+=weight*np.mean(means);mse+=weight*np.mean(baseline);exposure+=weight*np.mean(hits)
            parts.append(weight**2*((1-fraction)*np.var(means,ddof=1)+fraction*np.mean(mc))/sample_size)
            dfs.append(sample_size-1)
        se=np.sqrt(sum(parts));df=sum(parts)**2/sum(v*v/d for v,d in zip(parts,dfs))
        half=se*student_t.ppf(.975,df)
        summaries.append(dict(fan=fan,delta=avg,singleton_mse=mse,weighted_exposure=exposure,df=df,design_ci95=[avg-half,avg+half],p=float(2*student_t.sf(abs(avg/se),df))))
    prior=0.
    for idx,row in enumerate(sorted(summaries,key=lambda r:r['p'])):
        prior=max(prior,min(1.,(2-idx)*row['p']));row['holm_p']=prior
    output=dict(nodes=len(y),arcs=int(graph.nnz),features=x.shape[1],test=len(test),strata=[len(s) for s in strata],selected=selected,test_accuracy=acc,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),summaries=summaries)
    (HERE/'amazon_blocks.json').write_text(json.dumps(rows))
    (HERE/'amazon_summary.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output))
if __name__=='__main__':main()
