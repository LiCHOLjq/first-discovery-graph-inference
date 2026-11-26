import sys,os,json,time,tarfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'deps'))
import numpy as np
import torch
import pyg_lib
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
torch.set_num_threads(1);os.sched_setaffinity(0,{int(os.environ.get('STUDY_CPU','2'))})

def csc(n,edges):
 e=sorted(set(edges),key=lambda z:(z[1],z[0]));src=torch.tensor([u for u,v in e]);dst=torch.tensor([v for u,v in e]);ptr=torch.zeros(n+1,dtype=torch.long);ptr[1:]=torch.bincount(dst,minlength=n).cumsum(0)
 return ptr,src,src,dst

def sample(ptr,src,seeds,fanout,disjoint=False):
 row,col,node,_,_,_=pyg_lib.sampler.neighbor_sample(ptr,src,torch.tensor(seeds),fanout,csc=True,replace=False,directed=True,disjoint=disjoint)
 ids=node[:,1] if disjoint else node
 return row,col,ids

def mean(h,src,dst,n):
 out=h.new_zeros((n,h.shape[1]));out.index_add_(0,dst,h[src]);den=torch.bincount(dst,minlength=n).clamp(min=1).unsqueeze(1)
 return out/den

def toy():
 ptr,cs,_,_=csc(4,[(1,0),(2,1),(3,1)]);x=torch.tensor([[0.],[0.],[-1.],[1.]])
 rows=[]
 for fan in [[1,2],[2,1],[1,1],[2,2],[-1,-1]]:
  for seeds in [[0],[0,1]]:
   for disjoint in [False,True]:
    outputs=[];torch.manual_seed(4451)
    for rep in range(4096):
     s,t,ids=sample(ptr,cs,seeds,fan,disjoint)
     h=mean(x[ids],s,t,len(ids)).relu();v=mean(h,s,t,len(ids))[0,0]
     outputs.append(float(v))
    rows.append({'fanout':fan,'seeds':seeds,'disjoint':disjoint,'n':len(outputs),'ones':outputs.count(1.),'zeros':outputs.count(0.),'mean':float(np.mean(outputs))})
 (OUT/'toy.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2),flush=True)

def dataset(name):
 p=ROOT/'inputs'/(name+'.tgz')
 with tarfile.open(p) as z:
  cf=next(m for m in z.getmembers() if m.name.endswith('.content'));ef=next(m for m in z.getmembers() if m.name.endswith('.cites'))
  content=[s.split() for s in z.extractfile(cf).read().decode().splitlines() if s.strip()];index={r[0]:i for i,r in enumerate(content)};labels={s:i for i,s in enumerate(sorted(set(r[-1] for r in content)))}
  x=torch.tensor([[float(v) for v in r[1:-1]] for r in content]);x=x/x.sum(1,keepdim=True).clamp(min=1)
  y=torch.tensor([labels[r[-1]] for r in content]);edges=[];missing=0
  for line in z.extractfile(ef).read().decode().splitlines():
   u,v=line.split()
   if u not in index or v not in index:missing+=1;continue
   a,b=index[u],index[v]
   if a!=b:edges.extend([(a,b),(b,a)])
 n=len(y);ptr,cs,s,t=csc(n,edges)
 adj=[cs[ptr[i]:ptr[i+1]].tolist() for i in range(n)]
 return x,y,ptr,cs,s,t,adj,{'dataset':name,'nodes':n,'arcs':len(s),'missing_edge_rows':missing,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}

class SAGE(torch.nn.Module):
 def __init__(self,dim,classes):
  super().__init__();self.self1=torch.nn.Linear(dim,32);self.neigh1=torch.nn.Linear(dim,32,bias=False);self.self2=torch.nn.Linear(32,classes);self.neigh2=torch.nn.Linear(32,classes,bias=False)
 def forward(self,x,s,t):
  n=len(x);h=(self.self1(x)+mean(self.neigh1(x),s,t,n)).relu()
  return self.self2(h)+mean(self.neigh2(h),s,t,n)
 def projected(self,x):return self.self1(x),self.neigh1(x)
 def from_projected(self,p,q,ids,s,t):
  h=(p[ids]+mean(q[ids],s,t,len(ids))).relu();return self.self2(h)+mean(self.neigh2(h),s,t,len(ids))

def train_run(name,seed):
 x,y,ptr,cs,s,t,adj,meta=dataset(name);torch.manual_seed(seed);model=SAGE(x.shape[1],int(y.max())+1)
 rng=np.random.default_rng(17019);train=[];test=[]
 for label in np.unique(y):
  inds=np.flatnonzero(y.numpy()==label);rng.shuffle(inds);cut=len(inds)//2;train.extend(inds[:cut]);test.extend(inds[cut:])
 train=torch.tensor(train);test=torch.tensor(test);opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4)
 start=time.perf_counter();losses=[]
 for epoch in range(100):
  opt.zero_grad();pred=model(x,s,t);loss=torch.nn.functional.cross_entropy(pred[train],y[train]);loss.backward();opt.step();losses.append(float(loss.detach()))
 model.eval()
 with torch.no_grad():
  full=model(x,s,t);acc=float((full[test].argmax(1)==y[test]).float().mean());p,q=model.projected(x)
 torch.save(model.state_dict(),OUT/f'{name}_{seed}_model.pt')
 meta.update(seed=seed,test_accuracy=acc,train_s=time.perf_counter()-start,losses=losses)
 (OUT/f'{name}_{seed}_training.json').write_text(json.dumps(meta,indent=2))
 candidates=[i for i in test.tolist() if 8<=len(adj[i])<=20];rng=np.random.default_rng(881);rng.shuffle(candidates);focals=candidates[:16]
 rows=[];all_predictions={}
 with torch.no_grad():
  for root in focals:
   near=[root]+adj[root]
   blocked={root}|set(adj[root])
   for v in adj[root]:blocked.update(adj[v])
   far_pool=[v for v in range(len(y)) if v not in blocked];far=[root]+rng.choice(far_pool,size=len(near)-1,replace=False).tolist()
   for fi,fan in enumerate([[2,8],[8,2],[4,4],[-1,-1]]):
    for ci,(context,seeds,disjoint) in enumerate([('single',[root],False),('near',near,False),('far',far,False),('isolated_near',near,True)]):
     samples=[];counts=[];draws=256 if fan[0]!=-1 else 1
     torch.manual_seed(100000+seed*1000+root*17+fi*7+ci)
     start=time.perf_counter()
     for rep in range(draws):
      sr,dt,ids=sample(ptr,cs,seeds,fan,disjoint);logits=model.from_projected(p,q,ids,sr,dt);prob=logits[0].softmax(0)
      samples.append(prob.numpy());counts.append((len(ids),len(sr)))
     vals=np.array(samples);key=f'{root}_{fi}_{context}';all_predictions[key]=vals
     rows.append({'root':root,'degree':len(adj[root]),'fanout':fan,'context':context,'seeds':seeds,'draws':draws,'mean':vals.mean(0).tolist(),'var':vals.var(0,ddof=1).tolist() if draws>1 else [0.]*vals.shape[1],'full_prob':full[root].softmax(0).tolist(),'label':int(y[root]),'mean_nodes':float(np.mean([c[0] for c in counts])),'mean_edges':float(np.mean([c[1] for c in counts])),'seconds':time.perf_counter()-start})
   print(name,seed,root,flush=True)
   (OUT/f'{name}_{seed}_rows.json').write_text(json.dumps(rows))
   np.savez_compressed(OUT/f'{name}_{seed}_predictions.npz',**all_predictions)
 print('DONE',name,seed,acc,flush=True)

if __name__=='__main__':
 if sys.argv[1]=='toy':toy()
 else:train_run(sys.argv[1],int(sys.argv[2]))
