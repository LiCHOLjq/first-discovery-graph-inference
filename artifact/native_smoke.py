"""Bounded native-runtime check; no file I/O or training, 192 tiny samplings."""
import os,sys,json,platform
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
if hasattr(os,'sched_getaffinity'):
    allowed=os.sched_getaffinity(0);os.sched_setaffinity(0,{2 if 2 in allowed else min(allowed)})
import torch,pyg_lib
torch.set_num_threads(1)
torch.set_grad_enabled(False)
ptr=torch.tensor([0,1,3,3,3],dtype=torch.long)
src=torch.tensor([1,2,3],dtype=torch.long)
x=torch.tensor([[0.],[0.],[-1.],[1.]])
def mean(h,s,t):
    out=h.new_zeros(h.shape);out.index_add_(0,t,h[s])
    return out/torch.bincount(t,minlength=len(h)).clamp(min=1).unsqueeze(1)
rows=[]
for name,seeds,disjoint in [('singleton',[0],False),('merged',[0,1],False),('disjoint',[0,1],True)]:
    values=[];torch.manual_seed(4451)
    for _ in range(64):
        s,t,node,_,_,_=pyg_lib.sampler.neighbor_sample(ptr,src,torch.tensor(seeds),[1,2],csc=True,replace=False,directed=True,disjoint=disjoint)
        ids=node[:,1] if disjoint else node
        y=mean(mean(x[ids],s,t).relu(),s,t)[0,0]
        values.append(float(y))
    assert set(values)<={0.,1.}
    if name=='merged':assert set(values)=={0.,1.}
    else:assert set(values)=={0.}
    rows.append({'mode':name,'draws':64,'zeros':values.count(0.),'ones':values.count(1.)})
print(json.dumps({'status':'PASS','torch':torch.__version__,'pyg_lib':pyg_lib.__version__,
                  'python':platform.python_version(),'platform':platform.system(),
                  'affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [],
                  'torch_threads':torch.get_num_threads(),'rows':rows,
                  'scope':'Runtime/API smoke check only; not a fresh full experiment or a distributional significance test.'},indent=2))
