"""Check actual selected fanouts and projected vs direct model evaluation."""
from native_study import *
report=[]
with torch.no_grad():
 for graph in ['cora','citeseer']:
  x,y,ptr,cs,src,dst,adj,meta=dataset(graph)
  model=SAGE(x.shape[1],int(y.max())+1)
  model.load_state_dict(torch.load(OUT/f'{graph}_107_model.pt',weights_only=True));model.eval();p,q=model.projected(x)
  root=json.loads((OUT/f'{graph}_107_confirm_rows.json').read_text())[0]['root']
  for fan in [[2,8],[8,2],[4,4]]:
   for ctx,seeds in [('single',[root]),('near',[root]+adj[root])]:
    torch.manual_seed(221200+root);checks=0;max_error=0.
    for rep in range(128):
     s,t,ids=sample(ptr,cs,seeds,fan,False)
     indegree=torch.bincount(t,minlength=len(ids))
     selected=ids[s[t==0]].tolist()
     for u in selected:
      ix=int((ids==u).nonzero()[0]);expected=min(len(adj[u]),fan[0 if ctx=='near' else 1])
      assert int(indegree[ix])==expected,(graph,root,u,fan,ctx,int(indegree[ix]),expected)
      checks+=1
     error=float((model(x[ids],s,t)-model.from_projected(p,q,ids,s,t)).abs().max())
     max_error=max(error,max_error)
    assert max_error<1e-5,max_error
    report.append({'graph':graph,'root':root,'fanout':fan,'context':ctx,'draws':128,'intermediate_fanout_checks':checks,'maximum_projection_logit_error':max_error})
(OUT/'mechanism_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
