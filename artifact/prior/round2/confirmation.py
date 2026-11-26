"""New RNG draws, first eight predetermined focal nodes; no outcome-based selection."""
from native_study import *

name=sys.argv[1];seed=int(sys.argv[2]);x,y,ptr,cs,s,t,adj,meta=dataset(name)
model=SAGE(x.shape[1],int(y.max())+1);model.load_state_dict(torch.load(OUT/f'{name}_{seed}_model.pt',weights_only=True));model.eval()
pilot=json.loads((OUT/f'{name}_{seed}_rows.json').read_text());focals=list(dict.fromkeys(z['root'] for z in pilot))[:8]
rng=np.random.default_rng(6607);rows=[];predictions={}
with torch.no_grad():
 p,q=model.projected(x)
 for root in focals:
  for fi,fan in enumerate([[2,8],[8,2],[4,4]]):
   contexts=[]
   for ctx in ['single','near','far','isolated_near']:
    prior=next(z for z in pilot if z['root']==root and z['fanout']==fan and z['context']==ctx);contexts.append((ctx,prior['seeds'],ctx=='isolated_near'))
   contexts.append(('random32',[root]+rng.choice([i for i in range(len(y)) if i!=root],31,replace=False).tolist(),False))
   for ci,(ctx,seeds,disjoint) in enumerate(contexts):
    torch.manual_seed(900000+seed*10000+root*19+fi*7+ci);vals=[];nodes=[];edges=[];start=time.perf_counter()
    for _ in range(1024):
     sr,dt,ids=sample(ptr,cs,seeds,fan,disjoint);prob=model.from_projected(p,q,ids,sr,dt)[0].softmax(0);vals.append(prob.numpy());nodes.append(len(ids));edges.append(len(sr))
    vals=np.array(vals);key=f'{root}_{fi}_{ctx}';predictions[key]=vals
    rows.append({'root':root,'degree':len(adj[root]),'fanout':fan,'context':ctx,'seeds':seeds,'draws':len(vals),'mean':vals.mean(0).tolist(),'var':vals.var(0,ddof=1).tolist(),'mean_nodes':float(np.mean(nodes)),'mean_edges':float(np.mean(edges)),'seconds':time.perf_counter()-start})
  print(name,seed,root,flush=True)
  (OUT/f'{name}_{seed}_confirm_rows.json').write_text(json.dumps(rows));np.savez_compressed(OUT/f'{name}_{seed}_confirm_predictions.npz',**predictions)
