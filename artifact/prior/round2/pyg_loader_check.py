from native_study import *
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv
import torch_geometric
x=torch.tensor([[0.],[0.],[-1.],[1.]])
data=Data(x=x,edge_index=torch.tensor([[1,2,3],[0,1,1]]))
first=SAGEConv(1,1,root_weight=False,bias=False);second=SAGEConv(1,1,root_weight=False,bias=False)
with torch.no_grad():first.lin_l.weight.fill_(1);second.lin_l.weight.fill_(1)
rows=[]
for seeds in [[0],[0,1]]:
 for disjoint in [False,True]:
  loader=NeighborLoader(data,num_neighbors=[1,2],input_nodes=torch.tensor(seeds),batch_size=len(seeds),disjoint=disjoint)
  vals=[];torch.manual_seed(9007)
  with torch.no_grad():
   for _ in range(1024):
    b=next(iter(loader));vals.append(float(second(first(b.x,b.edge_index).relu(),b.edge_index)[0,0]))
  rows.append({'seeds':seeds,'disjoint':disjoint,'draws':len(vals),'mean':float(np.mean(vals)),'ones':vals.count(1.),'zeros':vals.count(0.)})
report={'torch':torch.__version__,'pyg_lib':pyg_lib.__version__,'pyg':torch_geometric.__version__,'rows':rows}
(OUT/'pyg_loader_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
