"""Official-backend reproducer; not a sampler reimplementation.

Run in an environment with torch, torch-geometric and pyg-lib.
The author of this file has not executed it; actual runs must record versions.
"""
import argparse
import importlib.metadata
import json
import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repetitions', type=int, default=1024)
    args = parser.parse_args()
    torch.set_num_threads(1)
    graph = Data(
        # Node IDs: root=0, middle=1, negative leaf=2, positive leaf=3.
        edge_index=torch.tensor([[1, 2, 3], [0, 1, 1]], dtype=torch.long),
        x=torch.tensor([[0.0], [0.0], [-1.0], [1.0]]),
    )
    conv1 = SAGEConv(1, 1, root_weight=False, bias=False)
    conv2 = SAGEConv(1, 1, root_weight=False, bias=False)
    with torch.no_grad():
        conv1.lin_l.weight.fill_(1)
        conv2.lin_l.weight.fill_(1)
    conv1.eval()
    conv2.eval()
    records = []
    for fanout in ([1, 2], [1, 1], [-1, -1]):
        for disjoint in (False, True):
            for seeds in ([0], [0, 1]):
                # Distinct streams across configurations; no claim of pathwise equality.
                torch.manual_seed(72641 + len(records))
                loader = NeighborLoader(
                    graph, num_neighbors=fanout,
                    input_nodes=torch.tensor(seeds), batch_size=len(seeds),
                    replace=False, subgraph_type='directional',
                    disjoint=disjoint, shuffle=False, num_workers=0,
                )
                values = []
                middle_degrees = []
                with torch.no_grad():
                    for _ in range(args.repetitions):
                        batch = next(iter(loader))
                        hidden = conv1(batch.x, batch.edge_index).relu()
                        out = conv2(hidden, batch.edge_index)
                        assert int(batch.n_id[0]) == 0
                        values.append(float(out[0, 0]))
                        # Trace only the middle copy in the root's disjoint component.
                        root_component = (batch.batch == 0) if disjoint else torch.ones_like(batch.n_id, dtype=torch.bool)
                        middle = torch.where((batch.n_id == 1) & root_component)[0]
                        middle_degrees.append(int((batch.edge_index[1] == middle[0]).sum()))
                x = torch.tensor(values, dtype=torch.float64)
                records.append({
                    'fanout': fanout, 'disjoint': disjoint, 'seeds': seeds,
                    'n': len(values), 'mean': float(x.mean()),
                    'variance_population': float(x.var(unbiased=False)),
                    'value_counts': {str(v): values.count(v) for v in sorted(set(values))},
                    'middle_degree_counts': {str(v): middle_degrees.count(v) for v in sorted(set(middle_degrees))},
                })
    versions = {}
    for name in ('torch', 'torch-geometric', 'pyg-lib'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not-installed'
    print(json.dumps({'versions': versions, 'records': records}, indent=2))


if __name__ == '__main__':
    main()
