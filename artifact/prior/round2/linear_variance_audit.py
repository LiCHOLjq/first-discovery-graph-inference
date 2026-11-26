"""Independent exact audit of batch-dependent two-layer mean aggregation.

Standard library only. Does not import or read native_study or its outputs.
All probabilities and moments are fractions. No Monte Carlo is used.
"""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time


def count(fanout, degree):
    return degree if fanout == -1 else min(fanout, degree)


def mean(values):
    values = list(values)
    return sum(values, Q(0)) / len(values) if values else Q(0)


def pmf_moments(pmf):
    assert sum(pmf.values(), Q(0)) == 1
    mu = sum((value * probability for value, probability in pmf.items()), Q(0))
    variance = sum(((value - mu) ** 2 * probability for value, probability in pmf.items()), Q(0))
    return mu, variance


def enumerate_two_layers(graph, features, root, seeds, fanouts):
    """Enumerate root subsets, then the Cartesian product of child subsets.

    This branch computes conditional moments directly from enumerated values;
    it does not use finite-population variance or the proposed formula.
    """
    root_choices = list(combinations(graph[root], count(fanouts[0], len(graph[root]))))
    root_probability = Q(1, len(root_choices))
    pmf = defaultdict(Q)
    conditional_means = []
    within = Q(0)
    enumerated_outcomes = 0
    for chosen_children in root_choices:
        child_choices = []
        for child in chosen_children:
            m = count(fanouts[0] if child in seeds else fanouts[1], len(graph[child]))
            child_choices.append(list(combinations(graph[child], m)))
        conditional_pmf = defaultdict(Q)
        conditional_probability = Q(1)
        for choices in child_choices:
            conditional_probability /= len(choices)
        for chosen_grandchildren in product(*child_choices):
            child_values = [mean(features[node] for node in subset) for subset in chosen_grandchildren]
            value = mean(child_values)
            conditional_pmf[value] += conditional_probability
            pmf[value] += root_probability * conditional_probability
            enumerated_outcomes += 1
        conditional_mu, conditional_var = pmf_moments(conditional_pmf)
        conditional_means.append(conditional_mu)
        within += root_probability * conditional_var
    mu, variance = pmf_moments(pmf)
    between = mean((value - mean(conditional_means)) ** 2 for value in conditional_means)
    assert variance == between + within
    return {'mean': mu, 'variance': variance, 'between': between, 'within': within,
            'outcomes': enumerated_outcomes, 'pmf': dict(sorted(pmf.items()))}


def analytic_formula(graph, features, root, seeds, fanouts):
    """A separate analytic path from graph feature populations only."""
    children = graph[root]
    d = len(children)
    s = count(fanouts[0], d)
    child_means = {}
    contributions = {}
    for child in children:
        values = [features[node] for node in graph[child]]
        du = len(values)
        mu = sum(values, Q(0)) / du
        child_means[child] = mu
        population_variance = sum(((value - mu) ** 2 for value in values), Q(0)) / (du - 1) if du > 1 else Q(0)
        m = count(fanouts[0] if child in seeds else fanouts[1], du)
        contributions[child] = (Q(1, m) - Q(1, du)) * population_variance / (s * d)
    mu = sum(child_means.values(), Q(0)) / d
    population_variance_of_means = sum(((value - mu) ** 2 for value in child_means.values()), Q(0)) / (d - 1) if d > 1 else Q(0)
    between = (Q(1, s) - Q(1, d)) * population_variance_of_means
    within = sum(contributions.values(), Q(0))
    delta_terms = {}
    for child in children:
        if child not in seeds:
            continue
        values = [features[node] for node in graph[child]]
        du = len(values)
        mu_child = sum(values, Q(0)) / du
        population_variance = sum(((value - mu_child) ** 2 for value in values), Q(0)) / (du - 1) if du > 1 else Q(0)
        early, late = count(fanouts[0], du), count(fanouts[1], du)
        delta_terms[child] = (Q(1, early) - Q(1, late)) * population_variance / (s * d)
    return {'mean': mu, 'variance': between + within, 'between': between, 'within': within,
            'within_contributions': contributions, 'delta_terms': delta_terms,
            'variance_delta': sum(delta_terms.values(), Q(0))}


def powerset(items):
    for size in range(len(items) + 1):
        yield from combinations(items, size)


def formula_audit():
    specifications = [
        ('overlapping_children_mixed_degrees',
         {0: (1, 2, 3), 1: (4, 5, 6), 2: (5, 6, 7, 8), 3: (4,)},
         {0: Q(2), 1: Q(-1), 2: Q(3), 3: Q(4), 4: Q(-7, 3), 5: Q(1, 2), 6: Q(4), 7: Q(-2), 8: Q(5, 3)}),
        ('cycles_and_shared_paths',
         {0: (1, 2, 3, 4), 1: (0, 2, 5), 2: (1, 6), 3: (4, 5, 7, 8), 4: (0, 7)},
         {0: Q(-3), 1: Q(2), 2: Q(1, 3), 3: Q(-5, 2), 4: Q(4), 5: Q(-1), 6: Q(7, 2), 7: Q(0), 8: Q(2, 5)}),
        ('root_degree_one', {0: (1,), 1: (2, 3, 4, 5)},
         {0: Q(0), 1: Q(0), 2: Q(-1), 3: Q(2), 4: Q(5), 5: Q(-3)}),
        ('all_intermediate_degrees_one', {0: (1, 2), 1: (3,), 2: (4,)},
         {0: Q(0), 1: Q(2), 2: Q(-1), 3: Q(8), 4: Q(-2)}),
    ]
    schedules = [(1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (4, 2),
                 (2, 2), (1, 1), (-1, 2), (2, -1), (-1, -1), (5, 2), (2, 5)]
    rows = []
    totals = {'passed_cases': 0, 'enumerated_outcomes': 0, 'negative_delta_cases': 0,
              'positive_delta_cases': 0, 'zero_delta_cases': 0}
    for name, partial_graph, features in specifications:
        graph = {node: partial_graph.get(node, ()) for node in features}
        assert all(node not in neighbors for node, neighbors in graph.items())
        for fanouts in schedules:
            baseline = enumerate_two_layers(graph, features, 0, {0}, fanouts)
            batches = [{0, *subset} for subset in powerset(graph[0])]
            # Additional seed outside the root's first-hop neighborhood.
            far = next(node for node in features if node != 0 and node not in graph[0])
            batches.append({0, far})
            for seeds in batches:
                exact = enumerate_two_layers(graph, features, 0, seeds, fanouts)
                formula = analytic_formula(graph, features, 0, seeds, fanouts)
                differences = {key: exact[key] - formula[key] for key in ('mean', 'variance', 'between', 'within')}
                delta = exact['variance'] - baseline['variance']
                differences['variance_delta'] = delta - formula['variance_delta']
                assert all(value == 0 for value in differences.values()), (name, fanouts, seeds, differences)
                assert exact['mean'] == baseline['mean']
                # Finite/full budgets are ordered as effective counts at each node.
                signs = {((count(fanouts[0], len(graph[u])) > count(fanouts[1], len(graph[u]))) -
                          (count(fanouts[0], len(graph[u])) < count(fanouts[1], len(graph[u]))))
                         for u in graph[0] if u in seeds}
                if signs.issubset({0, 1}):
                    assert delta <= 0
                if signs.issubset({0, -1}):
                    assert delta >= 0
                totals['passed_cases'] += 1
                totals['enumerated_outcomes'] += exact['outcomes']
                totals['negative_delta_cases' if delta < 0 else 'positive_delta_cases' if delta > 0 else 'zero_delta_cases'] += 1
                rows.append({'graph_name': name, 'fanouts': fanouts, 'seeds': sorted(seeds),
                             'root_degree': len(graph[0]), 'intermediate_degrees': {u: len(graph[u]) for u in graph[0]},
                             'exact': exact, 'formula': formula, 'exact_variance_delta': delta,
                             'exact_minus_formula': differences, 'pass': True})
    return totals, rows


def discover(graph, seeds, fanouts, node_subsets):
    """First-discovery BFS for fixed per-node subsets, used only in the iff audit."""
    nodes = list(seeds)
    known = set(nodes)
    edges = set()
    frontier = list(seeds)
    for _ in fanouts:
        next_frontier = []
        for node in frontier:
            for neighbor in node_subsets[node]:
                edges.add((neighbor, node))
                if neighbor not in known:
                    known.add(neighbor)
                    nodes.append(neighbor)
                    next_frontier.append(neighbor)
        frontier = next_frontier
    return nodes, edges


def evaluate(nodes, edges, features, layers, identity_prefix=0, nonlinear=False):
    states = {node: features[node] for node in nodes}
    incoming = {node: [] for node in nodes}
    for source, destination in edges:
        incoming[destination].append(source)
    for layer in range(layers):
        if layer < identity_prefix:
            continue
        updated = {}
        for node in nodes:
            aggregate = mean(states[source] for source in incoming[node])
            updated[node] = max(Q(0), Q(layer + 1, 3) * states[node] + aggregate - Q(1, 7)) if nonlinear else aggregate
        states = updated
    return states


def constant_fanout_audit():
    """All loop-free directed graphs on 3 nodes, all sampled adjacency outcomes.

    Includes directed cycles; the 4-node diamond is also checked explicitly.
    Pathwise comparison under the common per-node subset coupling proves no
    distributional statement by PRNG-seed coincidence.
    """
    arc_list = [(source, destination) for source in range(3) for destination in range(3) if source != destination]
    graphs = []
    for mask in range(1 << len(arc_list)):
        graph = {node: [] for node in range(3)}
        for index, (source, destination) in enumerate(arc_list):
            if mask & (1 << index):
                graph[destination].append(source)
        graphs.append(graph)
    graphs.extend([{0: [1, 2], 1: [3], 2: [3], 3: [0]},
                   {0: [0, 1, 2], 1: [1, 2], 2: [0, 2]}])
    comparisons = 0
    for graph in graphs:
        vertices = sorted(graph)
        features = {node: Q((-1) ** node * (node + 1), 2) for node in vertices}
        for budget in (1, 2, -1):
            choices = [list(combinations(graph[node], count(budget, len(graph[node])))) for node in vertices]
            for selected in product(*choices):
                node_subsets = dict(zip(vertices, selected))
                for layers in (1, 2, 3, 4):
                    fanouts = [budget] * layers
                    for root in vertices:
                        nodes, edges = discover(graph, [root], fanouts, node_subsets)
                        reference = evaluate(nodes, edges, features, layers, nonlinear=True)[root]
                        other_nodes = [node for node in vertices if node != root]
                        for additional in powerset(other_nodes):
                            nodes, edges = discover(graph, [root, *additional], fanouts, node_subsets)
                            observed = evaluate(nodes, edges, features, layers, nonlinear=True)[root]
                            assert observed == reference, (graph, budget, layers, root, additional)
                            comparisons += 1
    return {'graphs': len(graphs), 'all_loop_free_directed_graphs_on_three_nodes': 64,
            'additional_diamond_cycle_and_self_loop_graphs': 2,
            'budgets': [1, 2, -1], 'layer_counts': [1, 2, 3, 4],
            'exact_pathwise_comparisons': comparisons, 'pass': True}


def enumerate_discovery(graph, seeds, fanouts):
    """Exhaustive generic first-discovery sampler, no analytic shortcuts."""
    states = [(tuple(seeds), frozenset(), tuple(seeds), Q(1))]
    for budget in fanouts:
        completed = []
        for nodes, edges, frontier, probability in states:
            working = [(nodes, edges, (), probability)]
            for node in frontier:
                choices = list(combinations(graph[node], count(budget, len(graph[node]))))
                next_working = []
                for current_nodes, current_edges, new_frontier, current_probability in working:
                    for subset in choices:
                        added = tuple(neighbor for neighbor in subset if neighbor not in current_nodes)
                        next_working.append((current_nodes + added,
                                             current_edges | frozenset((neighbor, node) for neighbor in subset),
                                             new_frontier + added, current_probability / len(choices)))
                working = next_working
            completed.extend(working)
        states = completed
    assert sum(state[3] for state in states) == 1
    return states


def necessity_audit():
    schedules = [(1, 2), (2, 1), (2, 2, 1), (3, 1, 3), (2, 2, 2, 1),
                 (1, 1, 3, 1, 1), (-1, 2), (2, -1), (-1, -1, 1)]
    rows = []
    for fanouts in schedules:
        j = next(index for index in range(1, len(fanouts)) if fanouts[index] != fanouts[0])
        finite = [budget for budget in (fanouts[0], fanouts[j]) if budget != -1]
        degree = max(finite) + 1 if -1 in (fanouts[0], fanouts[j]) else max(finite)
        leaves = list(range(j + 1, j + 1 + degree))
        graph = {node: () for node in range(j + 1 + degree)}
        for node in range(j):
            graph[node] = (node + 1,)
        graph[j] = tuple(leaves)
        features = {node: Q(int(node == leaves[0])) for node in graph}
        laws = []
        for seeds in ([0], [0, j]):
            law = defaultdict(Q)
            for nodes, edges, frontier, probability in enumerate_discovery(graph, seeds, fanouts):
                output = evaluate(nodes, edges, features, len(fanouts), identity_prefix=len(fanouts) - j - 1)[0]
                law[output] += probability
            laws.append(dict(sorted(law.items())))
        assert laws[0] != laws[1]
        tv = sum((abs(laws[0].get(value, Q(0)) - laws[1].get(value, Q(0))) for value in laws[0].keys() | laws[1].keys()), Q(0)) / 2
        assert tv == 1
        rows.append({'fanouts': fanouts, 'migration_depth': j, 'leaf_degree': degree,
                     'identity_prefix': len(fanouts) - j - 1, 'singleton_law': laws[0],
                     'augmented_law': laws[1], 'total_variation': tv, 'pass': True})
    return rows


def serializable(value):
    if isinstance(value, Q):
        return str(value)
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(Path(__file__).with_name('linear_variance_audit_results.json')))
    args = parser.parse_args()
    started = time.perf_counter()
    totals, rows = formula_audit()
    invariance = constant_fanout_audit()
    necessity = necessity_audit()
    result = {'status': 'passed', 'arithmetic': 'fractions.Fraction; no Monte Carlo',
              'python': platform.python_version(), 'platform': platform.system(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'formula_summary': totals, 'formula_cases': rows,
              'constant_fanout_audit': invariance, 'nonconstant_counterexamples': necessity,
              'elapsed_seconds': time.perf_counter() - started}
    Path(args.output).write_text(json.dumps(serializable(result), indent=2), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'formula': totals, 'constant_fanout': invariance,
                      'nonconstant_counterexamples': len(necessity),
                      'elapsed_seconds': result['elapsed_seconds'], 'output': args.output}, indent=2))


if __name__ == '__main__':
    main()
