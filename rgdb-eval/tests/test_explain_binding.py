"""Engine.explain (the strongest typed path to each target) and aggregate (weighted member pairs) bindings."""
from rgdb_embeddings import _rgdb_core as core


def test_explain_returns_hops_seed_first():
    adj = [[(1, 0.0, 0)], [(2, 0.0, 1)], []]  # 0 -A-> 1 -B-> 2
    engine = core.Engine(core.build_graph(3, adj), core.uniform_vocab(2))
    paths = engine.explain([(0, 1.0)], [2, 0, 7], max_depth=3)
    assert [(t, s, hops) for t, s, _mass, hops in paths] == [(2, 0, [(0, 1), (1, 2)]), (0, 0, [])]
    assert 0 < paths[0][2] < 1


def test_aggregate_rolls_evidence_up_to_member_pairs():
    # evidence node 2 links members 0 and 1; evidence node 3 links only member 0
    g = core.build_graph(4, [[], [], [(0, 0.0, 0), (1, 0.0, 1)], [(0, 0.0, 0)]])
    assert core.aggregate(g, [0, 1]) == [(0, 1, 1.0, 1)]
    assert core.aggregate(g, [0, 1], via=[0]) == []
    assert core.aggregate(g, [0, 1], node_weights=[1.0, 1.0, 3.0, 1.0]) == [(0, 1, 3.0, 1)]
