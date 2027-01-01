"""Engine.explain native binding: the strongest typed path from a seed to each target."""
from rgdb_embeddings import _rgdb_core as core


def test_explain_returns_hops_seed_first():
    adj = [[(1, 0.0, 0)], [(2, 0.0, 1)], []]  # 0 -A-> 1 -B-> 2
    engine = core.Engine(core.build_graph(3, adj), core.uniform_vocab(2))
    paths = engine.explain([(0, 1.0)], [2, 0, 7], max_depth=3)
    assert [(t, s, hops) for t, s, _mass, hops in paths] == [(2, 0, [(0, 1), (1, 2)]), (0, 0, [])]
    assert 0 < paths[0][2] < 1
