import os
import pytest
import numpy as np
from rgdb_eval.metaqa import load_kb, metaqa_kb_path
from rgdb_eval import ntm_eval as N

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".metaqa")
pytestmark = pytest.mark.skipif(not os.path.exists(RAW), reason="raw .metaqa dataset not present")


def test_collapse_depth_clamps():
    assert N.collapse_depth(0) == 1
    assert N.collapse_depth(3) == 3
    assert N.collapse_depth(99) == N.MAX_DEPTH


def test_stable_rerank_is_identity_on_equal_scores():
    assert N.stable_rerank([10, 20, 30], [0.5, 0.5, 0.5]) == [10, 20, 30]
    assert N.stable_rerank([10, 20, 30], [0.1, 0.9, 0.5]) == [20, 30, 10]


def test_feature_widths_and_match_column():
    profile = [0.0, 0.0, 0.0, 1.0, 0.0]
    full = N.features_full(profile, kd=3, dom_rel=2, outdeg_val=4, sched=[5, 6, 2], n_relations=18)
    lean = N.features_lean(profile, kd=3, dom_rel=2, sched=[5, 6, 2], n_relations=18)
    assert len(full) == 5 + 1 + 1 + 18 + 1     # per-depth + log score + log deg + one-hot + match
    assert len(lean) == 5 + 1 + 1              # per-depth + log score + match
    assert full[-1] == 1.0 and lean[-1] == 1.0  # dom_rel == sched[-1] -> match fires
    assert N.features_full(profile, 3, 7, 4, [5, 6, 2], 18)[-1] == 0.0  # dom_rel != sched[-1]


def test_load_ntm_rows_have_gold_schedule():
    graph = load_kb(metaqa_kb_path())
    rows = N.load_ntm_rows(3, "test", graph, limit=20)
    assert rows and all(len(r["gold_sched"]) == 3 for r in rows if r["gold_sched"])
    assert all("text" in r and r["answer_ids"] for r in rows)


def test_pooled_predictor_batch_and_determinism():
    graph = load_kb(metaqa_kb_path())
    p1 = N.fit_pooled_predictor(graph, "vanilla", hops=(3,), cap_per_hop=800, seed=0)
    p2 = N.fit_pooled_predictor(graph, "vanilla", hops=(3,), cap_per_hop=800, seed=0)
    rows = N.load_ntm_rows(3, "test", graph, limit=30)
    texts = [r["text"] for r in rows]
    s1 = p1.predict_schedules(texts)
    s2 = p2.predict_schedules(texts)
    assert s1 == s2                              # deterministic
    assert len(s1) == len(texts)
    assert all(isinstance(s, list) for s in s1)


def test_end_to_end_gold_beats_none_at_3hop():
    from rgdb_eval.end_to_end_ntm import run_end_to_end  # thin import shim, see script
    graph = load_kb(metaqa_kb_path())
    g, vocab, _ = N.build_graph_and_vocab(graph)
    predA = N.fit_pooled_predictor(graph, "vanilla", hops=(3,), cap_per_hop=1200, seed=0)
    predB = N.fit_pooled_predictor(graph, "ntm", hops=(3,), cap_per_hop=1200, seed=0)
    res = run_end_to_end(graph, g, vocab, predA, predB, hops=(3,), limit=150)
    cell = res["per_hop"]["3"]
    for src in ("none@predAk", "none@goldk", "predicted-A", "predicted-B", "gold"):
        assert 0.0 <= cell[src]["hits1"] <= 1.0
    # steering with the gold schedule must beat no steering at the same readout depth
    assert cell["gold"]["hits1"] >= cell["none@goldk"]["hits1"]


def test_reranker_ab_runs_and_reports_finite_hits1():
    from rgdb_eval.reranker_ab_ntm import train_reranker_ab
    graph = load_kb(metaqa_kb_path())
    g, vocab, outdeg = N.build_graph_and_vocab(graph)
    pred = N.fit_pooled_predictor(graph, "vanilla", hops=(3,), cap_per_hop=1200, seed=0)
    res = train_reranker_ab(graph, g, vocab, outdeg, pred, n_train=120, n_test=120)
    for key in ("schedule_alone", "full", "lean"):
        assert 0.0 <= res[key] <= 1.0
