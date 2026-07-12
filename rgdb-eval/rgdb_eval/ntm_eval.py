"""Shared helpers for the non-templated (ntm) MetaQA evaluation (follow-up #1).

No Rust changes: builds on propagate_layered + terminal(k) readout collapse + the
schedule propagation parameter, all of which already exist in the native bindings.
"""
from __future__ import annotations
import math
import os

import numpy as np

from rgdb_embeddings import _rgdb_core as core

from .metaqa import (
    metaqa_qa_path, metaqa_qtype_path, assert_variant_aligned,
    parse_qa_line, qtype_to_relation_sequence,
)
from .schedule_predictor import SchedulePredictor

MAX_DEPTH = 4
MIN_INTENSITY = 1e-4
FLOOR = 0.05


def build_trained_vocab(graph):
    """Relation-similarity matrix from qtype transition co-occurrence over the
    vanilla train qtype files (graph-level signal; regime-independent)."""
    n = len(graph.relations)
    rid = graph.relation_to_id
    counts = np.zeros((n, n), dtype=np.float64)
    for hop in (1, 2, 3):
        p = metaqa_qtype_path(hop, "train")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    ids = [rid[r] for r in qtype_to_relation_sequence(line) if r in rid]
                    for a, b in zip(ids, ids[1:]):
                        counts[a][b] += 1
    M = np.full((n, n), FLOOR, dtype=np.float32)
    for a in range(n):
        mx = counts[a].max()
        if mx > 0:
            M[a] = np.maximum(M[a], (counts[a] / mx).astype(np.float32))
    np.fill_diagonal(M, 1.0)
    return core.vocab_from_matrix(list(graph.relations), M.ravel().tolist())


def build_graph_and_vocab(graph):
    adj: list[list] = [[] for _ in range(graph.num_nodes)]
    for (s, d, r) in graph.edges:
        adj[s].append((d, 0.0, r))
    outdeg = np.array([len(a) for a in adj], dtype=np.int64)
    g = core.build_graph(graph.num_nodes, adj)
    vocab = build_trained_vocab(graph)
    return g, vocab, outdeg


def load_ntm_rows(hop: int, split: str, graph, limit: int | None = None) -> list[dict]:
    """ntm question rows with a fully-resolved gold relation schedule."""
    assert_variant_aligned(hop, split)
    qa = metaqa_qa_path(hop, "ntm", split)
    qt = metaqa_qtype_path(hop, split)
    rows: list[dict] = []
    with open(qa, encoding="utf-8") as fq, open(qt, encoding="utf-8") as ft:
        for qline, tline in zip(fq, ft):
            if not qline.strip():
                continue
            topic, answers = parse_qa_line(qline)
            if topic not in graph.name_to_id:
                continue
            answer_ids = [graph.name_to_id[a] for a in answers if a in graph.name_to_id]
            if not answer_ids:
                continue
            seq = qtype_to_relation_sequence(tline)
            gold = [graph.relation_to_id[r] for r in seq if r in graph.relation_to_id]
            rows.append(dict(
                text=qline.split("\t")[0],
                topic_id=graph.name_to_id[topic],
                answer_ids=answer_ids,
                gold_sched=gold,
                gold_qtype=tline.strip(),
                hop=hop,
            ))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def fit_pooled_predictor(graph, train_variant: str, hops=(1, 2, 3),
                         cap_per_hop: int = 20000, seed: int = 0) -> SchedulePredictor:
    """Fit ONE predictor over all hops (deployment sees no hop label). train_variant
    'vanilla' == regime A (train on templates); 'ntm' == regime B (train on ntm)."""
    rng = np.random.default_rng(seed)
    qs: list[str] = []
    ys: list[str] = []
    for hop in hops:
        qa = metaqa_qa_path(hop, train_variant, "train")
        qt = metaqa_qtype_path(hop, "train")
        with open(qa, encoding="utf-8") as fq, open(qt, encoding="utf-8") as ft:
            pairs = [(ql.split("\t")[0], tl.strip()) for ql, tl in zip(fq, ft) if ql.strip()]
        if cap_per_hop and len(pairs) > cap_per_hop:
            idx = rng.choice(len(pairs), size=cap_per_hop, replace=False)
            pairs = [pairs[i] for i in idx]
        qs.extend(p[0] for p in pairs)
        ys.extend(p[1] for p in pairs)
    return SchedulePredictor(graph.relation_to_id).fit(qs, ys)


def collapse_depth(k) -> int:
    return max(1, min(int(k), MAX_DEPTH))


def stable_rerank(cand_ids: list[int], scores: list[float]) -> list[int]:
    """Order candidates by descending score with stable ties (equal scores keep the
    input order — so a constant score is the identity)."""
    return [c for c, _ in sorted(zip(cand_ids, scores), key=lambda t: -t[1])]


def features_full(profile, kd, dom_rel, outdeg_val, sched, n_relations) -> list[float]:
    score = profile[kd]
    feats = list(profile)
    feats.append(math.log1p(max(score, 0.0)))
    feats.append(math.log1p(outdeg_val))
    onehot = [0.0] * n_relations
    if dom_rel is not None and 0 <= dom_rel < n_relations:
        onehot[dom_rel] = 1.0
    feats.extend(onehot)
    feats.append(1.0 if (dom_rel is not None and sched and dom_rel == sched[-1]) else 0.0)
    return feats


def features_lean(profile, kd, dom_rel, sched, n_relations) -> list[float]:
    score = profile[kd]
    feats = list(profile)
    feats.append(math.log1p(max(score, 0.0)))
    feats.append(1.0 if (dom_rel is not None and sched and dom_rel == sched[-1]) else 0.0)
    return feats
