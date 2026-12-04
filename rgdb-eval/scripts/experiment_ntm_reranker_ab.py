"""Follow-up #1, reranker A/B: on REAL predicted schedules (not synthetic corruption),
does the full offline reranker feature set beat a lean one? Settles the deferred
lean-vs-full pruning on non-templated data (3-hop, where the reranker question is live).

  full: 5 per-depth + log1p(score) + log1p(out_degree) + n_relations-dim (18)
        dominant-relation one-hot + match
  lean: 5 per-depth + log1p(score) + match

The match feature reads the PREDICTED schedule's last relation (never gold) — same
anti-leak rule as the original gate.

Run from rgdb-eval/:  ../.venv/Scripts/python.exe scripts/experiment_ntm_reranker_ab.py
"""
from __future__ import annotations
import json
import os
from statistics import mean

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rgdb_embeddings import _rgdb_core as core

from rgdb_eval.metaqa import load_kb, metaqa_kb_path
from rgdb_eval.metrics import hits_at_k
from rgdb_eval.ntm_eval import (
    MAX_DEPTH, MIN_INTENSITY, build_graph_and_vocab, load_ntm_rows,
    fit_pooled_predictor, collapse_depth, features_full, features_lean, stable_rerank,
)

TOPK = 20
N_TRAIN = 1500
N_TEST = 1500
OUT_MD = "results/metaqa-ntm-reranker-ab.md"
OUT_JSON = "results/metaqa-ntm-reranker-ab.json"


def _candidates(g, vocab, topic_id, sched, kd):
    per_depth, dominant = core.propagate_layered(
        g, vocab, [(topic_id, 1.0)], None,
        max_depth=MAX_DEPTH, min_intensity=MIN_INTENSITY,
        schedule=(sched if sched else None))
    per_map = dict(per_depth)
    per_map.pop(topic_id, None)
    dom = dict(dominant)
    ranked = sorted(per_map.items(), key=lambda kv: -kv[1][kd])[:TOPK]
    return ranked, dom


def _rows_features(rows, scheds, g, vocab, outdeg, n_relations):
    """-> list of (cand_ids, full_feats, lean_feats, gold_set) per question."""
    packed = []
    for row, sched in zip(rows, scheds):
        kd = collapse_depth(len(sched))
        ranked, dom = _candidates(g, vocab, row["topic_id"], sched, kd)
        cand_ids = [c for c, _ in ranked]
        full = [features_full(prof, kd, dom.get(c), int(outdeg[c]), sched, n_relations)
                for c, prof in ranked]
        lean = [features_lean(prof, kd, dom.get(c), sched, n_relations)
                for c, prof in ranked]
        packed.append((cand_ids, full, lean, set(row["answer_ids"])))
    return packed


def _fit(packed, which):
    X, y = [], []
    for cand_ids, full, lean, gold in packed:
        feats = full if which == "full" else lean
        for cid, f in zip(cand_ids, feats):
            X.append(f)
            y.append(1.0 if cid in gold else 0.0)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
        scaler.transform(X), y)
    return scaler, model


def train_reranker_ab(graph, g, vocab, outdeg, pred, n_train=N_TRAIN, n_test=N_TEST) -> dict:
    n_relations = len(graph.relations)
    train_rows = load_ntm_rows(3, "train", graph, limit=n_train)
    test_rows = load_ntm_rows(3, "test", graph, limit=n_test)
    sched_train = pred.predict_schedules([r["text"] for r in train_rows])
    sched_test = pred.predict_schedules([r["text"] for r in test_rows])

    tr = _rows_features(train_rows, sched_train, g, vocab, outdeg, n_relations)
    te = _rows_features(test_rows, sched_test, g, vocab, outdeg, n_relations)

    scaler_f, model_f = _fit(tr, "full")
    scaler_l, model_l = _fit(tr, "lean")

    h_sched, h_full, h_lean = [], [], []
    for cand_ids, full, lean, gold in te:
        if not cand_ids:
            h_sched.append(0.0); h_full.append(0.0); h_lean.append(0.0)
            continue
        h_sched.append(hits_at_k(cand_ids, gold, 1))  # schedule-alone: collapsed-score order
        pf = model_f.predict_proba(scaler_f.transform(np.asarray(full)))[:, 1]
        pl = model_l.predict_proba(scaler_l.transform(np.asarray(lean)))[:, 1]
        h_full.append(hits_at_k(stable_rerank(cand_ids, list(pf)), gold, 1))
        h_lean.append(hits_at_k(stable_rerank(cand_ids, list(pl)), gold, 1))
    return dict(schedule_alone=mean(h_sched), full=mean(h_full), lean=mean(h_lean),
                n=len(te))


def main() -> None:
    graph = load_kb(metaqa_kb_path())
    g, vocab, outdeg = build_graph_and_vocab(graph)
    predA = fit_pooled_predictor(graph, "vanilla")
    predB = fit_pooled_predictor(graph, "ntm")
    resA = train_reranker_ab(graph, g, vocab, outdeg, predA)
    resB = train_reranker_ab(graph, g, vocab, outdeg, predB)
    summary = {"regimeA": resA, "regimeB": resB}

    os.makedirs("results", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = ["# Follow-up #1 reranker A/B: full vs lean on real predicted schedules (ntm 3-hop)\n"]
    lines.append("Offline logistic reranker over the layered output, trained with the "
                 "REAL predicted (imperfect) 3-hop schedule; the match feature reads the "
                 "predicted schedule's last relation, never gold. `full` = per-depth + "
                 "log-score + log-degree + dominant-relation one-hot + match; `lean` = "
                 "per-depth + log-score + match.\n")
    lines.append("| predictor regime | schedule-alone Hits@1 | full Hits@1 | lean Hits@1 |")
    lines.append("|---|---:|---:|---:|")
    for name, r in (("A (train vanilla)", resA), ("B (train ntm)", resB)):
        lines.append(f"| {name} | {r['schedule_alone']:.4f} | {r['full']:.4f} "
                     f"| {r['lean']:.4f} |")
    lines.append(f"\nn = {resA['n']} test questions. Whichever of full/lean wins here, on "
                 "real (structured) predictor error, is the feature set to keep.\n")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
