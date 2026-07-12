"""Follow-up #1, end-to-end: the deployable stack on ntm test, per hop, for four
schedule sources — none (no steering), predicted-A, predicted-B, gold (ceiling).

This is where the REAL, whole-schedule predictor errors flow end-to-end, replacing
the earlier per-hop synthetic corruption sweep. terminal(k) is a readout collapse at
profile[k]; k comes from the predicted schedule length (clamped), or the true hop for
the gold/none@goldk references.

Run from rgdb-eval/:  ../.venv/Scripts/python.exe scripts/experiment_ntm_end_to_end.py
"""
from __future__ import annotations
import json
import os
from statistics import mean

from rgdb_embeddings import _rgdb_core as core

from rgdb_eval.metaqa import load_kb, metaqa_kb_path
from rgdb_eval.metrics import hits_at_k, mrr, recall_at_k
from rgdb_eval.ntm_eval import (
    MAX_DEPTH, MIN_INTENSITY, build_graph_and_vocab, load_ntm_rows,
    fit_pooled_predictor, collapse_depth,
)

HOPS = (1, 2, 3)
SOURCES = ("none@predAk", "none@goldk", "predicted-A", "predicted-B", "gold")
OUT_MD = "results/metaqa-ntm-end-to-end.md"
OUT_JSON = "results/metaqa-ntm-end-to-end.json"


def _rank(g, vocab, topic_id, sched, kd):
    per_depth, _ = core.propagate_layered(
        g, vocab, [(topic_id, 1.0)], None,
        max_depth=MAX_DEPTH, min_intensity=MIN_INTENSITY,
        schedule=(sched if sched else None))
    per_map = dict(per_depth)
    per_map.pop(topic_id, None)
    return [n for n, _ in sorted(per_map.items(), key=lambda kv: -kv[1][kd])]


def run_end_to_end(graph, g, vocab, predA, predB, hops=HOPS, limit=None) -> dict:
    out = {"per_hop": {}}
    for hop in hops:
        rows = load_ntm_rows(hop, "test", graph, limit=limit)
        texts = [r["text"] for r in rows]
        schedA = predA.predict_schedules(texts)
        schedB = predB.predict_schedules(texts)
        acc = {s: {"hits1": [], "mrr": [], "recall20": []} for s in SOURCES}
        for row, sa, sb in zip(rows, schedA, schedB):
            gold = set(row["answer_ids"])
            gold_sched = row["gold_sched"]
            plans = {
                "none@predAk": (None, collapse_depth(len(sa))),
                "none@goldk": (None, hop),
                "predicted-A": (sa, collapse_depth(len(sa))),
                "predicted-B": (sb, collapse_depth(len(sb))),
                "gold": (gold_sched, hop),
            }
            for src, (sched, kd) in plans.items():
                ranked = _rank(g, vocab, row["topic_id"], sched, kd)
                acc[src]["hits1"].append(hits_at_k(ranked, gold, 1))
                acc[src]["mrr"].append(mrr(ranked, gold))
                acc[src]["recall20"].append(recall_at_k(ranked, gold, 20))
        out["per_hop"][str(hop)] = {
            s: {"hits1": mean(acc[s]["hits1"]), "mrr": mean(acc[s]["mrr"]),
                "recall20": mean(acc[s]["recall20"]), "n": len(rows)}
            for s in SOURCES
        }
    return out


def main() -> None:
    graph = load_kb(metaqa_kb_path())
    g, vocab, _ = build_graph_and_vocab(graph)
    predA = fit_pooled_predictor(graph, "vanilla")
    predB = fit_pooled_predictor(graph, "ntm")
    res = run_end_to_end(graph, g, vocab, predA, predB, hops=HOPS, limit=None)

    os.makedirs("results", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    lines = ["# Follow-up #1 end-to-end: deployable stack on non-templated (ntm) MetaQA\n"]
    lines.append("Per hop, Hits@1 / MRR / Recall@20 for four schedule sources. `none@predAk` "
                 "= no relation steering, readout depth = regime-A predicted hop count; "
                 "`none@goldk` = no steering at the true depth (reference); `predicted-A/B` "
                 "= the two predictor regimes; `gold` = oracle schedule ceiling. Real "
                 "predictor errors flow end-to-end (whole-schedule, not per-hop synthetic).\n")
    for hop in HOPS:
        cell = res["per_hop"][str(hop)]
        lines.append(f"\n## {hop}-hop (n={cell['gold']['n']})\n")
        lines.append("| source | Hits@1 | MRR | Recall@20 |")
        lines.append("|---|---:|---:|---:|")
        for s in SOURCES:
            c = cell[s]
            lines.append(f"| {s} | {c['hits1']:.4f} | {c['mrr']:.4f} | {c['recall20']:.4f} |")
    lines.append("\nRead the `predicted-A` row as the realistic deployment number and the "
                 "gap to `gold` as the cost of predictor error on real phrasing.\n")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
