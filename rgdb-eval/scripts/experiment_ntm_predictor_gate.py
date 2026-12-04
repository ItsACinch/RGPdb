"""Follow-up #1, gate A: does the text->schedule predictor survive NON-TEMPLATED text?

Two regimes, one pooled predictor each (deployment sees no hop label):
  A ("didn't retrain"): fit on VANILLA templates -> predict on NTM test.
  B ("ceiling"):        fit on NTM              -> predict on NTM test.
Reports, per hop: exact-whole-schedule accuracy, first-hop-relation accuracy, and a
per-relation first-hop confusion dump (the error STRUCTURE). The A/B gap says whether
the fix is "retrain on real data" (A low, B high) or "does not transfer" (both low).

HONESTY: ntm keeps entities bracketed (entity linking is free) and stays in MetaQA's
closed relation vocab (9 base / 18 with inverses, 7 exercised by questions); this
isolates schedule prediction, not open-domain difficulty.

Run from rgdb-eval/:  ../.venv/Scripts/python.exe scripts/experiment_ntm_predictor_gate.py
"""
from __future__ import annotations
import json
import os

from rgdb_eval.metaqa import load_kb, metaqa_kb_path
from rgdb_eval.ntm_eval import fit_pooled_predictor, load_ntm_rows

HOPS = (1, 2, 3)
OUT_MD = "results/metaqa-ntm-predictor.md"
OUT_JSON = "results/metaqa-ntm-predictor.json"


def evaluate(pred, rows) -> dict:
    exact = 0
    first = 0
    conf: dict[str, int] = {}
    texts = [r["text"] for r in rows]
    preds = pred.predict_schedules(texts)
    for row, got in zip(rows, preds):
        gold = row["gold_sched"]
        if got == gold:
            exact += 1
        if got and gold and got[0] == gold[0]:
            first += 1
        g0 = gold[0] if gold else -1
        p0 = got[0] if got else -1
        key = f"{g0}->{p0}"
        conf[key] = conf.get(key, 0) + 1
    n = len(rows)
    return dict(n=n, exact=exact / n if n else 0.0, first=first / n if n else 0.0,
                confusion=conf)


def main() -> None:
    graph = load_kb(metaqa_kb_path())
    print(f"graph: {graph.num_nodes} entities, {len(graph.relations)} relations")
    predA = fit_pooled_predictor(graph, "vanilla")
    predB = fit_pooled_predictor(graph, "ntm")

    summary: dict[str, dict] = {"per_hop": {}}
    for hop in HOPS:
        rows = load_ntm_rows(hop, "test", graph)
        a = evaluate(predA, rows)
        b = evaluate(predB, rows)
        summary["per_hop"][str(hop)] = {"A": a, "B": b}
        print(f"{hop}-hop  (n={a['n']})  "
              f"A: exact={a['exact']:.4f} first={a['first']:.4f}   "
              f"B: exact={b['exact']:.4f} first={b['first']:.4f}")

    os.makedirs("results", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = ["# Follow-up #1 gate A: predictor accuracy on non-templated (ntm) MetaQA\n"]
    lines.append("Pooled predictor per regime (no hop label at inference). Regime A trains "
                 "on vanilla templates and predicts on ntm (the 'didn't retrain' deployment "
                 "number); Regime B trains on ntm (the ceiling with in-domain data). "
                 "Entities stay bracketed, so this isolates schedule prediction from real "
                 "phrasing — not open-domain entity linking.\n")
    lines.append("| hop | n | A exact | A first-hop | B exact | B first-hop |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for hop in HOPS:
        s = summary["per_hop"][str(hop)]
        a, b = s["A"], s["B"]
        lines.append(f"| {hop} | {a['n']} | {a['exact']:.4f} | {a['first']:.4f} "
                     f"| {b['exact']:.4f} | {b['first']:.4f} |")
    lines.append("\nExact = whole predicted relation schedule equals gold. "
                 "First-hop = first predicted relation equals gold's. The A→B gap is the "
                 "value of in-domain (non-templated) training data. Per-relation first-hop "
                 "confusion is in the JSON companion.\n")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
