"""Consolidate the three ntm experiment JSON summaries into one report."""
from __future__ import annotations
import json
import os

RESULTS = "results"
PRED_JSON = os.path.join(RESULTS, "metaqa-ntm-predictor.json")
E2E_JSON = os.path.join(RESULTS, "metaqa-ntm-end-to-end.json")
RR_JSON = os.path.join(RESULTS, "metaqa-ntm-reranker-ab.json")
OUT_MD = os.path.join(RESULTS, "metaqa-ntm-nontemplated.md")

FRAMING = (
    "## Scope and honesty framing\n\n"
    "- **Entities stay bracketed** in ntm, so entity linking is free; this measures "
    "schedule prediction from non-templated phrasing, not open-domain retrieval.\n"
    "- The relation vocabulary is a **closed set of 9** base relations (18 with "
    "inverses), of which MetaQA questions exercise 7 — no open-relation prediction.\n"
    "- The real error mode is **whole-schedule** (a wrong predicted qtype flips the "
    "entire relation sequence coherently), which differs from the per-hop uniform "
    "corruption used in the earlier synthetic robustness sweep.\n"
    "- ntm is a **controlled paraphrase** — an intermediate point between templated "
    "MetaQA and open-domain KGQA, not the latter.\n"
)


def compose_report(pred_json: dict, e2e_json: dict, rr_json: dict) -> str:
    L = ["# Non-templated (ntm) MetaQA evaluation — follow-up #1\n"]
    L.append("Full deployable stack on the MetaQA ntm (paraphrased) split with a real "
             "text->schedule predictor. Regime A trains on vanilla templates (the "
             "'didn't retrain' deployment number); Regime B trains on ntm (the ceiling).\n")

    L.append("## Predictor accuracy (regime A vs B)\n")
    L.append("| hop | A exact | A first-hop | B exact | B first-hop |")
    L.append("|---:|---:|---:|---:|---:|")
    for hop, cell in sorted(pred_json["per_hop"].items()):
        a, b = cell["A"], cell["B"]
        L.append(f"| {hop} | {a['exact']:.4f} | {a['first']:.4f} | "
                 f"{b['exact']:.4f} | {b['first']:.4f} |")

    L.append("\n## End-to-end retrieval quality\n")
    for hop, cell in sorted(e2e_json["per_hop"].items()):
        L.append(f"\n### {hop}-hop\n")
        L.append("| source | Hits@1 | MRR | Recall@20 |")
        L.append("|---|---:|---:|---:|")
        for src in ("none@predAk", "none@goldk", "predicted-A", "predicted-B", "gold"):
            c = cell[src]
            L.append(f"| {src} | {c['hits1']:.4f} | {c['mrr']:.4f} | {c['recall20']:.4f} |")

    L.append("\n## Reranker feature set (full vs lean, real predicted 3-hop schedules)\n")
    L.append("| predictor regime | schedule-alone | full | lean |")
    L.append("|---|---:|---:|---:|")
    for name, key in (("A (train vanilla)", "regimeA"), ("B (train ntm)", "regimeB")):
        r = rr_json[key]
        L.append(f"| {name} | {r['schedule_alone']:.4f} | {r['full']:.4f} | {r['lean']:.4f} |")

    L.append("\n" + FRAMING)
    return "\n".join(L) + "\n"


def main() -> None:
    with open(PRED_JSON, encoding="utf-8") as f:
        pred = json.load(f)
    with open(E2E_JSON, encoding="utf-8") as f:
        e2e = json.load(f)
    with open(RR_JSON, encoding="utf-8") as f:
        rr = json.load(f)
    md = compose_report(pred, e2e, rr)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
