# Non-Templated KGQA Evaluation (Follow-up #1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether RGDB's schedule/reranker query-conditioning survives non-templated text, by evaluating the full deployable stack on the MetaQA **ntm** (paraphrased) split with a real text→schedule predictor.

**Architecture:** Eval-harness only — **no Rust changes**. Every kernel piece already exists on the branch (`propagate_layered`, terminal(k) readout collapse, the `schedule` propagation parameter). We add an ntm-aware loader, a shared eval-helpers module, three experiment scripts (predictor gate, end-to-end, reranker A/B), and a consolidated report. A single pooled `SchedulePredictor` is trained per regime (A = fit on vanilla templates; B = fit on ntm) and evaluated on ntm test.

**Tech Stack:** Python 3.12 (`.venv`), `numpy`/`scipy`/`pandas`, `scikit-learn` (already a dep of `schedule_predictor.py`), and the native `rgdb_embeddings._rgdb_core` bindings.

## Global Constraints

- **No Rust changes** — no edits under `rgdb/`, `rgdb-python/`, `kernels/`, `cuda_wrapper/`. Kernel surface is frozen.
- **Run location:** scripts and tests run from `rgdb-eval/` using `../.venv/Scripts/python.exe`.
- **Native bindings import:** `from rgdb_embeddings import _rgdb_core as core`.
- **Propagation constants (verbatim):** `MAX_DEPTH = 4`, `MIN_INTENSITY = 1e-4`, `FLOOR = 0.05` (trained-vocab off-peak floor).
- **`propagate_layered` call shape (verified):** `core.propagate_layered(g, vocab, [(topic_id, 1.0)], None, max_depth=MAX_DEPTH, min_intensity=MIN_INTENSITY, schedule=<list[int] or None>)` → returns `(per_depth, dominant)` where `per_depth` is `list[(node_id, [d0,d1,d2,d3,d4])]` (length `MAX_DEPTH+1`) and `dominant` is `list[(node_id, relation_id)]`.
- **terminal(k) is a readout collapse:** the score of a node at collapse depth `k` is `profile[k]`; `k` is clamped by `collapse_depth(k) = max(1, min(int(k), MAX_DEPTH))`.
- **Anti-leak rule (non-negotiable):** the reranker match feature and any schedule readout must read the **predicted** schedule's last relation (`sched[-1]`), never the gold schedule. Reading gold leaks the answer's relation type and invalidates the measurement.
- **Determinism:** every model/subsample uses a fixed seed (`numpy.random.default_rng(0)`; `SchedulePredictor`'s `LogisticRegression` is deterministic on fixed data).
- **Headline numbers are full-set:** the end-to-end script evaluates the entire ntm test set per hop (no sampling) for reported numbers; unit tests use small caps.
- **Honesty framing (mandatory in the report):** bracketed entities ⇒ entity linking is free (ntm tests schedule prediction, not open-domain); the relation vocab is a closed set of 9 base relations (18 with inverses), of which MetaQA questions exercise 7; the real error mode is *whole-schedule* (a wrong qtype flips the entire schedule), not the per-hop uniform corruption used previously.

## File Structure

- **Modify** `rgdb-eval/rgdb_eval/metaqa.py` — add path resolvers (`metaqa_kb_path`, `metaqa_qa_path`, `metaqa_qtype_path`), an alignment guard (`assert_variant_aligned`), and a variant-aware convenience loader (`load_ntm_questions`). (Task 1)
- **Modify** `rgdb-eval/rgdb_eval/schedule_predictor.py` — add batch methods `predict_qtypes` / `predict_schedules` (perf: batch the TF-IDF transform). (Task 2)
- **Create** `rgdb-eval/rgdb_eval/ntm_eval.py` — shared eval helpers: constants, `build_trained_vocab`, `build_graph_and_vocab`, `load_ntm_rows`, `fit_pooled_predictor`, `collapse_depth`, `stable_rerank`, `features_full`, `features_lean`. (Task 2)
- **Create** `rgdb-eval/scripts/experiment_ntm_predictor_gate.py` — regime A/B predictor accuracy + confusion (Task 2)
- **Create** `rgdb-eval/scripts/experiment_ntm_end_to_end.py` — four schedule sources, Hits@1/MRR/Recall@20, full-set (Task 3)
- **Create** `rgdb-eval/scripts/experiment_ntm_reranker_ab.py` — offline full-vs-lean reranker on real predicted schedules (Task 4)
- **Create** `rgdb-eval/scripts/report_ntm.py` — consolidate the three JSON summaries into `results/metaqa-ntm-nontemplated.md` (Task 5)
- **Create** tests: `rgdb-eval/tests/test_ntm_loader.py` (Task 1), `rgdb-eval/tests/test_ntm_eval.py` (Tasks 2–4), `rgdb-eval/tests/test_report_ntm.py` (Task 5)

Each experiment script writes both a human-readable `results/metaqa-ntm-<name>.md` and a machine-readable `results/metaqa-ntm-<name>.json`; `report_ntm.py` reads only the JSONs.

---

### Task 1: ntm-aware loader (paths, alignment guard, variant loader)

**Files:**
- Modify: `rgdb-eval/rgdb_eval/metaqa.py`
- Test: `rgdb-eval/tests/test_ntm_loader.py`

**Interfaces:**
- Consumes: existing `load_kb`, `load_questions`, `parse_qa_line`, `query_relation_from_qtype` in `metaqa.py`; `TypedGraph`/`Question` from `dataset.py`.
- Produces:
  - `metaqa_kb_path() -> str`
  - `metaqa_qa_path(hop: int, variant: str, split: str) -> str` (variant ∈ {"ntm","vanilla"}, split ∈ {"train","dev","test"})
  - `metaqa_qtype_path(hop: int, split: str) -> str`
  - `assert_variant_aligned(hop: int, split: str) -> None` (raises `ValueError` on line-count or answer-column mismatch)
  - `load_ntm_questions(hop: int, split: str, graph: TypedGraph, variant: str = "ntm", limit: int | None = None, check_alignment: bool = True) -> list[Question]`

- [ ] **Step 1: Write the failing test**

Create `rgdb-eval/tests/test_ntm_loader.py`:

```python
import os
import pytest
from rgdb_eval.metaqa import (
    load_kb, metaqa_kb_path, metaqa_qa_path, metaqa_qtype_path,
    assert_variant_aligned, load_ntm_questions,
)

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".metaqa")
pytestmark = pytest.mark.skipif(
    not os.path.exists(RAW), reason="raw .metaqa dataset not present")


def test_paths_point_at_raw_ntm_layout():
    p = metaqa_qa_path(3, "ntm", "test")
    assert p.endswith(os.path.join("3-hop", "ntm", "qa_test.txt"))
    assert os.path.exists(p)
    assert os.path.exists(metaqa_qtype_path(3, "test"))
    assert os.path.exists(metaqa_kb_path())


def test_alignment_guard_passes_on_real_data():
    # real ntm/vanilla pairs are aligned; must not raise
    assert_variant_aligned(3, "test")


def test_alignment_guard_raises_on_mismatch(tmp_path, monkeypatch):
    import rgdb_eval.metaqa as m
    ntm = tmp_path / "3-hop" / "ntm"; ntm.mkdir(parents=True)
    van = tmp_path / "3-hop" / "vanilla"; van.mkdir(parents=True)
    (ntm / "qa_test.txt").write_text("q one [A]\tX|Y\n", encoding="utf-8")
    (van / "qa_test.txt").write_text("q one [A]\tX|Z\n", encoding="utf-8")  # answer differs
    monkeypatch.setattr(m, "_RAW_METAQA", str(tmp_path))
    with pytest.raises(ValueError):
        m.assert_variant_aligned(3, "test")


def test_load_ntm_uses_ntm_text_but_vanilla_gold_relation():
    graph = load_kb(metaqa_kb_path())
    ntm_qs = load_ntm_questions(3, "test", graph, variant="ntm", limit=50)
    van_qs = load_ntm_questions(3, "test", graph, variant="vanilla", limit=50,
                                check_alignment=False)
    assert ntm_qs and len(ntm_qs) == len(van_qs)
    # same gold (answers + first-hop relation), possibly different surface text
    assert ntm_qs[0].answer_ids == van_qs[0].answer_ids
    assert ntm_qs[0].relation == van_qs[0].relation
    assert any(n.text != v.text for n, v in zip(ntm_qs, van_qs))  # phrasing differs somewhere
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_loader.py -v`
Expected: FAIL with `ImportError` / `AttributeError` (functions not defined yet).

- [ ] **Step 3: Add the implementation to `metaqa.py`**

Add near the top of `rgdb-eval/rgdb_eval/metaqa.py` (after the existing `import os`, `import re`):

```python
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
_RAW_METAQA = os.path.join(_REPO_ROOT, ".metaqa")
_FLAT_METAQA = os.path.join(_REPO_ROOT, "rgdb-eval", "data", "MetaQA")


def metaqa_kb_path() -> str:
    """Shared MetaQA knowledge base (identical under both layouts)."""
    return os.path.join(_FLAT_METAQA, "kb.txt")


def metaqa_qa_path(hop: int, variant: str, split: str) -> str:
    """Question file in the raw download layout: .metaqa/<hop>-hop/<variant>/qa_<split>.txt."""
    return os.path.join(_RAW_METAQA, f"{hop}-hop", variant, f"qa_{split}.txt")


def metaqa_qtype_path(hop: int, split: str) -> str:
    """Gold qtype labels (vanilla-derived; line-aligned to both variants)."""
    return os.path.join(_FLAT_METAQA, f"qa_{split}_{hop}hop_qtype.txt")


def assert_variant_aligned(hop: int, split: str) -> None:
    """Fail loud if the ntm and vanilla question files for (hop, split) are not
    line-aligned with a byte-identical answer column. A silent misalignment would
    attach the wrong gold label to every ntm question."""
    ntm_p = metaqa_qa_path(hop, "ntm", split)
    van_p = metaqa_qa_path(hop, "vanilla", split)
    with open(ntm_p, encoding="utf-8") as fa, open(van_p, encoding="utf-8") as fb:
        i = 0
        for la, lb in zip(fa, fb):
            aa = la.rstrip("\n").split("\t")
            bb = lb.rstrip("\n").split("\t")
            if len(aa) == 2 and len(bb) == 2 and aa[1] != bb[1]:
                raise ValueError(
                    f"ntm/vanilla answer mismatch at {hop}-hop {split} line {i + 1}")
            i += 1
        extra_a = sum(1 for _ in fa)
        extra_b = sum(1 for _ in fb)
    if extra_a or extra_b:
        raise ValueError(f"ntm/vanilla line-count mismatch at {hop}-hop {split}")


def load_ntm_questions(hop: int, split: str, graph, variant: str = "ntm",
                       limit: int | None = None, check_alignment: bool = True):
    """Load MetaQA questions of a given variant, reusing the line-aligned vanilla
    gold qtype labels. When variant == 'ntm', verifies alignment first (unless
    disabled)."""
    if check_alignment and variant == "ntm":
        assert_variant_aligned(hop, split)
    return load_questions(metaqa_qa_path(hop, variant, split), hop, graph,
                          limit=limit, qtype_path=metaqa_qtype_path(hop, split))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_loader.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add rgdb-eval/rgdb_eval/metaqa.py rgdb-eval/tests/test_ntm_loader.py
git commit -m "feat(eval): ntm-aware MetaQA loader with alignment guard"
```

---

### Task 2: predictor infra + regime A/B accuracy gate

**Files:**
- Modify: `rgdb-eval/rgdb_eval/schedule_predictor.py`
- Create: `rgdb-eval/rgdb_eval/ntm_eval.py`
- Create: `rgdb-eval/scripts/experiment_ntm_predictor_gate.py`
- Test: `rgdb-eval/tests/test_ntm_eval.py`

**Interfaces:**
- Consumes: Task 1's `metaqa_kb_path`, `metaqa_qa_path`, `metaqa_qtype_path`, `assert_variant_aligned`; `load_kb`, `parse_qa_line`, `qtype_to_relation_sequence`; native `core.build_graph`, `core.vocab_from_matrix`, `core.propagate_layered`; `SchedulePredictor`.
- Produces (in `ntm_eval.py`):
  - `MAX_DEPTH = 4`, `MIN_INTENSITY = 1e-4`, `FLOOR = 0.05`
  - `build_trained_vocab(graph) -> core vocab`
  - `build_graph_and_vocab(graph) -> (g, vocab, outdeg: np.ndarray[int64])`
  - `load_ntm_rows(hop, split, graph, limit=None) -> list[dict]` with keys `text, topic_id, answer_ids, gold_sched (list[int]), gold_qtype (str), hop`
  - `fit_pooled_predictor(graph, train_variant, hops=(1,2,3), cap_per_hop=20000, seed=0) -> SchedulePredictor`
  - `collapse_depth(k) -> int`
  - `stable_rerank(cand_ids, scores) -> list[int]`
  - `features_full(profile, kd, dom_rel, outdeg_val, sched, n_relations) -> list[float]`
  - `features_lean(profile, kd, dom_rel, sched, n_relations) -> list[float]`
- Produces (in `schedule_predictor.py`): `SchedulePredictor.predict_qtypes(questions) -> list[str]`, `SchedulePredictor.predict_schedules(questions) -> list[list[int]]`.

- [ ] **Step 1: Write the failing test**

Create `rgdb-eval/tests/test_ntm_eval.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_eval.py -v`
Expected: FAIL (`ModuleNotFoundError: rgdb_eval.ntm_eval` / missing batch methods).

- [ ] **Step 3a: Add batch methods to `schedule_predictor.py`**

Append these methods to the `SchedulePredictor` class in `rgdb-eval/rgdb_eval/schedule_predictor.py`:

```python
    def predict_qtypes(self, questions: list[str]) -> list[str]:
        return list(self.model.predict([_mask(q) for q in questions]))

    def predict_schedules(self, questions: list[str]) -> list[list[int]]:
        out: list[list[int]] = []
        for qt in self.predict_qtypes(questions):
            seq = qtype_to_relation_sequence(qt)
            out.append([self.relation_to_id[r] for r in seq if r in self.relation_to_id])
        return out
```

- [ ] **Step 3b: Create `rgdb-eval/rgdb_eval/ntm_eval.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_eval.py -v`
Expected: PASS (5 passed). (First run builds the graph/vocab; allow ~20s.)

- [ ] **Step 5: Create the predictor gate script `rgdb-eval/scripts/experiment_ntm_predictor_gate.py`**

```python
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
```

- [ ] **Step 6: Smoke-run the gate script briefly** (optional sanity, not a test)

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe scripts/experiment_ntm_predictor_gate.py`
Expected: prints per-hop A/B accuracies and writes the two result files. (Full run trains on ~60k questions per regime; allow a few minutes. If you only want to confirm it runs, interrupt after the first hop line prints.)

- [ ] **Step 7: Commit**

```bash
git add rgdb-eval/rgdb_eval/schedule_predictor.py rgdb-eval/rgdb_eval/ntm_eval.py rgdb-eval/scripts/experiment_ntm_predictor_gate.py rgdb-eval/tests/test_ntm_eval.py
git commit -m "feat(eval): ntm predictor gate (regime A/B accuracy + confusion) + shared helpers"
```

---

### Task 3: end-to-end deployable eval on ntm

**Files:**
- Create: `rgdb-eval/scripts/experiment_ntm_end_to_end.py`
- Test: add to `rgdb-eval/tests/test_ntm_eval.py`

**Interfaces:**
- Consumes: `build_graph_and_vocab`, `load_ntm_rows`, `fit_pooled_predictor`, `collapse_depth`, `MAX_DEPTH`, `MIN_INTENSITY`; `core.propagate_layered`; `hits_at_k`, `mrr`, `recall_at_k`.
- Produces: `run_end_to_end(graph, g, vocab, predA, predB, hops, limit=None) -> dict` (per-hop per-source metrics), and the script's `main()`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_ntm_eval.py`)

```python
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
```

To keep the runnable logic importable by the test without executing `main()`, put
`run_end_to_end` in the script module and expose it via a tiny re-export module
`rgdb-eval/rgdb_eval/end_to_end_ntm.py` (created in Step 3b).

- [ ] **Step 2: Run test to verify it fails**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_eval.py::test_end_to_end_gold_beats_none_at_3hop -v`
Expected: FAIL (`ModuleNotFoundError: rgdb_eval.end_to_end_ntm`).

- [ ] **Step 3a: Create `rgdb-eval/scripts/experiment_ntm_end_to_end.py`**

```python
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
```

- [ ] **Step 3b: Create the import shim `rgdb-eval/rgdb_eval/end_to_end_ntm.py`**

So the test can import `run_end_to_end` without the script's `sys.path` assumptions:

```python
"""Re-export of the end-to-end runner so tests can import it as a module."""
from __future__ import annotations
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "_ntm_e2e_impl",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "experiment_ntm_end_to_end.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

run_end_to_end = _mod.run_end_to_end
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_eval.py::test_end_to_end_gold_beats_none_at_3hop -v`
Expected: PASS. (Fits a small predictor + 150 propagations; allow ~30s.)

- [ ] **Step 5: Commit**

```bash
git add rgdb-eval/scripts/experiment_ntm_end_to_end.py rgdb-eval/rgdb_eval/end_to_end_ntm.py rgdb-eval/tests/test_ntm_eval.py
git commit -m "feat(eval): ntm end-to-end eval across four schedule sources"
```

---

### Task 4: reranker feature-set A/B on real predicted schedules

**Files:**
- Create: `rgdb-eval/scripts/experiment_ntm_reranker_ab.py`
- Test: add to `rgdb-eval/tests/test_ntm_eval.py`

**Interfaces:**
- Consumes: `build_graph_and_vocab`, `load_ntm_rows`, `fit_pooled_predictor`, `collapse_depth`, `features_full`, `features_lean`, `stable_rerank`, `MAX_DEPTH`, `MIN_INTENSITY`; `core.propagate_layered`; `StandardScaler`, `LogisticRegression`; `hits_at_k`.
- Produces: `train_reranker_ab(graph, g, vocab, outdeg, pred, n_train, n_test) -> dict` (Hits@1 for schedule-alone / full / lean at 3-hop) and `main()`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_ntm_eval.py`)

```python
def test_reranker_ab_runs_and_reports_finite_hits1():
    from rgdb_eval.reranker_ab_ntm import train_reranker_ab
    graph = load_kb(metaqa_kb_path())
    g, vocab, outdeg = N.build_graph_and_vocab(graph)
    pred = N.fit_pooled_predictor(graph, "vanilla", hops=(3,), cap_per_hop=1200, seed=0)
    res = train_reranker_ab(graph, g, vocab, outdeg, pred, n_train=120, n_test=120)
    for key in ("schedule_alone", "full", "lean"):
        assert 0.0 <= res[key] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_eval.py::test_reranker_ab_runs_and_reports_finite_hits1 -v`
Expected: FAIL (`ModuleNotFoundError: rgdb_eval.reranker_ab_ntm`).

- [ ] **Step 3a: Create `rgdb-eval/scripts/experiment_ntm_reranker_ab.py`**

```python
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
```

- [ ] **Step 3b: Create the import shim `rgdb-eval/rgdb_eval/reranker_ab_ntm.py`**

```python
"""Re-export of the reranker-A/B runner so tests can import it as a module."""
from __future__ import annotations
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "_ntm_rrab_impl",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "experiment_ntm_reranker_ab.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

train_reranker_ab = _mod.train_reranker_ab
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_ntm_eval.py::test_reranker_ab_runs_and_reports_finite_hits1 -v`
Expected: PASS. (Small predictor + ~240 propagations + two logistic fits; allow ~40s.)

- [ ] **Step 5: Commit**

```bash
git add rgdb-eval/scripts/experiment_ntm_reranker_ab.py rgdb-eval/rgdb_eval/reranker_ab_ntm.py rgdb-eval/tests/test_ntm_eval.py
git commit -m "feat(eval): ntm reranker full-vs-lean A/B on real predicted schedules"
```

---

### Task 5: consolidated report

**Files:**
- Create: `rgdb-eval/scripts/report_ntm.py`
- Test: `rgdb-eval/tests/test_report_ntm.py`

**Interfaces:**
- Consumes: the three JSON summaries (`results/metaqa-ntm-{predictor,end-to-end,reranker-ab}.json`).
- Produces: `compose_report(pred_json, e2e_json, rr_json) -> str` and `main()` writing `results/metaqa-ntm-nontemplated.md`.

- [ ] **Step 1: Write the failing test**

Create `rgdb-eval/tests/test_report_ntm.py`:

```python
from rgdb_eval.report_ntm import compose_report

PRED = {"per_hop": {"3": {"A": {"n": 100, "exact": 0.5, "first": 0.7, "confusion": {}},
                          "B": {"n": 100, "exact": 0.9, "first": 0.95, "confusion": {}}}}}
E2E = {"per_hop": {"3": {
    "none@predAk": {"hits1": 0.02, "mrr": 0.03, "recall20": 0.4, "n": 100},
    "none@goldk": {"hits1": 0.02, "mrr": 0.03, "recall20": 0.5, "n": 100},
    "predicted-A": {"hits1": 0.5, "mrr": 0.55, "recall20": 0.8, "n": 100},
    "predicted-B": {"hits1": 0.7, "mrr": 0.75, "recall20": 0.9, "n": 100},
    "gold": {"hits1": 0.77, "mrr": 0.8, "recall20": 0.92, "n": 100}}}}
RR = {"regimeA": {"schedule_alone": 0.5, "full": 0.55, "lean": 0.56, "n": 100},
      "regimeB": {"schedule_alone": 0.7, "full": 0.72, "lean": 0.73, "n": 100}}


def test_compose_report_has_sections_and_framing():
    md = compose_report(PRED, E2E, RR)
    assert "# " in md
    assert "predicted-A" in md and "gold" in md
    # mandatory honesty framing
    assert "bracket" in md.lower()
    assert "closed" in md.lower() and "relation" in md.lower()
    assert "whole-schedule" in md.lower()
    # numbers surfaced
    assert "0.5" in md and "0.77" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_report_ntm.py -v`
Expected: FAIL (`ModuleNotFoundError: rgdb_eval.report_ntm`).

- [ ] **Step 3: Create `rgdb-eval/rgdb_eval/report_ntm.py`**

```python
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd rgdb-eval && ../.venv/Scripts/python.exe -m pytest tests/test_report_ntm.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rgdb-eval/scripts/report_ntm.py rgdb-eval/rgdb_eval/report_ntm.py rgdb-eval/tests/test_report_ntm.py
git commit -m "feat(eval): consolidated ntm report composer"
```

---

## Validation (run after all tasks; controller executes)

After the five tasks pass their unit tests, run the full experiments end-to-end to
produce the real numbers (these are full-set and take several minutes total):

```bash
cd rgdb-eval
../.venv/Scripts/python.exe -m pytest tests/ -q                                   # whole suite green
../.venv/Scripts/python.exe scripts/experiment_ntm_predictor_gate.py
../.venv/Scripts/python.exe scripts/experiment_ntm_end_to_end.py
../.venv/Scripts/python.exe scripts/experiment_ntm_reranker_ab.py
../.venv/Scripts/python.exe scripts/report_ntm.py
```

Then commit the generated `results/metaqa-ntm-*.md` and `.json` artifacts. The
controller (not a task) interprets the numbers against the three memory caveats and
updates `C:\Users\alpha\.claude\projects\D--repos-RGP\memory\rgdb-followup-roadmap.md`
with #1's verdict.

## Notes for the executor

- **No Rust build is needed** — the native bindings are already built in `.venv`. If
  `from rgdb_embeddings import _rgdb_core` fails, stop and report (do not attempt a
  Rust rebuild as part of this plan).
- Each experiment script is deliberately self-contained (constants + a small amount of
  helper duplication is the repo convention); shared non-trivial logic lives in
  `ntm_eval.py` to keep the three scripts consistent.
- The two `end_to_end_ntm.py` / `reranker_ab_ntm.py` re-export shims exist only so the
  `scripts/` runners (which are not importable packages) can be unit-tested.
