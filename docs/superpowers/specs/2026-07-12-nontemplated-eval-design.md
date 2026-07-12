# Non-Templated KGQA Evaluation (Follow-up #1) — Design

**Date:** 2026-07-12
**Branch:** extends `feature/rgdb-self-learning-loop`
**Status:** approved design, pending implementation plan

## Summary

Every query-conditioning win RGDB has shown so far (the schedule seam at ~0.878
3-hop MRR, the reranker match feature) was measured on **templated** MetaQA,
where a text→schedule predictor hits ~100% because the questions come from 15
fixed templates. That accuracy is an optimistic upper bound, and the whole
deployability case rests on it holding up on non-templated text. This follow-up
measures whether it does, using the MetaQA **ntm** ("non-templated mixup")
split: the same knowledge base, the same bracketed head entities, and the same
gold answers as vanilla MetaQA, with only the question *wording* paraphrased.

That makes ntm a **controlled** test: it isolates a single variable —
schedule/relation prediction from non-templated text — while holding the graph,
entity linking, and answer set fixed. It does not test open-domain entity
linking (entities remain bracketed) and it does not leave the closed 7-relation
MetaQA vocabulary; those limits are stated plainly in the report rather than
papered over.

The deliverable is an **eval-harness-only** project: no Rust changes. Every
kernel piece it needs already exists on the branch (`propagate_layered`,
terminal(k) `DepthWeights`, the `schedule` propagation parameter). The reranker
A/B is done offline in Python over the layered output, exactly as the original
reranker gate (`experiment_reranker_schedule_gate.py`) did.

## Datasets: what is and isn't usable (scope decision)

The user provided three datasets. Only one is runnable with RGDB as-is:

- **MetaQA ntm** (`.metaqa/{1,2,3}-hop/ntm/qa_{train,dev,test}.txt`) — **used.**
  Same `kb.txt` as vanilla, same bracketed entities, same answers. Verified
  line-aligned with vanilla: 3-hop test is 14,274 lines in both, and the answer
  column is byte-identical across **all** rows, so the existing vanilla gold
  qtype labels apply to ntm line-for-line.
- **WebQSP** (`.webqsp/`) and **ComplexWebQuestions** (`.cwq/`) — **deferred.**
  Both are Freebase-grounded: answers are Freebase MIDs (`m.01j5_1`), the graph
  exists only as SPARQL, and **neither ships a KG** to build RGDB's typed graph
  from. Running them needs a pruned Freebase subgraph (EmbedKGQA's "fbwq"
  subset), which was not obtainable, plus SPARQL→schedule extraction and MID
  entity-linking — a separate dataset-engineering project, not an eval run.
  Building a graph from only the SPARQL gold paths was considered and rejected:
  a distractor-free graph lets every method score ~100%, so it is not a valid
  eval. These folders are gitignored; this design does not touch them.

## Predictor training regimes (the two-regime bracket)

The one substantive design choice. The `SchedulePredictor`
(`rgdb_eval/schedule_predictor.py`, entity-masked char-n-gram TF-IDF + logistic
regression → qtype → relation schedule) is trained and evaluated in **both** of:

- **Regime A — "didn't retrain":** fit on **vanilla** (templated) train text,
  predict on **ntm** test. The realistic deployment number — you built the
  predictor on clean templates and now see real phrasing. Directly measures the
  templating-generalization gap the caveat warns about.
- **Regime B — ceiling:** fit on **ntm** train text, predict on **ntm** test.
  What is achievable if you have non-templated training data.

The **gap between A and B is the actionable finding**: it distinguishes "the
mechanism fundamentally doesn't transfer" (both low) from "just retrain on real
data" (A low, B high). Same pipeline, two training sets — cheap to run both.

## Error-mode note (why not the old synthetic crossover)

The prior robustness evidence corrupted each hop's relation independently with
probability `p` (uniform, per-hop). A real predictor error here is different in
kind: a wrong **qtype** prediction flips the *entire* schedule coherently
(e.g. predicts `…_to_director` when the truth is `…_to_writer`), not one random
hop. So the honest approach is to feed the predictor's **actual** predictions
end-to-end and measure the resulting degradation directly, rather than mapping a
per-hop error rate onto the old per-hop crossover. The report states how the
real (whole-schedule) error mode differs from the synthetic (per-hop) model
instead of pretending they are the same axis.

## Components

### Component 1 — ntm data variant in the loader

`rgdb_eval/metaqa.py` gains a way to load ntm question text while reusing the
line-aligned vanilla gold qtype labels. This is the only change to shared
harness code.

- A `variant: str = "vanilla"` (or `"ntm"`) parameter threads the qa-file path
  selection; the qtype path stays the vanilla-derived file (labels are shared).
- A **load-time alignment guard**: when loading ntm, assert the ntm qa file and
  the vanilla qa file have equal line counts and a byte-identical answer column;
  raise a clear error otherwise. A silent misalignment would poison every gold
  label, so this fails loud.
- Path resolution: the ntm question text and its vanilla alignment-mate both
  come from the raw layout `.metaqa/{hop}-hop/{variant}/qa_{split}.txt` (both
  variants exist there and are the aligned pair the guard compares). The gold
  qtype labels come from the existing flat file
  `rgdb-eval/data/MetaQA/qa_{split}_{hop}hop_qtype.txt` (vanilla-derived,
  verified 14,274 lines for 3-hop test, aligned to both). The existing vanilla
  question path used elsewhere in the harness is left untouched (backward
  compatible). A small helper resolves `(hop, variant, split) → qa path` and
  `(hop, split) → qtype path`.

Consumes: `TypedGraph`, `Question` (`rgdb_eval/dataset.py`), existing
`load_kb`/`load_questions`/`qtype_to_relation_sequence`.
Produces: `load_questions(..., variant=...)` and a path resolver used by the
experiment scripts.

### Component 2 — predictor robustness gate (first deliverable)

`rgdb-eval/scripts/experiment_ntm_predictor_gate.py`. Frames everything
downstream by telling us which story we are in before spending compute on it.

For each hop `∈ {1, 2, 3}`, train the `SchedulePredictor` in Regime A and
Regime B and predict on the ntm test set. Report, per hop per regime:

- **exact-whole-schedule accuracy** (the full predicted relation sequence equals
  gold),
- **first-hop-relation accuracy**,
- a **per-relation confusion dump** on the first-hop relation (the error
  *structure* — which relations are mistaken for which), written to the results
  directory.

Deterministic (fixed `random_state`). Output a compact markdown table plus the
confusion dumps.

### Component 3 — end-to-end deployable eval

`rgdb-eval/scripts/experiment_ntm_end_to_end.py`. Runs the full deployable stack
on the ntm test set through the existing bindings — `propagate_layered` with
terminal(k) `DepthWeights` and the `schedule` parameter — per hop, for four
schedule sources:

- `none` — terminal(k) baseline, `k = len(predicted schedule)` clamped to
  `[1, max_depth]` (an empty prediction — a predictor failure — falls back to
  `k = 1`) so it is a fair deployable baseline (also record gold-`k` for
  reference),
- `predicted-A`, `predicted-B` — the two regimes' predicted schedules,
- `gold` — the oracle gold schedule (ceiling on ntm).

Metrics per hop: **Hits@1, MRR, Recall@20**. Full test-set evaluation for the
headline numbers (the earlier n=1000 sampling flakiness is why full-set). This
is where the real, whole-schedule predictor errors flow end-to-end, replacing
the synthetic corruption sweep. The table makes the `none ≤ predicted ≤ gold`
progression (and where predicted-A vs predicted-B land) explicit.

### Component 4 — reranker feature-set A/B

`rgdb-eval/scripts/experiment_ntm_reranker_ab.py`. An **offline** Python logistic
reranker over the layered output, mirroring the Rust reranker's features,
trained on ntm with the *real imperfect* predicted schedules (regime chosen to
match the deployment story; default regime A, with B reported). Compares:

- **full:** per-depth intensity + log score + log out-degree + incoming-relation
  one-hot + match feature,
- **lean:** per-depth intensity + log score + match feature.

Report Hits@1 (and MRR) vs schedule-alone, per hop, for both variants. Settles
the deferred lean-vs-full pruning (caveat #3) on real data. Offline only,
mirroring `experiment_reranker_schedule_gate.py`; no Rust reranker change.

### Component 5 — report and honesty framing

`rgdb-eval/results/metaqa-ntm-nontemplated.md`. Consolidates the predictor gate,
end-to-end, and reranker A/B numbers. States the limitations without hedging:

- entities stay **bracketed** → entity linking is free; ntm tests schedule
  prediction, not full open-domain retrieval,
- the relation vocabulary is a **closed set of 7**,
- the real **whole-schedule** error mode differs from the synthetic per-hop
  model,
- ntm is a **controlled paraphrase**, an intermediate point between templated
  MetaQA and open-domain KGQA — not the latter.

Updates the roadmap memory (`rgdb-followup-roadmap.md`) with #1's result.
Optionally adds an ntm series to the metaqa-chart artifact (nice-to-have, last).

## Data flow

```
kb.txt ──► TypedGraph (shared, inverse-augmented)
ntm qa text + vanilla qtype labels ──► Question[]  (aligned, guarded)
SchedulePredictor(regime A|B).fit(train).predict(test) ──► predicted schedules
bindings: propagate_layered + DepthWeights::terminal(k) + schedule
        ──► per-node per-depth layered intensity ──► score ──► Hits@1 / MRR / Recall@20
layered output + gold labels ──► offline reranker (full|lean) ──► reranked metrics
```

## Testing strategy

Unit tests (`rgdb-eval/tests/`, numpy/scipy/pandas + native bindings only):

- **Loader alignment:** on a small slice, the ntm loader returns questions whose
  text is the ntm phrasing but whose gold relation matches the vanilla-derived
  label; the alignment guard raises when handed deliberately misaligned files.
- **Predictor gate determinism:** a tiny fixture runs both regimes and yields
  accuracies in `[0, 1]`; the confusion counts sum to the number of test items.
- **End-to-end smoke:** on a small sample, the pipeline runs and the directional
  invariant `Hits@1(gold) ≥ Hits@1(none)` holds (per-hop; a weak, robust check —
  headline numbers come from the full-set script, not pytest).
- **Reranker A/B identity:** at `w = 0` the offline reranker preserves input
  order (both full and lean); both variants produce finite Hits@1 on a fixture.

The three experiment scripts produce the full-set numbers and are run manually
during validation; they are not part of the pytest suite.

## Non-goals

- No Rust changes (kernel, reranker, engine, or bindings).
- No WebQSP/CWQ integration and no Freebase subgraph sourcing (deferred).
- No open-domain entity linking (ntm keeps entities bracketed by construction).
- No new production predictor (the reference `SchedulePredictor` is reused).
- No change to any off-by-default gate or the deployable defaults.

## Phasing (for the plan)

1. **Loader** — `variant` parameter + path resolver + alignment guard; unit test
   (ntm text with vanilla gold; guard raises on misalignment).
2. **Predictor gate** — `experiment_ntm_predictor_gate.py`; determinism unit
   test; produces the per-hop A/B accuracy table + confusion dumps.
3. **End-to-end** — `experiment_ntm_end_to_end.py`; smoke unit test; produces the
   per-hop Hits@1/MRR/Recall@20 table across the four schedule sources.
4. **Reranker A/B** — `experiment_ntm_reranker_ab.py`; identity unit test;
   produces the per-hop full-vs-lean recovery table.
5. **Report** — `results/metaqa-ntm-nontemplated.md` consolidation + honesty
   framing + roadmap memory update.
