"""RGDB throughput from Python threads (1-32), and the workload export the native Rust bench replays.

Same workload as experiment_neo4j.py: MetaQA (first 1,000 test questions per hop, predicted relation chains, trained
relation matrix) and the synthetic graph (1M nodes x degree 8, 16 relations, 200 random seeds and 2-relation chains).
Writes D:/neo4j-bench/workload/<name>/{edges.bin, meta.txt, vocab.txt, queries.txt} once, then times the
installed _rgdb_core with 1..32 Python threads. Run it before and after changing the binding to compare.
Run from rgdb-eval/:  ../.venv/Scripts/python.exe <worktree>/rgdb-eval/scripts/bench_rgdb_threads.py LABEL
"""
from __future__ import annotations
import json
import os
import random
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import numpy as np
from rgdb_embeddings import _rgdb_core as core

from rgdb_eval.metaqa import load_kb, load_questions, qtype_to_relation_sequence
from rgdb_eval.metrics import mrr
from rgdb_eval.schedule_predictor import SchedulePredictor

DATA = "data/MetaQA"
WORK = "D:/neo4j-bench/workload"
MD, MI, K = 4, 1e-4, 25
THREADS = (1, 2, 4, 8, 16, 32)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "rgdb-threads.json")


def terminal(h):
    w = [0.0] * (MD + 1)
    w[min(max(h, 1), MD)] = 1.0
    return w


def trained_matrix(graph, floor=0.05):
    n, rid = len(graph.relations), graph.relation_to_id
    counts = np.zeros((n, n))
    for hop in (1, 2, 3):
        for line in open(os.path.join(DATA, f"qa_train_{hop}hop_qtype.txt"), encoding="utf-8"):
            ids = [rid[r] for r in qtype_to_relation_sequence(line) if r in rid]
            for a, b in zip(ids, ids[1:]):
                counts[a][b] += 1
    M = np.full((n, n), floor, dtype=np.float32)
    for a in range(n):
        if counts[a].max() > 0:
            M[a] = np.maximum(M[a], (counts[a] / counts[a].max()).astype(np.float32))
    np.fill_diagonal(M, 1.0)
    return M.ravel().tolist()


def export(name, n_nodes, edges, rel_names, flat, queries):
    """queries: (topic, hop, schedule, answers)."""
    d = os.path.join(WORK, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "edges.bin"), "wb") as f:
        f.write(b"".join(struct.pack("<III", s, t, r) for s, t, r in edges))
    with open(os.path.join(d, "meta.txt"), "w") as f:
        f.write(f"{n_nodes} {len(edges)} {len(rel_names)}\n")
    with open(os.path.join(d, "vocab.txt"), "w") as f:
        f.write(" ".join(f"{x:.6f}" for x in flat) + "\n")
    with open(os.path.join(d, "queries.txt"), "w") as f:
        for topic, hop, sched, ans in queries:
            f.write(f"{topic} {hop} {','.join(map(str, sched)) or '-'} {','.join(map(str, ans)) or '-'}\n")


def metaqa():
    graph = load_kb(os.path.join(DATA, "kb.txt"))
    qs = []
    for hop in (1, 2, 3):
        qs += load_questions(os.path.join(DATA, f"qa_test_{hop}hop.txt"), hop, graph, limit=1000,
                             qtype_path=os.path.join(DATA, f"qa_test_{hop}hop_qtype.txt"))
    cache = os.path.join(WORK, "metaqa", "queries.txt")
    flat = trained_matrix(graph)
    if os.path.exists(cache):
        rows = [ln.split() for ln in open(cache)]
        queries = [(int(t), int(h), [int(x) for x in s.split(",")] if s != "-" else [],
                    [int(x) for x in a.split(",")] if a != "-" else []) for t, h, s, a in rows]
    else:
        tr_q, tr_y = [], []
        for hop in (1, 2, 3):
            lines = open(os.path.join(DATA, f"qa_train_{hop}hop.txt"), encoding="utf-8").read().splitlines()
            tr_q += [ln.split("\t")[0] for ln in lines]
            tr_y += open(os.path.join(DATA, f"qa_train_{hop}hop_qtype.txt"), encoding="utf-8").read().splitlines()
        scheds = SchedulePredictor(graph.relation_to_id).fit(tr_q, tr_y).predict_schedules([q.text for q in qs])
        queries = [(q.topic_id, q.hop, sc, list(q.answer_ids)) for q, sc in zip(qs, scheds)]
        export("metaqa", graph.num_nodes, graph.edges, graph.relations, flat, queries)
    return graph.num_nodes, graph.edges, core.vocab_from_matrix(list(graph.relations), flat), queries


def synthetic(n=1_000_000, degree=8, n_rel=16):
    rng = random.Random(0)
    edges = [(s, rng.randrange(n), rng.randrange(n_rel)) for s in range(n) for _ in range(degree)]
    seeds = [rng.randrange(n) for _ in range(200)]
    queries = [(s, 2, [rng.randrange(n_rel), rng.randrange(n_rel)], []) for s in seeds]
    if not os.path.exists(os.path.join(WORK, "synthetic", "queries.txt")):
        export("synthetic", n, edges, [f"r{i}" for i in range(n_rel)],
               [1.0 if a == b else 1.0 for a in range(n_rel) for b in range(n_rel)], queries)
    return n, edges, core.uniform_vocab(n_rel), queries


def run(name, n_nodes, edges, vocab, queries, reps):
    adj = [[] for _ in range(n_nodes)]
    for s, d, r in edges:
        adj[s].append((d, 0.0, r))
    g = core.build_graph(n_nodes, adj)
    del adj

    def one(q):
        topic, hop, sched, _ = q
        t = time.perf_counter()
        r = core.propagate(g, vocab, [(topic, 1.0)], None, MD, MI, terminal(len(sched) or hop), sched or None)
        top = sorted((x for x in r if x[0] != topic), key=lambda kv: -kv[1])[:K]
        return (time.perf_counter() - t) * 1000, [n for n, _ in top]

    work = queries * reps
    res = {}
    for th in THREADS:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(th) as ex:
            out = list(ex.map(one, work))
        wall = time.perf_counter() - t0
        lat = sorted(x[0] for x in out)
        res[str(th)] = {"qps": round(len(work) / wall), "p50_ms": round(lat[len(lat) // 2], 3),
                        "p95_ms": round(lat[int(len(lat) * 0.95)], 3)}
        print(name, th, res[str(th)], flush=True)
    if queries[0][3]:
        ranked = [o[1] for o in out[:len(queries)]]
        res["mrr"] = round(mean(mrr(r, set(q[3])) for r, q in zip(ranked, queries)), 4)
    return res


def main():
    label = sys.argv[1]
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out[label] = {"metaqa": run("metaqa", *metaqa(), reps=3), "synthetic": run("synthetic", *synthetic(), reps=25)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
