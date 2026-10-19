"""Head-to-head: RGDB vs Neo4j 5 (Community + Graph Data Science) on the same graphs and questions.

Part A, MetaQA (first 1,000 test questions per hop, as the other MetaQA tables):
  - rgdb-schedule:      core.propagate with the predicted relation schedule, terminal(len) depth readout.
  - neo4j-cypher-chain: Cypher typed path pattern built from the SAME predicted schedule,
                        answers ranked by number of matching paths.
  - neo4j-gds-ppr:      gds.pageRank.stream with sourceNodes = topic entity (untyped personalized PageRank).
  Quality (MRR, Hits@1/5/10/20), per-query latency p50/p95 with 1 / 8 / 32 concurrent clients.
Part B, synthetic 1M nodes x degree 8, 16 relation types: load/build time, memory, disk, latency.

Neo4j runs in Docker (container `neo4j-bench`, heap 4g + page cache 2g); latency includes the Bolt
round trip on localhost. RGDB runs in this process; latency is the in-process call.
Run from rgdb-eval/:  ../.venv/Scripts/python.exe scripts/experiment_neo4j.py [--skip-synthetic]
"""
from __future__ import annotations
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import psutil
from neo4j import GraphDatabase
from rgdb_embeddings import _rgdb_core as core

from rgdb_eval.metaqa import load_kb, load_questions
from rgdb_eval.metrics import hits_at_k, mrr
from rgdb_eval.schedule_predictor import SchedulePredictor

DATA = "data/MetaQA"
IMPORT = "D:/neo4j-bench/import"  # bind-mounted to /var/lib/neo4j/import
URI, AUTH = "bolt://localhost:7687", ("neo4j", "benchpass123")
MD, MI = 4, 1e-4
K = 25
LIMIT = int(os.environ.get("BENCH_LIMIT", 1000))
CONC = (1, 8, 32)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "neo4j-head-to-head")


# ----------------------------------------------------------------------------- helpers

def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def container_mem_mib() -> float:
    out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "neo4j-bench"],
                         capture_output=True, text=True).stdout.split("/")[0].strip()
    num, unit = float(out[:-3]), out[-3:]
    return num * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[unit]


def heap_used_mib(drv) -> int:
    with drv.session() as s:
        h = s.run('CALL dbms.queryJmx("java.lang:type=Memory") YIELD attributes '
                  "RETURN attributes.HeapMemoryUsage AS h").single()["h"]
    return round(h["value"]["properties"]["used"] / 2**20)


def container_disk() -> dict:
    """Store and transaction logs separately: the store fills only at a checkpoint (Community has no procedure to
    force one) and the logs are preallocated in 256 MiB files."""
    out = subprocess.run(["docker", "exec", "neo4j-bench", "du", "-s", "/data/databases/neo4j",
                          "/data/transactions/neo4j"], capture_output=True, text=True).stdout.split()
    return {"store_mib": round(int(out[0]) / 1024, 1), "tx_logs_mib": round(int(out[2]) / 1024, 1)}


class MemPeak:
    """Polls the container's memory while a block runs."""
    def __enter__(self):
        self.peak, self.stop = 0.0, False
        def run():
            while not self.stop:
                try:
                    self.peak = max(self.peak, container_mem_mib())
                except Exception:
                    pass
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.t.join()


def load_test(fn, items, conc):
    """Run fn(item) over items with `conc` threads -> (latencies ms, wall s)."""
    lat = []
    lock = threading.Lock()
    def one(it):
        t = time.perf_counter()
        fn(it)
        d = (time.perf_counter() - t) * 1000
        with lock:
            lat.append(d)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        list(ex.map(one, items))
    return lat, time.perf_counter() - t0


def lat_row(lat, wall, n):
    return {"p50_ms": round(pct(lat, 50), 2), "p95_ms": round(pct(lat, 95), 2), "qps": round(n / wall, 1)}


def reset_neo4j(drv):
    with drv.session() as s:
        for row in s.run("CALL gds.graph.list() YIELD graphName RETURN graphName"):
            s.run("CALL gds.graph.drop($g)", g=row["graphName"]).consume()
        s.run("MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS").consume()
        for idx in s.run("SHOW INDEXES YIELD name, type WHERE type = 'RANGE' RETURN name"):
            s.run(f"DROP INDEX `{idx['name']}`").consume()


def neo4j_load(drv, n_nodes, edges, rel_names, tag):
    """Write CSVs (one per relation type), LOAD CSV them, return timings."""
    os.makedirs(IMPORT, exist_ok=True)
    with open(f"{IMPORT}/{tag}-nodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        w.writerows([i] for i in range(n_nodes))
    by_rel = {}
    for s, d, r in edges:
        by_rel.setdefault(r, []).append((s, d))
    for r, rows in by_rel.items():
        with open(f"{IMPORT}/{tag}-rel-{r}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["s", "d"])
            w.writerows(rows)
    t0 = time.perf_counter()
    with drv.session() as s:
        s.run("CREATE INDEX e_id IF NOT EXISTS FOR (n:E) ON (n.id)").consume()
        s.run(f"LOAD CSV WITH HEADERS FROM 'file:///{tag}-nodes.csv' AS row "
              "CALL { WITH row CREATE (:E {id: toInteger(row.id)}) } IN TRANSACTIONS OF 50000 ROWS").consume()
        s.run("CALL db.awaitIndexes(600)").consume()
        for r in by_rel:
            s.run(f"LOAD CSV WITH HEADERS FROM 'file:///{tag}-rel-{r}.csv' AS row "
                  "CALL { WITH row MATCH (a:E {id: toInteger(row.s)}), (b:E {id: toInteger(row.d)}) "
                  f"CREATE (a)-[:`{rel_names[r]}`]->(b) }} IN TRANSACTIONS OF 50000 ROWS").consume()
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with drv.session() as s:
        rec = s.run("CALL gds.graph.project('g', 'E', '*') YIELD nodeCount, relationshipCount RETURN *").single()
        mem = s.run("CALL gds.graph.list('g') YIELD memoryUsage RETURN memoryUsage").single()["memoryUsage"]
    proj_s = time.perf_counter() - t0
    return {"load_s": round(load_s, 1), "gds_project_s": round(proj_s, 2), "gds_projection_mem": mem,
            "nodes": rec["nodeCount"], "rels": rec["relationshipCount"]}


PPR_Q = ("MATCH (s:E {id: $id}) CALL gds.pageRank.stream('g', {sourceNodes: [s], maxIterations: 30, "
         "dampingFactor: 0.85}) YIELD nodeId, score WITH s, gds.util.asNode(nodeId) AS n, score WHERE n <> s "
         "WITH n, score ORDER BY score DESC LIMIT $k RETURN n.id AS id")


def chain_query(rel_names):
    pat = "".join(f"-[:`{r}`]->()" for r in rel_names[:-1]) + f"-[:`{rel_names[-1]}`]->(a:E)"
    return (f"MATCH (s:E {{id: $id}}){pat} WHERE a <> s "
            "RETURN a.id AS id, count(*) AS c ORDER BY c DESC LIMIT $k")


def rgdb_build(n_nodes, edges):
    proc = psutil.Process()
    adj = [[] for _ in range(n_nodes)]
    for (s, d, r) in edges:
        adj[s].append((d, 0.0, r))
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    g = core.build_graph(n_nodes, adj)
    build = time.perf_counter() - t0
    rss = (proc.memory_info().rss - rss0) / 2**20
    del adj
    return g, {"build_s": round(build, 2), "graph_rss_mib": round(rss, 1)}


def trained_vocab(graph, floor=0.05):
    """Relation-transition matrix from the train qtypes (copy of experiment_schedule_api.trained_vocab)."""
    import numpy as np
    from rgdb_eval.metaqa import qtype_to_relation_sequence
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
    return core.vocab_from_matrix(list(graph.relations), M.ravel().tolist())


def terminal(h):
    w = [0.0] * (MD + 1)
    w[min(max(h, 1), MD)] = 1.0
    return w


# ----------------------------------------------------------------------------- part A

def part_a(drv):
    graph = load_kb(os.path.join(DATA, "kb.txt"))
    rel = graph.relations
    print(f"MetaQA: {graph.num_nodes} nodes, {len(graph.edges)} edges, {len(rel)} relation types", flush=True)
    qs = []
    for hop in (1, 2, 3):
        qs += load_questions(os.path.join(DATA, f"qa_test_{hop}hop.txt"), hop, graph, limit=LIMIT,
                             qtype_path=os.path.join(DATA, f"qa_test_{hop}hop_qtype.txt"))
    tr_q, tr_y = [], []
    for hop in (1, 2, 3):
        lines = open(os.path.join(DATA, f"qa_train_{hop}hop.txt"), encoding="utf-8").read().splitlines()
        types = open(os.path.join(DATA, f"qa_train_{hop}hop_qtype.txt"), encoding="utf-8").read().splitlines()
        tr_q += [ln.split("\t")[0] for ln in lines]
        tr_y += types
    pred = SchedulePredictor(graph.relation_to_id).fit(tr_q, tr_y)
    scheds = pred.predict_schedules([q.text for q in qs])
    print("predictor trained", flush=True)

    g, rg_build = rgdb_build(graph.num_nodes, graph.edges)
    vocab = trained_vocab(graph)  # as experiment_schedule_api.py, which produced the published schedule numbers

    def rgdb_rank(i):
        q, sc = qs[i], scheds[i]
        r = dict(core.propagate(g, vocab, [(q.topic_id, 1.0)], None, MD, MI, terminal(len(sc)), sc))
        r.pop(q.topic_id, None)
        return [n for n, _ in sorted(r.items(), key=lambda kv: -kv[1])[:K]]

    reset_neo4j(drv)
    mem_empty = container_mem_mib()
    with MemPeak() as mp:
        neo_build = neo4j_load(drv, graph.num_nodes, graph.edges, rel, "metaqa")
    neo_build.update({"load_peak_mem_mib": round(mp.peak), "idle_mem_mib_after_load": round(container_mem_mib()),
                      "idle_mem_mib_empty": round(mem_empty), "heap_used_mib": heap_used_mib(drv), "disk": container_disk()})
    print("neo4j loaded", neo_build, flush=True)

    local = threading.local()
    def sess():
        if not hasattr(local, "s"):
            local.s = drv.session()
        return local.s

    def neo_ppr(i):
        return [r["id"] for r in sess().run(PPR_Q, id=qs[i].topic_id, k=K)]

    def neo_chain(i):
        sc = scheds[i]
        if not sc:
            return []
        return [r["id"] for r in sess().run(chain_query([rel[x] for x in sc]), id=qs[i].topic_id, k=K)]

    arms = {"rgdb-schedule": rgdb_rank, "neo4j-cypher-chain": neo_chain, "neo4j-gds-ppr": neo_ppr}
    quality, latency = {}, {}
    for name, fn in arms.items():
        ranked = [None] * len(qs)
        def rec(i, fn=fn, ranked=ranked):
            ranked[i] = fn(i)
        lat, wall = load_test(rec, range(len(qs)), 1)
        latency[name] = {"1": lat_row(lat, wall, len(qs))}
        quality[name] = {}
        for hop in (1, 2, 3):
            items = [(ranked[i], set(q.answer_ids)) for i, q in enumerate(qs) if q.hop == hop]
            quality[name][f"{hop}-hop"] = {"mrr": round(mean(mrr(r, gs) for r, gs in items), 3),
                                           **{f"hits@{k}": round(mean(hits_at_k(r, gs, k) for r, gs in items), 3)
                                              for k in (1, 5, 10, 20)}}
        print(name, json.dumps(quality[name]), json.dumps(latency[name]), flush=True)
        sample = list(range(0, len(qs), 5))  # 600 mixed-hop questions for the concurrency runs
        for c in CONC[1:]:
            with MemPeak() as mp:
                lat, wall = load_test(fn, sample, c)
            latency[name][str(c)] = {**lat_row(lat, wall, len(sample)),
                                     **({"neo4j_peak_mem_mib": round(mp.peak)} if name.startswith("neo4j") else {})}
            print(" ", name, c, latency[name][str(c)], flush=True)
    return {"graph": {"nodes": graph.num_nodes, "edges": len(graph.edges), "relations": len(rel)},
            "rgdb_build": rg_build, "neo4j_build": neo_build, "quality": quality, "latency": latency}


# ----------------------------------------------------------------------------- part B

def part_b(drv, n=1_000_000, degree=8, n_rel=16):
    rng = random.Random(0)
    edges = [(s, rng.randrange(n), rng.randrange(n_rel)) for s in range(n) for _ in range(degree)]
    rel = [f"r{i}" for i in range(n_rel)]
    g, rg_build = rgdb_build(n, edges)
    vocab = core.uniform_vocab(n_rel)
    seeds = [rng.randrange(n) for _ in range(200)]
    scheds = [[rng.randrange(n_rel), rng.randrange(n_rel)] for _ in seeds]

    def rgdb_q(i):
        core.propagate(g, vocab, [(seeds[i], 1.0)], None, MD, MI, terminal(2), scheds[i])

    reset_neo4j(drv)
    with MemPeak() as mp:
        neo_build = neo4j_load(drv, n, edges, rel, "syn")
    neo_build.update({"load_peak_mem_mib": round(mp.peak), "idle_mem_mib_after_load": round(container_mem_mib()),
                      "heap_used_mib": heap_used_mib(drv), "disk": container_disk()})
    print("synthetic neo4j loaded", neo_build, flush=True)
    local = threading.local()
    def sess():
        if not hasattr(local, "s"):
            local.s = drv.session()
        return local.s
    def ppr_q(i):
        list(sess().run(PPR_Q, id=seeds[i], k=K))
    def chain_q(i):
        list(sess().run(chain_query([rel[x] for x in scheds[i]]), id=seeds[i], k=K))
    out = {}
    for name, fn, items in (("rgdb-schedule", rgdb_q, range(200)), ("neo4j-cypher-chain", chain_q, range(200)),
                            ("neo4j-gds-ppr", ppr_q, range(40))):
        out[name] = {}
        for c in CONC:
            lat, wall = load_test(fn, items, c)
            out[name][str(c)] = lat_row(lat, wall, len(items))
        print(name, out[name], flush=True)
    return {"graph": {"nodes": n, "edges": len(edges), "relations": n_rel},
            "rgdb_build": rg_build, "neo4j_build": neo_build, "latency": out}


def main():
    drv = GraphDatabase.driver(URI, auth=AUTH, max_connection_pool_size=64, notifications_min_severity="OFF")
    drv.verify_connectivity()
    with drv.session() as s:
        ver = s.run("CALL dbms.components() YIELD versions RETURN versions[0] AS v").single()["v"]
        gds = s.run("RETURN gds.version() AS v").single()["v"]
    res = {"neo4j": ver, "gds": gds, "cpu": os.cpu_count(), "metaqa": part_a(drv)}
    if "--skip-synthetic" not in sys.argv:
        res["synthetic_1m"] = part_b(drv)
    res["disk_at_end"] = container_disk()  # after the run a checkpoint has usually happened
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT + ".json")
    drv.close()


if __name__ == "__main__":
    main()
