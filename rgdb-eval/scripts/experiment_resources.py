"""Memory, CPU and disk: native RGDB vs Neo4j 5 + GDS on the same workloads (MetaQA and the 1M-node graph).

RGDB: the native replay binary (rgdb/src/bin/benchmark_workload.rs) is run as a child process and sampled with
psutil (RSS every 50 ms; CPU time at each PHASE marker it prints).
Neo4j: the `neo4j-bench` container's cgroup (cpu.stat usage_usec at phase edges; memory.current sampled every
~150 ms; memory.stat anon = process memory without file cache) plus the JVM heap in use. Disk is measured after a
container restart, whose clean shutdown checkpoints the store. A second, default-config container
(`neo4j-min`, no GDS) gives Neo4j's minimum idle footprint.
Client CPU (the Python driver for Neo4j) is not counted; RGDB numbers are the whole process.
Run from rgdb-eval/:  ../.venv/Scripts/python.exe <worktree>/rgdb-eval/scripts/experiment_resources.py
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psutil
from neo4j import GraphDatabase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment_neo4j as xn  # noqa: E402  (loaders, query text)
from rgdb_eval.metaqa import load_kb  # noqa: E402

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.path.join(WT, "target", "release", "benchmark_workload.exe")
WORK = "D:/neo4j-bench/workload"
OUT = os.path.join(WT, "rgdb-eval", "results", "resources.json")
MIB = 2 ** 20


# ----------------------------------------------------------------------------- RGDB (native child process)

def rgdb(name, reps, threads=(8, 32), hold_ms=3000):
    proc = subprocess.Popen([BIN, f"{WORK}/{name}", "--reps", str(reps), "--threads", ",".join(map(str, threads)),
                             "--hold-ms", str(hold_ms)], stdout=subprocess.PIPE, text=True)
    ps = psutil.Process(proc.pid)
    peak = {"rss": 0}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                peak["rss"] = max(peak["rss"], ps.memory_info().rss)
            except psutil.Error:
                break
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    marks, out = {}, {}
    for line in proc.stdout:
        if line.startswith("PHASE"):
            f = line.split()
            try:
                t = ps.cpu_times()
                marks[f[1]] = (time.perf_counter(), t.user + t.system, ps.memory_info().rss, peak["rss"],
                               int(f[2]) if len(f) > 2 else 0)
            except psutil.Error:
                pass
            if f[1] == "idle-end":
                out["idle_rss_mib"] = round(marks["idle-end"][2] / MIB, 1)
        else:
            print("   ", line.rstrip(), flush=True)
    proc.wait()
    stop.set()
    s, l = marks["start"], marks["loaded"]
    out.update({"load_s": round(l[0] - s[0], 2), "load_cpu_s": round(l[1] - s[1], 2),
                "loaded_peak_rss_mib": round(l[3] / MIB, 1), "base_rss_mib": round(s[2] / MIB, 1)})
    for t in threads:
        a, b = marks[f"run-{t}-start"], marks[f"run-{t}-end"]
        wall, cpu, n = b[0] - a[0], b[1] - a[1], b[4]
        out[f"run_{t}"] = {"queries": n, "wall_s": round(wall, 2), "qps": round(n / wall),
                           "cores_busy": round(cpu / wall, 1), "cpu_us_per_query": round(cpu / n * 1e6, 2),
                           "peak_rss_mib": round(b[3] / MIB, 1)}
    out["edge_file_mib"] = round(os.path.getsize(f"{WORK}/{name}/edges.bin") / MIB, 1)
    print("rgdb", name, json.dumps(out), flush=True)
    return out


# ----------------------------------------------------------------------------- Neo4j (cgroup)

def cg(path, container="neo4j-bench"):
    return subprocess.run(["docker", "exec", container, "cat", f"/sys/fs/cgroup/{path}"],
                          capture_output=True, text=True).stdout


def cpu_s(container="neo4j-bench"):
    return int(cg("cpu.stat", container).split()[1]) / 1e6


def mem(container="neo4j-bench"):
    stat = dict(ln.split() for ln in cg("memory.stat", container).splitlines() if ln.count(" ") == 1)
    return {"current_mib": round(int(cg("memory.current", container)) / MIB), "anon_mib": round(int(stat["anon"]) / MIB),
            "file_cache_mib": round(int(stat["file"]) / MIB)}


class Peak:
    def __enter__(self):
        self.peak, self.stop = 0, threading.Event()
        def run():
            while not self.stop.is_set():
                try:
                    self.peak = max(self.peak, int(cg("memory.current")))
                except ValueError:
                    pass
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()


def wait_bolt(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            d = GraphDatabase.driver(xn.URI, auth=xn.AUTH, notifications_min_severity="OFF")
            d.verify_connectivity()
            return d
        except Exception:
            time.sleep(2)
    raise RuntimeError("neo4j did not come back")


def neo4j(name, n_nodes, edges, rel_names, queries, n_cypher, n_ppr):
    drv = wait_bolt()
    xn.reset_neo4j(drv)
    out = {"empty_idle": mem()}
    c0, t0 = cpu_s(), time.perf_counter()
    with Peak() as p:
        b = xn.neo4j_load(drv, n_nodes, edges, rel_names, f"res-{name}")
    out["load"] = {"wall_s": round(time.perf_counter() - t0, 1), "cpu_s": round(cpu_s() - c0, 1),
                   "peak_mib": round(p.peak / MIB), "gds_projection_mem": b["gds_projection_mem"]}
    out["loaded_idle"] = {**mem(), "heap_used_mib": xn.heap_used_mib(drv)}
    local = threading.local()

    def sess():
        if not hasattr(local, "s"):
            local.s = drv.session()
        return local.s

    def cypher(q):
        if q[1]:
            list(sess().run(xn.chain_query([rel_names[x] for x in q[1]]), id=q[0], k=xn.K))

    def ppr(q):
        list(sess().run(xn.PPR_Q, id=q[0], k=xn.K))

    for arm, fn, n in (("cypher", cypher, n_cypher), ("ppr", ppr, n_ppr)):
        work = (queries * (n // len(queries) + 1))[:n]
        list(ThreadPoolExecutor(8).map(fn, work[:200]))  # warm the page cache and plans
        for th in (8, 32):
            c0, t0 = cpu_s(), time.perf_counter()
            with Peak() as p:
                with ThreadPoolExecutor(th) as ex:
                    list(ex.map(fn, work))
            wall, cpu = time.perf_counter() - t0, cpu_s() - c0
            out[f"{arm}_{th}"] = {"queries": n, "wall_s": round(wall, 2), "qps": round(n / wall),
                                  "cores_busy": round(cpu / wall, 1), "cpu_us_per_query": round(cpu / n * 1e6),
                                  "peak_mib": round(p.peak / MIB)}
            print("neo4j", name, arm, th, out[f"{arm}_{th}"], flush=True)
    drv.close()
    subprocess.run(["docker", "restart", "neo4j-bench"], capture_output=True)  # clean shutdown checkpoints the store
    drv = wait_bolt()
    with drv.session() as s:  # the GDS projection is in memory only; restore it for an honest loaded idle
        s.run("CALL gds.graph.project('g', 'E', '*')").consume()
    time.sleep(5)
    out["after_restart_idle"] = {**mem(), "heap_used_mib": xn.heap_used_mib(drv)}
    out["disk"] = xn.container_disk()
    drv.close()
    print("neo4j", name, json.dumps({k: out[k] for k in ("empty_idle", "load", "loaded_idle", "after_restart_idle", "disk")}),
          flush=True)
    return out


def neo4j_minimum():
    """Default-config Neo4j 5 Community, empty, no plugins: the smallest idle footprint."""
    subprocess.run(["docker", "rm", "-f", "neo4j-min"], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", "neo4j-min", "-e", "NEO4J_AUTH=neo4j/benchpass123",
                    "neo4j:5-community"], capture_output=True, check=True)
    for _ in range(90):
        if "Started." in subprocess.run(["docker", "logs", "neo4j-min"], capture_output=True, text=True).stdout:
            break
        time.sleep(2)
    time.sleep(10)
    r = mem("neo4j-min")
    subprocess.run(["docker", "rm", "-f", "neo4j-min"], capture_output=True)
    print("neo4j default-config empty idle", r, flush=True)
    return r


def read_queries(name):
    rows = [ln.split() for ln in open(f"{WORK}/{name}/queries.txt")]
    return [(int(t), [int(x) for x in s.split(",")] if s != "-" else []) for t, _, s, _ in rows]


def main():
    res = {"rgdb": {}, "neo4j": {}}
    res["rgdb"]["metaqa"] = rgdb("metaqa", reps=100)
    res["rgdb"]["synthetic"] = rgdb("synthetic", reps=5000)
    res["neo4j_default_empty_idle"] = neo4j_minimum()
    graph = load_kb(os.path.join(xn.DATA, "kb.txt"))
    res["neo4j"]["metaqa"] = neo4j("metaqa", graph.num_nodes, graph.edges, graph.relations, read_queries("metaqa"),
                                   n_cypher=6000, n_ppr=300)
    import random
    rng = random.Random(0)
    n, deg, nr = 1_000_000, 8, 16
    edges = [(s, rng.randrange(n), rng.randrange(nr)) for s in range(n) for _ in range(deg)]
    res["neo4j"]["synthetic"] = neo4j("synthetic", n, edges, [f"r{i}" for i in range(nr)],
                                      read_queries("synthetic"), n_cypher=6000, n_ppr=60)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
