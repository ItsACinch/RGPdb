"""Neo4j disk and default-config memory, each graph in a FRESH container (a reused store never shrinks after a delete).

Default memory settings (Neo4j sizes heap and page cache itself) + the GDS plugin, LOAD CSV the graph, project it,
then `docker restart` (clean shutdown checkpoints the store) and measure store, transaction logs and idle memory.
Run from rgdb-eval/ after experiment_resources.py, with `neo4j-bench` stopped (same ports).
"""
from __future__ import annotations
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment_neo4j as xn  # noqa: E402
import experiment_resources as xr  # noqa: E402
from rgdb_eval.metaqa import load_kb  # noqa: E402

C = "neo4j-clean"


def fresh():
    subprocess.run(["docker", "rm", "-f", C], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", C, "-p", "7687:7687", "-e", "NEO4J_AUTH=neo4j/benchpass123",
                    "-e", 'NEO4J_PLUGINS=["graph-data-science"]', "-e", "NEO4J_dbms_security_procedures_unrestricted=gds.*",
                    "-v", "D:/neo4j-bench/import:/var/lib/neo4j/import", "neo4j:5-community"],
                   capture_output=True, check=True)
    return xr.wait_bolt()


def disk():
    out = subprocess.run(["docker", "exec", C, "du", "-s", "/data/databases/neo4j", "/data/transactions/neo4j"],
                         capture_output=True, text=True).stdout.split()
    return {"store_mib": round(int(out[0]) / 1024, 1), "tx_logs_mib": round(int(out[2]) / 1024, 1)}


def run(name, n, edges, rels):
    drv = fresh()
    time.sleep(5)
    empty = xr.mem(C)
    xn.neo4j_load(drv, n, edges, rels, f"clean-{name}")
    drv.close()
    subprocess.run(["docker", "restart", C], capture_output=True)
    drv = xr.wait_bolt()
    with drv.session() as s:
        s.run("CALL gds.graph.project('g', 'E', '*')").consume()
    time.sleep(5)
    r = {"empty_idle": empty, "loaded_idle": {**xr.mem(C), "heap_used_mib": xn.heap_used_mib(drv)}, "disk": disk()}
    drv.close()
    print(name, json.dumps(r), flush=True)
    return r


def main():
    g = load_kb(os.path.join(xn.DATA, "kb.txt"))
    res = {"metaqa": run("metaqa", g.num_nodes, g.edges, g.relations)}
    rng = random.Random(0)
    n = 1_000_000
    edges = [(s, rng.randrange(n), rng.randrange(16)) for s in range(n) for _ in range(8)]
    res["synthetic"] = run("synthetic", n, edges, [f"r{i}" for i in range(16)])
    subprocess.run(["docker", "rm", "-f", C], capture_output=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "neo4j-clean.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
