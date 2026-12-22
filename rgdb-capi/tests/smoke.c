/* Compiles against include/rgdb.h and links the shared library: proves the header matches the ABI. */
#include <stdio.h>
#include "rgdb.h"

int main(void) {
    if (rgdb_abi_version() != RGDB_ABI_VERSION) { fprintf(stderr, "abi mismatch\n"); return 1; }
    RgdbEdge e[] = {{0, 1, 0.0f, 0, 0}, {1, 0, 0.0f, 1, 0}, {1, 2, 0.0f, 0, 0}, {2, 1, 0.0f, 1, 0}};
    const char *names[] = {"a", "a^-1"};
    float sim[] = {1.0f, 0.3f, 0.3f, 1.0f};
    RgdbTransitionConfig cfg = {10.0f, 0.05f, 1.0f, 64};
    RgdbHandle *h = rgdb_engine_new(3, e, 4, names, 2, sim, &cfg);
    if (!h) { fprintf(stderr, "new: %s\n", rgdb_last_error()); return 1; }
    RgdbScored seed = {0, 1.0f}, *out = NULL;
    size_t n = 0;
    RgdbQueryParams p = {3, 1e-3f, NULL, 0};
    if (rgdb_engine_query(h, &seed, 1, &p, &out, &n) != 0) { fprintf(stderr, "query: %s\n", rgdb_last_error()); return 1; }
    int reached2 = 0;
    for (size_t i = 0; i < n; i++) reached2 |= out[i].node == 2;
    rgdb_scored_free(out, n);
    if (rgdb_engine_query(h, &seed, 1, &p, NULL, NULL) == 0) { fprintf(stderr, "NULL out accepted\n"); return 1; }
    if (rgdb_engine_save(h, "/tmp/rgdb-smoke.transitions") != 0) { fprintf(stderr, "save: %s\n", rgdb_last_error()); return 1; }
    if (rgdb_engine_restore(h, "/tmp/rgdb-smoke.transitions") != 0) { fprintf(stderr, "restore: %s\n", rgdb_last_error()); return 1; }
    rgdb_engine_free(h);
    if (!reached2) { fprintf(stderr, "node 2 not reached\n"); return 1; }
    printf("ok: %zu nodes reached\n", n);
    return 0;
}
