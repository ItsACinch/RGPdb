/* rgdb.h: stable C ABI over the RGDB engine (build a relation graph, propagate from seeds).
 *
 * Errors: a function that fails returns NULL or a non-zero status; rgdb_last_error() then holds a
 * NUL-terminated message, valid until the next rgdb call on the same thread.
 * Threads: an engine handle may be moved to and shared across threads.
 * Compatibility: check rgdb_abi_version() == RGDB_ABI_VERSION before any other call.
 */
#ifndef RGDB_H
#define RGDB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RGDB_ABI_VERSION 1u

typedef struct RgdbHandle RgdbHandle;

/* One directed edge. Each node's out-edges keep the order they are given in. */
typedef struct {
    uint32_t src;
    uint32_t dst;
    float attenuation;  /* fraction of mass lost along the edge, in [0,1] */
    uint16_t relation;  /* index into relation_names */
    uint8_t is_portal;  /* 0 or 1 */
} RgdbEdge;

/* A seed (node, weight) on input; a reached node (node, score) on output. */
typedef struct {
    uint32_t node;
    float score;
} RgdbScored;

typedef struct {
    float prior_strength;     /* pseudo-count mass on the relation prior */
    float floor;              /* minimum off-diagonal relation similarity */
    float decay;              /* count decay per rebuild; 1.0 = off */
    uint32_t rebuild_every_n; /* auto-refresh cadence in feedback events; 0 = manual */
} RgdbTransitionConfig;

typedef struct {
    uint32_t max_depth;
    float min_intensity;
    const float *depth_weights; /* NULL with n_depth_weights 0 = uniform; else exactly max_depth + 1 */
    size_t n_depth_weights;
} RgdbQueryParams;

uint32_t rgdb_abi_version(void);
const char *rgdb_last_error(void);

/* similarity: n_relations * n_relations floats, row-major. Returns NULL on failure. */
RgdbHandle *rgdb_engine_new(uint32_t n_nodes, const RgdbEdge *edges, size_t n_edges,
                            const char *const *relation_names, size_t n_relations,
                            const float *similarity, const RgdbTransitionConfig *cfg);
void rgdb_engine_free(RgdbHandle *engine);

/* Estimated heap held by the engine's graph, in bytes. */
size_t rgdb_engine_heap_bytes(const RgdbHandle *engine);

/* Every reached node with its score, unsorted. On success (0) release *out with rgdb_scored_free. */
int32_t rgdb_engine_query(const RgdbHandle *engine, const RgdbScored *seeds, size_t n_seeds,
                          const RgdbQueryParams *params, RgdbScored **out, size_t *out_len);
void rgdb_scored_free(RgdbScored *p, size_t len);

/* As rgdb_engine_query, plus a hop hint (0..4; params->max_depth must be 4) and a query id for rgdb_engine_feedback.
 * With no depth_weights, the hint selects the depth weighting learned for that hop count
 * (cold start: only arrivals at that depth score). out_query_id may be NULL. */
int32_t rgdb_engine_query_hinted(const RgdbHandle *engine, const RgdbScored *seeds, size_t n_seeds,
                                 const RgdbQueryParams *params, uint32_t hop_hint,
                                 RgdbScored **out, size_t *out_len, uint64_t *out_query_id);

/* As rgdb_engine_query_hinted, with a depth-profile class picked by the caller (e.g. its seed table):
 * shapes that share a hop count but answer at different depths learn their own weighting. Every query also
 * trains the shared weighting, which is a class's starting point. */
int32_t rgdb_engine_query_hinted_class(const RgdbHandle *engine, const RgdbScored *seeds, size_t n_seeds,
                                       const RgdbQueryParams *params, uint32_t hop_hint, uint32_t profile_class,
                                       RgdbScored **out, size_t *out_len, uint64_t *out_query_id);

/* One explained target: its strongest single path from a seed. Its hops are
 * hops[first_hop .. first_hop + n_hops] of the hop array returned alongside (0 hops: the target is a seed). */
typedef struct {
    uint32_t target;
    uint32_t seed;
    float mass;         /* what this one path delivers: a share of the node's score, not all of it */
    uint32_t first_hop;
    uint32_t n_hops;
} RgdbPath;

/* One hop of a path: the edge `relation` taken to arrive at `node`. */
typedef struct {
    uint32_t node;
    uint16_t relation;
} RgdbHop;

/* Why each target ranked: its strongest single typed path from a seed, under the engine's current relation
 * similarity. Targets no path reaches above params->min_intensity are left out, so pass a lower min_intensity
 * than the query used. On success (0) release both arrays with rgdb_paths_free. */
int32_t rgdb_engine_explain(const RgdbHandle *engine, const RgdbScored *seeds, size_t n_seeds,
                            const RgdbQueryParams *params, const uint32_t *targets, size_t n_targets,
                            RgdbPath **out_paths, size_t *out_n_paths, RgdbHop **out_hops, size_t *out_n_hops);
void rgdb_paths_free(RgdbPath *paths, size_t n_paths, RgdbHop *hops, size_t n_hops);

/* Two member nodes and how strongly the graph ties them (a < b). */
typedef struct {
    uint32_t a;
    uint32_t b;
    float weight;
    uint32_t count; /* evidence nodes behind the weight, plus one for a direct member-to-member edge */
} RgdbPair;

/* Roll the graph up to weighted pairs of `members` (the nodes an explore view draws). Every other node is
 * evidence: one whose out-edges reach m >= 2 members adds weight / (m - 1) to each pair; a direct edge between
 * two members adds 1. via (NULL / 0 = every relation) limits which relations tie a node to a member.
 * node_weights (NULL / 0 = all 1.0, else one per node) is what each node counts for; 0 removes it as member and
 * as evidence, which is how a caller applies visibility, a date window or its own weighting.
 * Heaviest first; top keeps that many (0 = all). On success (0) release *out with rgdb_pairs_free. */
int32_t rgdb_engine_aggregate(const RgdbHandle *engine, const uint32_t *members, size_t n_members,
                              const uint16_t *via, size_t n_via, const float *node_weights, size_t n_node_weights,
                              size_t top, RgdbPair **out, size_t *out_len);
void rgdb_pairs_free(RgdbPair *p, size_t len);

/* Report target as a good (signal > 0) or wrong (< 0) answer to query_id; the engine learns
 * relation transitions and per-hop depth weighting from it. 0 on success. */
int32_t rgdb_engine_feedback(const RgdbHandle *engine, uint64_t query_id, uint32_t target, float signal);

/* Write the learned state (relation transitions, per-hop depth weighting, reranker) to path plus the
 * path.depthprofile / path.reranker sidecars; the graph is not saved. 0 on success. */
int32_t rgdb_engine_save(const RgdbHandle *engine, const char *path);

/* Replace the learned state with what rgdb_engine_save wrote to path. The saved relation names must equal
 * the engine's, in order; the graph may differ (e.g. rebuilt from newer data). Similarity is rebuilt from the saved counts at once.
 * Feedback on queries made
 * before the restore is refused afterwards. On failure the engine is unchanged. 0 on success. */
int32_t rgdb_engine_restore(const RgdbHandle *engine, const char *path);

#ifdef __cplusplus
}
#endif
#endif /* RGDB_H */
