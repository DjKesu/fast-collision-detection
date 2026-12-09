#include <metal_stdlib>
using namespace metal;

constant uint INVALID_ID = 0xffffffffu;
constant uint CAND_STRIDE = 4u;
constant uint CAND_K = 4u;
constant uint HASH_SLOTS_VT = 8u;
constant float LOCAL_CREASE_R2 = 0.0024f * 0.0024f;

// Compile-time specializations bound by CollisionPipelines.swift:
//   0: kAlwaysHash  — hash is guaranteed active this substep (strips off-hash/CFL branches)
//   1: kRemap       — buffers are physically re-indexed in Morton order (permutes output & canonical EE IDs)
//   2: kCompactTopo — vertAdj8/vertGraph8/faceAdj4/edgeAdj8 are stored as Int16 signed deltas from self
constant bool kAlwaysHash  [[function_constant(0)]];
constant bool kRemap       [[function_constant(1)]];
constant bool kCompactTopo [[function_constant(2)]];

struct StMetalParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint maxVtPairs;
    uint maxEePairs;
    uint hashBuckets;
    uint hashMask;
    uint detectCount;
    float queryRadius;
    float localRestRadius;
    float invCellSize;
    float edgeParallelEps;
    uint facePatchCount;
    uint enablePatchCull;
    float invCellSizeE;
    uint doHash;            // 0 = off-hash (check doHashFlag), 1 = hash (stride=1), 2 = hash + save prevPos (stride>1)
    uint edgeProbePhase;
    uint cflSlot;           // Ping-pong CFL slot (detectCount & 1) avoiding a separate st_cfl_prepare kernel
    uint clearTg;           // Indirect hash-clear threadgroups written by st_cfl_check on fast motion
    uint forgetBuild;       // Non-zero when hashStride drops to 0: clear CFL & last-build state
};

// Per-step packed geometry. st_pack_insert_hash rewrites both arrays on every detect step, so a
// candidate evaluation is one contiguous fetch (three or two 16-byte rows) instead of an index
// load followed by scattered position gathers. Each row's w lane carries a vertex id, bit-cast
// and never used as a number: that keeps a row to a single load.
struct StFaceGeo { float4 a; float4 b; float4 c; };   // corner xyz | corner vertex id
struct StEdgeGeo { float4 p0; float4 p1; };           // endpoint xyz | endpoint vertex id
static_assert(sizeof(StFaceGeo) == 48 && sizeof(StEdgeGeo) == 32, "ST-kNN geometry record layout");

struct PatchWorldData {
    float4 loMinCos;
    float4 hiUnused;
    float4 nBar;
};

inline float3 readV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline void writeV3(device float* arr, uint idx, float3 p) {
    uint o = idx * 3u;
    arr[o] = p.x;
    arr[o + 1u] = p.y;
    arr[o + 2u] = p.z;
}

inline uint hashCell3(int3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) + (uint(c.y) * 19349663u) + (uint(c.z) * 83492791u);
    return h & mask;
}

// Coincident corners reduce a face to one segment (or a point).
inline bool collapsedTriDistSq(float3 a, float3 b, float3 c, float3 p, thread float& distSq) {
    bool abCollapsed = all(a == b);
    if (!abCollapsed && !all(a == c) && !all(b == c)) return false;

    float3 edge = abCollapsed ? c - a : b - a;
    float3 ap = p - a;
    float lenSq = dot(edge, edge);
    float t = lenSq > 0.0f ? saturate(dot(ap, edge) / lenSq) : 0.0f;
    float3 diff = ap - t * edge;
    distSq = dot(diff, diff);
    return true;
}

// Closest point on a triangle by Voronoi region (Ericson), written without data-dependent control
// flow. Each region's squared distance is formed by the same expression its early return would
// use, and the first matching region is selected, so the result is the one the early-return
// chain gives. Threads of one SIMD group land in different regions, which makes the group run
// every arm of a branchy version anyway.
inline float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float3 bp = p - b;
    float3 cp = p - c;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    float vc = d1 * d4 - d3 * d2;
    float vb = d5 * d2 - d1 * d6;
    float va = d3 * d6 - d5 * d4;
    float e43 = d4 - d3, e56 = d5 - d6;

    bool rA  = (d1 <= 0.0f) && (d2 <= 0.0f);
    bool rB  = (d3 >= 0.0f) && (d4 <= d3);
    bool rAB = (vc <= 0.0f) && (d1 >= 0.0f) && (d3 <= 0.0f);
    bool rC  = (d6 >= 0.0f) && (d5 <= d6);
    bool rAC = (vb <= 0.0f) && (d2 >= 0.0f) && (d6 <= 0.0f);
    bool rBC = (va <= 0.0f) && (e43 >= 0.0f) && (e56 >= 0.0f);

    // A region's quotient is only used when that region is selected; guard the others' divisors.
    float dAB = d1 - d3, dAC = d2 - d6, dBC = e43 + e56, dIn = va + vb + vc;
    float tAB = d1 / select(1.0f, dAB, dAB != 0.0f);
    float tAC = d2 / select(1.0f, dAC, dAC != 0.0f);
    float tBC = e43 / select(1.0f, dBC, dBC != 0.0f);
    float inv = 1.0f / select(1.0f, dIn, dIn != 0.0f);

    float3 toFace = ap - ab * (vb * inv) - ac * (vc * inv);
    float3 toBC = bp - tBC * (c - b);
    float3 toAC = ap - tAC * ac;
    float3 toAB = ap - tAB * ab;
    // Later selects take priority, matching the order of the early returns.
    float distSq = dot(toFace, toFace);
    distSq = select(distSq, dot(toBC, toBC), rBC);
    distSq = select(distSq, dot(toAC, toAC), rAC);
    distSq = select(distSq, dot(cp, cp), rC);
    distSq = select(distSq, dot(toAB, toAB), rAB);
    distSq = select(distSq, dot(bp, bp), rB);
    distSq = select(distSq, dot(ap, ap), rA);

    // Coincident corners (a face collapsed to a segment or a point) are rare: keep their exact path.
    float collapsedD2;
    if (collapsedTriDistSq(a, b, c, p, collapsedD2)) distSq = collapsedD2;
    return distSq;
}

inline float closestEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA,
                                       float3 p2, float3 d2, float e, float invE) {
    float3 r = p1 - p2;
    float f = dot(d2, r);
    float c = dot(d1, r);
    float b = dot(d1, d2);
    // |d1 x d2|^2 equals a*e - b*b, but the subtraction cancels for nearly parallel edges, and the
    // old absolute 1e-12 cutoff treated every pair within ~0.6 deg (1 cm edges) to ~2 deg (5 mm
    // edges) as parallel, overestimating their distance. Use the cross products, with a cutoff
    // relative to the edge lengths. (d2 x r).(d1 x d2) equals b*f - c*e.
    float3 n = cross(d1, d2);
    float denom = dot(n, n);
    float s = (denom > 1.0e-12f * a * e) ? saturate(dot(cross(d2, r), n) / denom) : 0.0f;
    float t = (b * s + f) * invE;
    if (t <= 0.0f) {
        t = 0.0f;
        s = saturate(-c * invA);
    } else if (t >= 1.0f) {
        t = 1.0f;
        s = saturate((b - c) * invA);
    }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

// ---------- Kept for compatibility ----------
kernel void st_patch_bounds(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device PatchWorldData* patchWorld [[buffer(3)]],
    device atomic_uint* activePatchCount [[buffer(4)]],
    uint fp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (fp == 0u && lid == 0u) atomic_store_explicit(&activePatchCount[0], 0u, memory_order_relaxed);
    if (fp >= u.facePatchCount) return;
    if (lid == 0u) {
        patchWorld[fp].loMinCos = float4(0.0f);
        patchWorld[fp].hiUnused = float4(0.0f);
        patchWorld[fp].nBar = float4(0.0f, 1.0f, 0.0f, 0.0f);
    }
}

kernel void st_patch_cull(
    constant StMetalParams& u [[buffer(0)]],
    device const PatchWorldData* patchWorld [[buffer(1)]],
    device const float4* patchRestBounds [[buffer(2)]],
    device uint* patchActive [[buffer(3)]],
    device atomic_uint* activePatchCount [[buffer(4)]],
    uint fp [[thread_position_in_grid]]
) {
    if (fp >= u.facePatchCount) return;
    patchActive[fp] = 1u;
    atomic_fetch_add_explicit(&activePatchCount[0], 1u, memory_order_relaxed);
}

// ---------- Kernel 0: Fused CFL Motion Check + Indirect-Args Write (+ Morton Pos Gather when kRemap) ----------
// Ping-pong CFL protocol: current substep reads/writes `slot = u.cflSlot` while thread 0 clears
// `next = 1 - slot` for the following substep, eliminating a dedicated st_cfl_prepare kernel and barrier.
kernel void st_cfl_check(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const float4* prevPos4 [[buffer(2)]],
    device atomic_uint* doHashFlag [[buffer(3)]],
    device atomic_uint* pairCounts [[buffer(4)]],
    device atomic_uint* indirectArgs [[buffer(5)]],
    device float* stPos [[buffer(6), function_constant(kRemap)]],
    device const uint* vertPerm [[buffer(7), function_constant(kRemap)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = u.cflSlot;
    if (v == 0u) {
        uint next = 1u - slot;
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&doHashFlag[next], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[next * 4u], 0u, memory_order_relaxed);
    }
    bool moved = false;
    if (v < u.vertexCount) {
        uint srcV = kRemap ? vertPerm[v] : v;
        float3 p = readV3(pos, srcV);
        if (kRemap) {
            writeV3(stPos, v, p);
        }
        float3 dp = p - prevPos4[v].xyz;
        moved = (dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius);
    }
    if (simd_any(moved) && lane == 0u) {
        atomic_store_explicit(&doHashFlag[slot], 1u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[slot * 4u], u.clearTg, memory_order_relaxed);
    }
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts (+ Morton Pos Gather when kRemap) ----------
kernel void st_clear_hash(
    constant StMetalParams& u [[buffer(0)]],
    device uint* faceHashCount [[buffer(1)]],
    device atomic_uint* pairCounts [[buffer(2)]],
    device atomic_uint* doHashFlag [[buffer(3)]],
    device atomic_uint* indirectArgs [[buffer(4)]],
    device const float* pos [[buffer(5), function_constant(kRemap)]],
    device float* stPos [[buffer(6), function_constant(kRemap)]],
    device const uint* vertPerm [[buffer(7), function_constant(kRemap)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot = u.cflSlot;
    if (gid == 0u) {
        uint next = 1u - slot;
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&doHashFlag[next], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[next * 4u], 0u, memory_order_relaxed);
        if (u.forgetBuild != 0u) {
            atomic_store_explicit(&doHashFlag[slot], 0u, memory_order_relaxed);
            atomic_store_explicit(&doHashFlag[2], 0u, memory_order_relaxed);
            atomic_store_explicit(&doHashFlag[3], 0u, memory_order_relaxed);
            atomic_store_explicit(&indirectArgs[slot * 4u], 0u, memory_order_relaxed);
        }
    }
    if (kRemap && gid < u.vertexCount) {
        writeV3(stPos, gid, readV3(pos, vertPerm[gid]));
    }
    if (u.doHash == 0u && atomic_load_explicit(&doHashFlag[slot], memory_order_relaxed) == 0u) return;
    uint idx = gid * 4u;
    if (idx + 3u < u.hashBuckets) {
        *(device uint4*)(faceHashCount + idx) = uint4(0u);
    } else {
        for (uint k = 0u; k < 4u; k++) {
            if (idx + k < u.hashBuckets) {
                faceHashCount[idx + k] = 0u;
            }
        }
    }
}

// Faces spanning more cells than this on one axis are filed in every cell their bounds touch,
// up to WIDE_FACE_MAX_CELLS cells (beyond that, centroid only). Those extra entries only take
// free slots (extra = true): they never displace a face filed under its own centroid.
constant int WIDE_FACE_SPAN = 2;
constant uint WIDE_FACE_MAX_CELLS = 4096u;

inline void fileFaceInBucket(uint f, uint h, uint detectCount,
                             device atomic_uint* faceHashCount, device uint* faceHashSlots, bool extra = false) {
    uint slot = atomic_fetch_add_explicit(&faceHashCount[h], 1u, memory_order_relaxed);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    } else if (!extra) {
        uint x = f ^ (detectCount * 2654435761u);
        x ^= x >> 16u;
        x *= 2246822519u;
        x ^= x >> 13u;
        uint r = x % (slot + 1u);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
    }
}

// ---------- Kernel 2: Per-Step Geometry Records + Lossy Rotating Direct-Slot Face Sampler ----------
// Dispatched on every step over max(faceCount, edgeCount) threads. The records are always
// rewritten; a face is filed in the hash only when this step refreshes it (u.doHash, or the
// CFL trigger in doHashFlag).
kernel void st_pack_insert_hash(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device atomic_uint* faceHashCount [[buffer(3)]],
    device uint* faceHashSlots [[buffer(4)]],
    device const uint* edges [[buffer(5)]],
    device StFaceGeo* faceGeo [[buffer(6)]],
    device StEdgeGeo* edgeGeo [[buffer(7)]],
    device uint* hashState [[buffer(8)]],   // [0..1] ping-pong CFL flags, [2] step of last build, [3] its 1/cell (bits)
    uint gid [[thread_position_in_grid]]
) {
    bool refresh = (u.doHash != 0u) || (hashState[u.cflSlot] != 0u);
    if (gid == 0u && refresh) {
        hashState[2] = u.detectCount;
        hashState[3] = as_type<uint>(u.invCellSize);
    }
    if (gid < u.edgeCount) {
        uint eo = gid * 2u;
        uint v0 = edges[eo], v1 = edges[eo + 1u];
        StEdgeGeo g;
        g.p0 = float4(readV3(pos, v0), as_type<float>(v0));
        g.p1 = float4(readV3(pos, v1), as_type<float>(v1));
        edgeGeo[gid] = g;
    }
    if (gid < u.faceCount) {
        uint f = gid;
        uint fo = f * 3u;
        uint la = faces[fo], lb = faces[fo + 1u], lc = faces[fo + 2u];
        float3 a = readV3(pos, la);
        float3 b = readV3(pos, lb);
        float3 c = readV3(pos, lc);
        StFaceGeo g;
        g.a = float4(a, as_type<float>(la));
        g.b = float4(b, as_type<float>(lb));
        g.c = float4(c, as_type<float>(lc));
        faceGeo[f] = g;

        if (!refresh) return;
        float3 cent = (a + b + c) * (1.0f / 3.0f);
        int3 cell = int3(floor(cent * u.invCellSize));
        // A face is filed under its centroid's cell. A face wider than WIDE_FACE_SPAN cells on
        // some axis would then be invisible from most of its own area (a coarse mesh over a fine
        // one, where the cell follows the fine mesh), so file it in every cell its bounds touch.
        int3 lo = int3(floor(min(a, min(b, c)) * u.invCellSize));
        int3 hi = int3(floor(max(a, max(b, c)) * u.invCellSize));
        int3 span = hi - lo + 1;
        bool wide = max(span.x, max(span.y, span.z)) > WIDE_FACE_SPAN
                 && uint(span.x) * uint(span.y) * uint(span.z) <= WIDE_FACE_MAX_CELLS;
        int3 c0 = wide ? lo : cell;
        int3 c1 = wide ? hi : cell;
        for (int z = c0.z; z <= c1.z; z++)
        for (int y = c0.y; y <= c1.y; y++)
        for (int x = c0.x; x <= c1.x; x++) {
            bool home = all(int3(x, y, z) == cell);
            fileFaceInBucket(f, hashCell3(int3(x, y, z), u.hashMask), u.detectCount, faceHashCount, faceHashSlots, !home);
        }
    }
}

// vertAdj8 stores direct mesh neighbors. vertGraph8 also includes propagation jumps.
struct DirectNeighbors {
    uint4 first;
    uint4 second;
};

inline bool isDirectNeighbor(uint target, thread const DirectNeighbors& ring) {
    return any(ring.first == target) || any(ring.second == target);
}

// 16-bit delta-compressed topology decoding (when kCompactTopo == true):
// Each entry stores `int16_t(neighbor - self)` with `-32768` (Int16.min) reserved as INVALID_ID.
inline uint decodeDelta16(short d, uint base) {
    return (d == -32768) ? INVALID_ID : uint(int(base) + int(d));
}

inline uint4 decodeDelta16x4(short4 d, uint base) {
    return select(uint4(int4(int(base)) + int4(d)), uint4(INVALID_ID), d == short4(-32768));
}

inline DirectNeighbors loadVertAdj8(device const uint* raw, uint v) {
    if (kCompactTopo) {
        device const short4* p = (device const short4*)raw;
        return DirectNeighbors{ decodeDelta16x4(p[v * 2u], v), decodeDelta16x4(p[v * 2u + 1u], v) };
    }
    return ((device const DirectNeighbors*)raw)[v];
}

inline uint loadAdj8Elem(device const uint* raw, uint baseIdx, uint k) {
    if (kCompactTopo) {
        short d = ((device const short*)raw)[baseIdx * 8u + k];
        return decodeDelta16(d, baseIdx);
    }
    return raw[baseIdx * 8u + k];
}

inline uint4 loadFaceAdj4(device const uint* raw, uint f) {
    if (kCompactTopo) {
        short4 d = ((device const short4*)raw)[f];
        return decodeDelta16x4(d, f);
    }
    return ((device const uint4*)raw)[f];
}

struct StTop4 {
    uint id0, id1, id2, id3;
    float d0, d1, d2, d3;

    inline void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    inline bool contains(uint id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    inline void insert(uint id, float dist2) {
        if (dist2 >= d3) return;
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = id;
                } else {
                    d1 = dist2; id1 = id;
                }
            } else {
                d2 = dist2; id2 = id;
            }
        } else {
            d3 = dist2; id3 = id;
        }
    }
};

struct StVtTop4 {
    uint id0, id1, id2, id3;
    float d0, d1, d2, d3;
    bool l0, l1, l2, l3;

    inline void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
        l0 = false; l1 = false; l2 = false; l3 = false;
    }

    inline bool contains(uint id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    inline void insert(uint id, float dist2, bool isLocal) {
        if (dist2 >= d3) return;
        if (dist2 < d2) {
            d3 = d2; id3 = id2; l3 = l2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1; l2 = l1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0; l1 = l0;
                    d0 = dist2; id0 = id; l0 = isLocal;
                } else {
                    d1 = dist2; id1 = id; l1 = isLocal;
                }
            } else {
                d2 = dist2; id2 = id; l2 = isLocal;
            }
        } else {
            d3 = dist2; id3 = id; l3 = isLocal;
        }
    }

    // CAGRA diversity-preserving slot 0: prioritize the closest non-local opposing-surface hit
    // in slot 0 so 1-seed Graph-JFA propagates opposing-sheet contacts across tight creases,
    // while keeping the closest remaining candidate (e.g. a 1-ring crease) in slot 1 for EE scatter.
    inline void promoteNonLocal() {
        if (id0 == INVALID_ID || !l0) return;
        if (id1 != INVALID_ID && !l1) {
            uint ti = id1; float td = d1; bool tl = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        } else if (id2 != INVALID_ID && !l2) {
            uint ti = id2; float td = d2; bool tl = l2;
            id2 = id1; d2 = d1; l2 = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        } else if (id3 != INVALID_ID && !l3) {
            uint ti = id3; float td = d3; bool tl = l3;
            id3 = id2; d3 = d2; l3 = l2;
            id2 = id1; d2 = d1; l2 = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        }
    }
};

inline void evalFaceCand(
    uint v, float3 p, thread const DirectNeighbors& ring, uint f,
    device const StFaceGeo* faceGeo,
    thread StVtTop4& top
) {
    if (top.d3 == 0.0f || f == INVALID_ID || top.contains(f)) return;
    const StFaceGeo g = faceGeo[f];
    uint la = as_type<uint>(g.a.w), lb = as_type<uint>(g.b.w), lc = as_type<uint>(g.c.w);
    if (v == la || v == lb || v == lc) return;
    float3 triLo = min(g.a.xyz, min(g.b.xyz, g.c.xyz));
    float3 triHi = max(g.a.xyz, max(g.b.xyz, g.c.xyz));
    float3 gap = max(max(p - triHi, triLo - p), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= top.d3) return;
    float d2 = triangleDistSq(g.a.xyz, g.b.xyz, g.c.xyz, p);
    if (d2 < top.d3) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        bool isLocal = isDirectNeighbor(la, ring) || isDirectNeighbor(lb, ring) || isDirectNeighbor(lc, ring);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return;
        top.insert(f, d2, isLocal);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const StFaceGeo* faceGeo [[buffer(2)]],
    device const uint* vertGraph8 [[buffer(3)]],
    device const uint* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint* vtCandIn [[buffer(7)]],
    device uint* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device float4* prevPos4 [[buffer(12)]],
    device const uint* doHashFlag [[buffer(13)]],
    device const uint* vertFace2 [[buffer(14)]],
    device uint* vtRevIn [[buffer(15)]],
    device atomic_uint* vtRevOut [[buffer(16)]],
    device const uint* vertAdj8 [[buffer(17)]],
    device const uint* vertPerm [[buffer(18), function_constant(kRemap)]],
    device const uint* facePerm [[buffer(19), function_constant(kRemap)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitF[CAND_K];
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.cflSlot];
        uint4 own = ((device const uint4*)vtCandIn)[v];
        uint4 rev = ((device uint4*)vtRevIn)[v];
        bool hasRev = any(rev != uint4(INVALID_ID));
        if (hasRev) {
            ((device uint4*)vtRevIn)[v] = uint4(INVALID_ID);
        }
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
            for (uint k = 0u; k < 6u; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv != INVALID_ID && vtCandIn[nv * CAND_STRIDE] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
            ((device uint4*)vtCandOut)[v] = uint4(INVALID_ID);
        } else {
            const DirectNeighbors ring = loadVertAdj8(vertAdj8, v);
            float3 p = readV3(pos, v);
            if (u.doHash == 2u || (!kAlwaysHash && effDoHash != 0u)) {
                prevPos4[v] = float4(p, 0.0f);
            }
            float trackR2 = u.queryRadius * u.queryRadius;

            StVtTop4 top;
            top.init(trackR2);

            // 1) Own temporal candidates
            evalFaceCand(v, p, ring, own.x, faceGeo, top);
            evalFaceCand(v, p, ring, own.y, faceGeo, top);
            evalFaceCand(v, p, ring, own.z, faceGeo, top);
            evalFaceCand(v, p, ring, own.w, faceGeo, top);

            // 1b) NN-Descent / CAGRA reverse-neighbor feedback (slots 0..2 non-local, slot 3 local crease)
            if (hasRev) {
                evalFaceCand(v, p, ring, rev.x, faceGeo, top);
                evalFaceCand(v, p, ring, rev.y, faceGeo, top);
                evalFaceCand(v, p, ring, rev.z, faceGeo, top);
                evalFaceCand(v, p, ring, rev.w, faceGeo, top);
            }

            // Supplement temporal propagation when no spatial hash is queried.
            for (uint k = 0u; k < 6u; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv == INVALID_ID) continue;
                uint4 seeds = ((device const uint4*)vtCandIn)[nv];
                if (seeds.x != INVALID_ID) {
                    evalFaceCand(v, p, ring, seeds.x, faceGeo, top);
                    if (!kAlwaysHash && effDoHash == 0u && seeds.y != INVALID_ID) {
                        evalFaceCand(v, p, ring, seeds.y, faceGeo, top);
                    }
                }
            }

            // 3) Lossy 8-slot rotating unrolled 2x2x2 spatial sampler on 0,2,4; 100% hash-free on 1,3 unless CFL triggers!
            if ((kAlwaysHash || effDoHash != 0u) && top.d3 > 0.0f) {
                float invC = u.invCellSize;
                int3 c0 = int3(floor(p * invC - 0.5f));
                for (int dz = 0; dz <= 1; dz++) {
                    for (int dy = 0; dy <= 1; dy++) {
                        for (int dx = 0; dx <= 1; dx++) {
                            if (top.d3 == 0.0f) break;
                            uint h = hashCell3(c0 + int3(dx, dy, dz), u.hashMask);
                            uint cnt = faceHashCount[h];
                            if (cnt == 0u) continue;
                            // Fetch low 4 slots first; only fetch high 4 slots when cnt > 4.
                            const uint4 slotsLo = ((device const uint4*)faceHashSlots)[h * 2u];
                            evalFaceCand(v, p, ring, slotsLo.x, faceGeo, top);
                            if (cnt > 1u) evalFaceCand(v, p, ring, slotsLo.y, faceGeo, top);
                            if (cnt > 2u) evalFaceCand(v, p, ring, slotsLo.z, faceGeo, top);
                            if (cnt > 3u) evalFaceCand(v, p, ring, slotsLo.w, faceGeo, top);
                            if (cnt > 4u && top.d3 > 0.0f) {
                                const uint4 slotsHi = ((device const uint4*)faceHashSlots)[h * 2u + 1u];
                                evalFaceCand(v, p, ring, slotsHi.x, faceGeo, top);
                                if (cnt > 5u) evalFaceCand(v, p, ring, slotsHi.y, faceGeo, top);
                                if (cnt > 6u) evalFaceCand(v, p, ring, slotsHi.z, faceGeo, top);
                                if (cnt > 7u) evalFaceCand(v, p, ring, slotsHi.w, faceGeo, top);
                            }
                        }
                    }
                }
            }

            // Best-first frontier: top.id0..id3 are already sorted by distance, so the first
            // unexpanded entry is always the closest unexpanded Top-4 face.
            uint expansions = uint(top.id0 != INVALID_ID) + uint(top.id1 != INVALID_ID)
                            + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
            uint4 expanded = uint4(INVALID_ID);
            for (uint j = 0u; j < expansions; j++) {
                uint seed = INVALID_ID;
                if (top.id0 != INVALID_ID && !any(expanded == top.id0)) seed = top.id0;
                else if (top.id1 != INVALID_ID && !any(expanded == top.id1)) seed = top.id1;
                else if (top.id2 != INVALID_ID && !any(expanded == top.id2)) seed = top.id2;
                else if (top.id3 != INVALID_ID && !any(expanded == top.id3)) seed = top.id3;
                if (seed == INVALID_ID) break;
                expanded[j] = seed;
                const uint4 adjacent = loadFaceAdj4(faceAdj4, seed);
                evalFaceCand(v, p, ring, adjacent.x, faceGeo, top);
                evalFaceCand(v, p, ring, adjacent.y, faceGeo, top);
                evalFaceCand(v, p, ring, adjacent.z, faceGeo, top);
                evalFaceCand(v, p, ring, adjacent.w, faceGeo, top);
            }
            top.promoteNonLocal();

            ((device uint4*)vtCandOut)[v] = uint4(top.id0, top.id1, top.id2, top.id3);

            // 5) Diversity-preserving NN-Descent / CAGRA reverse-neighbor scatter:
            if (top.id0 != INVALID_ID) {
                uint2 vf = ((device const uint2*)vertFace2)[v];
                uint myF0 = vf.x;
                if (myF0 != INVALID_ID) {
                    uint myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                    uint baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                    uint nlDone = 0u;
                    uint nlSlot = baseSlot;
                    uint corner = (v + u.detectCount) % 3u;
                    uint ids[4] = { top.id0, top.id1, top.id2, top.id3 };
                    bool locs[4] = { top.l0, top.l1, top.l2, top.l3 };
                    for (uint k = 0u; k < CAND_K; k++) {
                        uint fk = ids[k];
                        if (fk == INVALID_ID) continue;
                        const uint3 fv = uint3(as_type<uint>(faceGeo[fk].a.w), as_type<uint>(faceGeo[fk].b.w), as_type<uint>(faceGeo[fk].c.w));
                        if (!locs[k]) {
                            if (nlDone == 0u) {
                                uint s0 = baseSlot;
                                uint s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                                uint s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                                atomic_store_explicit(&vtRevOut[fv.x * 4u + s0], myF0, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[fv.y * 4u + s1], myF1, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[fv.z * 4u + s2], myF0, memory_order_relaxed);
                                nlSlot = s1;
                            } else {
                                uint tv = fv[corner];
                                atomic_store_explicit(&vtRevOut[tv * 4u + nlSlot], (nlDone & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                                nlSlot = (nlSlot == 2u) ? 0u : (nlSlot + 1u);
                                corner = (corner == 2u) ? 0u : (corner + 1u);
                            }
                            nlDone++;
                        } else {
                            uint fa = fv.x, fb = fv.y, fc = fv.z;
                            uint oppV = !isDirectNeighbor(fa, ring) ? fa : (!isDirectNeighbor(fb, ring) ? fb : (!isDirectNeighbor(fc, ring) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomic_store_explicit(&vtRevOut[oppV * 4u + 3u], ((k + u.detectCount) & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                            }
                        }
                    }
                }
            }
            if (top.id0 != INVALID_ID) emitF[emitCnt++] = top.id0;
            if (top.id1 != INVALID_ID) emitF[emitCnt++] = top.id1;
            if (top.id2 != INVALID_ID) emitF[emitCnt++] = top.id2;
            if (top.id3 != INVALID_ID) emitF[emitCnt++] = top.id3;
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[0], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
        uint outV = (kRemap && maxW > 0u) ? vertPerm[v] : v;
        for (uint k = 0u; k < maxW; k++) {
            vtPairV[dst + k] = outV;
            vtPairF[dst + k] = kRemap ? facePerm[emitF[k]] : emitF[k];
        }
    }
}

// Evaluates one candidate edge `oe` for query edge `e`.
// When Morton re-indexing is active (`kRemap`), canonical ownership MUST compare external edge IDs
// (`edgePerm[oe] > extE`) rather than Morton IDs so each pair is owned by the exact same edge's Top-4 budget.
inline void evalEdgeCand(
    uint extE, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread const DirectNeighbors& adjU0, thread const DirectNeighbors& adjU1, uint oe,
    device const StEdgeGeo* edgeGeo, device const uint* edgePerm,
    thread StTop4& top
) {
    if (top.d3 == 0.0f || oe == INVALID_ID) return;
    uint extOe = kRemap ? edgePerm[oe] : oe;
    if (extOe <= extE || top.contains(oe)) return;
    const StEdgeGeo g = edgeGeo[oe];
    uint v0 = as_type<uint>(g.p0.w), v1 = as_type<uint>(g.p1.w);
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
    float3 q0 = g.p0.xyz;
    float3 q1 = g.p1.xyz;
    float3 d2 = q1 - q0;
    float3 gap = max(max(loP - max(q0, q1), min(q0, q1) - hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= top.d3) return;
    float eLenSq = dot(d2, d2);
    float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < top.d3) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        if (dist2 >= LOCAL_CREASE_R2 &&
            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return;
        top.insert(oe, dist2);
    }
}

// ---------- Kernel 4: VT-Face-Derived + Spatio-Temporal Graph-JFA EE Propagation (Zero Edge Hash!) ----------
kernel void st_prop_ee(
    constant StMetalParams& u [[buffer(0)]],
    device const StEdgeGeo* edgeGeo [[buffer(1)]],
    device const uint* edgeAdj8 [[buffer(3)]],
    device const uint* vtCandOut [[buffer(4)]],
    device const uint* faceEdges [[buffer(5)]],
    device const uint* eeCandIn [[buffer(6)]],
    device uint* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const uint* vertAdj8 [[buffer(11)]],
    device const uint* faceHashCount [[buffer(12)]],
    device const uint* faceHashSlots [[buffer(13)]],
    device const uint* doHashFlag [[buffer(14)]],
    device uint* eeRevIn [[buffer(15)]],
    device atomic_uint* eeRevOut [[buffer(16)]],
    device const uint* edgePerm [[buffer(17), function_constant(kRemap)]],
    uint e [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitE[CAND_K];
    uint emitCnt = 0u;

    if (e < u.edgeCount) {
        uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.cflSlot];
        const StEdgeGeo self = edgeGeo[e];
        uint u0 = as_type<uint>(self.p0.w);
        uint u1 = as_type<uint>(self.p1.w);
        uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
        uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
        uint4 own = ((device const uint4*)eeCandIn)[e];
        uint4 revE = ((device uint4*)eeRevIn)[e];
        bool hasRevE = any(revE != uint4(INVALID_ID));
        if (hasRevE) {
            ((device uint4*)eeRevIn)[e] = uint4(INVALID_ID);
        }
        bool hasSeed = own.x != INVALID_ID || vt0.x != INVALID_ID || vt1.x != INVALID_ID || hasRevE;
        if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
            for (uint k = 0u; k < 6u; k++) {
                uint ne = loadAdj8Elem(edgeAdj8, e, k);
                if (ne == INVALID_ID) break;
                if (eeCandIn[ne * CAND_STRIDE] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }
        // On hash steps an edge with no seeds still runs: step 3b below can find it a first candidate.
        if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
            ((device uint4*)eeCandOut)[e] = uint4(INVALID_ID);
        } else {
            float3 p0 = self.p0.xyz;
            float3 p1 = self.p1.xyz;
            float3 d1 = p1 - p0;
            float aLenSq = dot(d1, d1);
            float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
            float3 loP = min(p0, p1);
            float3 hiP = max(p0, p1);
            float trackR2 = u.queryRadius * u.queryRadius;

            const DirectNeighbors adjU0 = loadVertAdj8(vertAdj8, u0);
            const DirectNeighbors adjU1 = loadVertAdj8(vertAdj8, u1);
            uint extE = kRemap ? edgePerm[e] : e;

            StTop4 top;
            top.init(trackR2);

            // 1) Own temporal candidates
            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, edgeGeo, edgePerm, top);
            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, edgeGeo, edgePerm, top);
            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, edgeGeo, edgePerm, top);
            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, edgeGeo, edgePerm, top);

            // Keep the closest seed. Rotate the other probe through the retained slots.
            uint secondarySlot = 1u + u.edgeProbePhase % 3u;
            for (uint k = 0u; k < 6u; k++) {
                uint ne = loadAdj8Elem(edgeAdj8, e, k);
                if (ne == INVALID_ID) break;
                uint4 seeds = ((device const uint4*)eeCandIn)[ne];
                if (seeds.x == INVALID_ID) continue;
                uint secondary = seeds[secondarySlot];
                if (secondary == INVALID_ID) secondary = seeds.y;
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, seeds.x, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, edgeGeo, edgePerm, top);
            }

            // 3) VT-Face-Derived EE
            uint candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
            uint eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
            bool sentReverse = false;
            for (uint i = 0u; i < 8u; i++) {
                uint f = candFaces[i];
                if (f == INVALID_ID) continue;
                bool dup = false;
                for (uint j = 0u; j < i; j++) {
                    if (candFaces[j] == f) { dup = true; break; }
                }
                if (dup) continue;
                uint feBase = f * 3u;
                for (uint k = 0u; k < 3u; k++) {
                    uint fe = faceEdges[feBase + k];
                    uint extFe = kRemap ? edgePerm[fe] : fe;
                    if (extFe < extE) {
                        sentReverse = true;
                        atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);
                    } else {
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, top);
                    }
                }
            }

            // 3b) Spatial probe at the owner
            bool openSlot = top.d3 == trackR2;
            bool longEdge = aLenSq > 4.0f * trackR2;
            bool freshProbe = (kAlwaysHash || effDoHash != 0u) && (openSlot || sentReverse || longEdge);
            bool reuseProbe = !kAlwaysHash && effDoHash == 0u && longEdge &&
                              u.detectCount - doHashFlag[2] == 1u && doHashFlag[3] != 0u;
            if (freshProbe || reuseProbe) {
                float invC = reuseProbe ? as_type<float>(doHashFlag[3]) : u.invCellSize;
                uint probes = reuseProbe ? 2u : 1u;
                uint lastBucket = INVALID_ID;
                for (uint j = 0u; j < probes; j++) {
                    float3 cellPos = reuseProbe ? (p0 + (0.25f + 0.5f * float(j)) * d1) * invC
                                                : (p0 + p1) * (0.5f * invC);
                    uint h = hashCell3(int3(floor(cellPos)), u.hashMask);
                    if (h == lastBucket) continue;
                    lastBucket = h;
                    uint cnt = min(faceHashCount[h], HASH_SLOTS_VT);
                    for (uint s = 0u; s < cnt; s++) {
                        uint feBase = faceHashSlots[h * 8u + s] * 3u;
                        for (uint k = 0u; k < 3u; k++) {
                            uint fe = faceEdges[feBase + k];
                            uint extFe = kRemap ? edgePerm[fe] : fe;
                            if (extFe < extE) {
                                if (freshProbe && openSlot) {
                                    atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e, memory_order_relaxed);
                                }
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, top);
                            }
                        }
                    }
                }
            }

            // Center-to-tip first-frame crossing recovery on empty long edges
            if (freshProbe && longEdge && top.id0 == INVALID_ID) {
                const float3 midpoint = (p0 + p1) * (0.5f * u.invCellSize);
                int3 home = int3(floor(midpoint));
                for (uint j = 1u; j < 27u && top.id0 == INVALID_ID; ++j) {
                    int3 digit = int3(j % 3u, (j / 3u) % 3u, j / 9u);
                    int3 cell = home + select(digit, int3(-1), digit == 2);
                    uint h = hashCell3(cell, u.hashMask);
                    uint count = min(faceHashCount[h], HASH_SLOTS_VT);
                    for (uint s = 0u; s < count; ++s) {
                        uint base = faceHashSlots[h * 8u + s] * 3u;
                        for (uint k = 0u; k < 3u; ++k) {
                            uint fe = faceEdges[base + k];
                            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, top);
                        }
                    }
                }
            }

            // 3c) NN-Descent / CAGRA reverse-neighbor feedback
            if (hasRevE) {
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.x, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.y, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.z, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.w, edgeGeo, edgePerm, top);
            }

            // 4) Post-JFA 1-ring edge expansion around the closest edge (top.id0) and a rotating other Top-4 entry
            uint seedA = top.id0;
            uint rot = u.edgeProbePhase % 3u;
            uint seedB = (rot == 0u) ? top.id1 : ((rot == 1u) ? top.id2 : top.id3);
            if (seedB == INVALID_ID) seedB = seedA;
            uint slotBase = 2u * u.edgeProbePhase;
            if (seedA != INVALID_ID) {
                for (uint k = 0u; k < 4u; k++) {
                    uint seed = (k < 2u) ? seedA : seedB;
                    uint slot = (k + slotBase) & 7u;
                    uint ne = loadAdj8Elem(edgeAdj8, seed, slot);
                    if (ne == INVALID_ID) continue;
                    uint extNe = kRemap ? edgePerm[ne] : ne;
                    if (extNe < extE) {
                        atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);
                    } else {
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                    }
                }
            }

            ((device uint4*)eeCandOut)[e] = uint4(top.id0, top.id1, top.id2, top.id3);
            if (top.id0 != INVALID_ID) emitE[emitCnt++] = top.id0;
            if (top.id1 != INVALID_ID) emitE[emitCnt++] = top.id1;
            if (top.id2 != INVALID_ID) emitE[emitCnt++] = top.id2;
            if (top.id3 != INVALID_ID) emitE[emitCnt++] = top.id3;
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[1], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
        uint outE = (kRemap && maxW > 0u) ? edgePerm[e] : e;
        for (uint k = 0u; k < maxW; k++) {
            eePair0[dst + k] = outE;
            eePair1[dst + k] = kRemap ? edgePerm[emitE[k]] : emitE[k];
        }
    }
}
