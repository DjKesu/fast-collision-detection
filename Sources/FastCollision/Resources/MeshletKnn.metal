#include <metal_stdlib>
using namespace metal;

#define MS_INVALID_ID         0xFFFFFFFFu
#define MS_LOCAL_BIT          0x80000000u
#define MS_ID_MASK            0x7FFFFFFFu
#define MS_MAX_FACES          32u
#define MS_MAX_VERTS          32u
#define MS_SG_PER_TG          2u
#define MS_CAND_CAP           64u
#define MS_DISC_STRIDE        6u
#define MS_CREASE_R            0.0024f
#define MS_CREASE_R2           (MS_CREASE_R * MS_CREASE_R)
#define MS_CFL_STEP_SCALE_SQ   (0.55f * 0.55f)  // per-step displacement threshold
#define MS_CFL_CUM_SCALE_SQ    (1.25f * 1.25f)  // cumulative displacement threshold
#define MS_EE_REVGATE_SCALE_SQ (0.58f * 0.58f)  // bilateral reverse-scatter AABB gap gate
#define MS_SLAB_INV_SCALE     (1.0f / 127.0f)

constant bool kReuseScatter [[function_constant(0)]];
constant bool kHasLongEdges [[function_constant(1)]];

struct MeshletParams {
    uint  vertexCount;
    uint  faceCount;
    uint  edgeCount;
    uint  meshletCount;
    uint  queryClusterCount;
    uint  longEdgeCount;
    uint  maxVtPairs;
    uint  maxEePairs;
    float queryRadiusSq;
    uint  flagSlot;
    uint  stepIdx;
    uint  vTgCount;
    uint  leafTgCount;
    uint  vtTgCount;
    uint  reuseVtTgCount;
    uint  eeTgCount;
    uint  longTgCount;
    uint  pad0;
};

struct MeshletDirectNeighbors {
    uint4 first, second;
};

struct MeshletVertLocalMask {
    uint m0, m1;
    uint inc0, ring0;
    uint inc1, ring1;
};

// 4-wide FP16 triangle AABB slab (48 bytes / 4 faces) for spherical distance culling.
struct MeshletTriBox4 {
    half4 minX, minY, minZ;
    half4 maxX, maxY, maxZ;
};

// 32-wide FP16 AABB slab (384 bytes / 32 boxes) shared by MeshletBox32 and SuperBox32.
struct MeshletBox32 {
    half minX[32], minY[32], minZ[32];
    half maxX[32], maxY[32], maxZ[32];
};

// 32-wide conservative oriented-slab SAT bounds (256 bytes / 32 meshlets = 8B/meshlet).
struct MeshletSlab32 {
    char nx[32], ny[32], nz[32], pad[32];
    half sMin[32], sMax[32];
};

struct Top4 {
    uint  b0, b1, b2, b3;
    float d0, d1, d2, d3;
    float worst;
};

// ============================================================================
// Geometry, Quantization, Slab SAT & Top-4 Primitives
// ============================================================================
inline float3 msReadV3(device const float* pos, uint idx) {
    uint off = idx * 3u;
    return float3(pos[off], pos[off + 1u], pos[off + 2u]);
}

inline half3 msRoundDownHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v - max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) > v);
}

inline half3 msRoundUpHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v + max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) < v);
}

inline half msRoundDownHalf(float v) {
    half h = half(v);
    return (float(h) > v) ? half(v - max(abs(v) * 1.0e-3f, 6.2e-5f)) : h;
}

inline half msRoundUpHalf(float v) {
    half h = half(v);
    return (float(h) < v) ? half(v + max(abs(v) * 1.0e-3f, 6.2e-5f)) : h;
}

inline void msStoreBox32(device MeshletBox32* boxes, uint idx, float3 lo, float3 hi) {
    uint blk = idx >> 5u, sl = idx & 31u;
    half3 loH = msRoundDownHalf3(lo), hiH = msRoundUpHalf3(hi);
    boxes[blk].minX[sl] = loH.x; boxes[blk].minY[sl] = loH.y; boxes[blk].minZ[sl] = loH.z;
    boxes[blk].maxX[sl] = hiH.x; boxes[blk].maxY[sl] = hiH.y; boxes[blk].maxZ[sl] = hiH.z;
}

inline half4 msShuffleHalf4(half v, ushort baseL) {
    return half4(
        simd_shuffle(v, baseL),
        simd_shuffle(v, ushort(baseL + 1u)),
        simd_shuffle(v, ushort(baseL + 2u)),
        simd_shuffle(v, ushort(baseL + 3u))
    );
}

inline half4 msTriBoxDistSq4(MeshletTriBox4 tb, half3 lo, half3 hi) {
    half4 gx = max(max(tb.minX - hi.x, lo.x - tb.maxX), half4(0.0h));
    half4 gy = max(max(tb.minY - hi.y, lo.y - tb.maxY), half4(0.0h));
    half4 gz = max(max(tb.minZ - hi.z, lo.z - tb.maxZ), half4(0.0h));
    return fma(gx, gx, fma(gy, gy, gz * gz));
}

inline uint msMask4(half4 d, half thresh) {
    return uint(d.x <= thresh) | (uint(d.y <= thresh) << 1u)
         | (uint(d.z <= thresh) << 2u) | (uint(d.w <= thresh) << 3u);
}

// Conservative oriented-slab squared-distance test for a segment (a0, a1) against meshlet m's slab.
inline bool msSlabSegHitSq(device const MeshletSlab32* slabs, uint blk, uint sl, float3 a0, float3 a1, float maxD2) {
    if (slabs[blk].pad[sl] == 0) return true;
    float3 n = float3(float(slabs[blk].nx[sl]), float(slabs[blk].ny[sl]), float(slabs[blk].nz[sl])) * MS_SLAB_INV_SCALE;
    float sMin = float(slabs[blk].sMin[sl]);
    float sMax = float(slabs[blk].sMax[sl]);
    float p0 = dot(n, a0), p1 = dot(n, a1);
    float lo = min(p0, p1), hi = max(p0, p1);
    float d = max(0.0f, max(sMin - hi, lo - sMax) - 1.0e-4f);
    return (d * d) <= maxD2;
}

// Conservative oriented-slab squared-distance test for a cluster AABB (cMid, cHalf) against meshlet m's slab.
inline bool msSlabBoxHitSq(device const MeshletSlab32* slabs, uint blk, uint sl, float3 cMid, float3 cHalf, float maxD2) {
    if (slabs[blk].pad[sl] == 0) return true;
    float3 n = float3(float(slabs[blk].nx[sl]), float(slabs[blk].ny[sl]), float(slabs[blk].nz[sl])) * MS_SLAB_INV_SCALE;
    float sMin = float(slabs[blk].sMin[sl]);
    float sMax = float(slabs[blk].sMax[sl]);
    float center = dot(n, cMid);
    float rad = dot(abs(n), cHalf);
    float d = max(0.0f, max(sMin - (center + rad), (center - rad) - sMax) - 1.0e-4f);
    return (d * d) <= maxD2;
}

inline uint msLane4(uint4 v, uint k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

inline Top4 msTop4Empty(float r2) {
    Top4 t;
    t.b0 = MS_INVALID_ID; t.b1 = MS_INVALID_ID; t.b2 = MS_INVALID_ID; t.b3 = MS_INVALID_ID;
    t.d0 = r2; t.d1 = r2; t.d2 = r2; t.d3 = r2; t.worst = r2;
    return t;
}

inline bool msTop4Contains(thread const Top4& t, uint id) {
    return ((t.b0 & MS_ID_MASK) == id) || ((t.b1 & MS_ID_MASK) == id) ||
           ((t.b2 & MS_ID_MASK) == id) || ((t.b3 & MS_ID_MASK) == id);
}

inline void msTop4Insert(thread Top4& t, uint id, float d) {
    if (t.d0 >= t.d1 && t.d0 >= t.d2 && t.d0 >= t.d3)      { t.b0 = id; t.d0 = d; }
    else if (t.d1 >= t.d2 && t.d1 >= t.d3)                 { t.b1 = id; t.d1 = d; }
    else if (t.d2 >= t.d3)                                 { t.b2 = id; t.d2 = d; }
    else                                                   { t.b3 = id; t.d3 = d; }
    t.worst = max(max(t.d0, t.d1), max(t.d2, t.d3));
}

inline void msTop4PromoteBest(thread Top4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
}

inline void msTop4PromoteTop2(thread Top4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
}

inline void msPromoteDiverseSlot0(thread Top4& t, float r2) {
    msTop4PromoteTop2(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 1u)      { uint tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
    }
    // Also ensure slot 1 is the closest non-local remaining face when available (for top-2 VT-derived EE).
    if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) != 0u) {
        uint bestNl = 0u;
        float bestD = r2;
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 2u)      { uint tb = t.b1; t.b1 = t.b2; t.b2 = tb; float td = t.d1; t.d1 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint tb = t.b1; t.b1 = t.b3; t.b3 = tb; float td = t.d1; t.d1 = t.d3; t.d3 = td; }
    }
}

inline uint4 msTop4Pack(thread const Top4& t) { return uint4(t.b0, t.b1, t.b2, t.b3); }

inline bool msVertAdjContainsPair(device const void* rawAdj, uint selfV, uint t0, uint t1) {
    MeshletDirectNeighbors a = reinterpret_cast<device const MeshletDirectNeighbors*>(rawAdj)[selfV];
    return any(a.first == t0) || any(a.second == t0) || any(a.first == t1) || any(a.second == t1);
}

inline MeshletDirectNeighbors msLoadVertAdj8(device const void* rawAdj, uint selfV) {
    return reinterpret_cast<device const MeshletDirectNeighbors*>(rawAdj)[selfV];
}

inline bool msAdjContains(thread const MeshletDirectNeighbors& adj, uint v) {
    return any(adj.first == v) || any(adj.second == v);
}

inline bool msIsLocalFace(uint ra, uint rb, uint rc, thread const MeshletDirectNeighbors& adj0) {
    return msAdjContains(adj0, ra) || msAdjContains(adj0, rb) || msAdjContains(adj0, rc);
}

inline bool msIsLocalFaceLazy(device const void* rawAdj, uint selfV, uint ra, uint rb, uint rc) {
    MeshletDirectNeighbors a = reinterpret_cast<device const MeshletDirectNeighbors*>(rawAdj)[selfV];
    return msIsLocalFace(ra, rb, rc, a);
}

inline void msEmitSimdPairs(
    uint lane, uint cnt,
    uint a0, uint b0, uint a1, uint b1, uint a2, uint b2, uint a3, uint b3,
    uint maxPairs, device atomic_uint* pairCount, device uint* outA, device uint* outB
) {
    uint total = simd_sum(cnt);
    if (total == 0u) return;
    uint off = simd_prefix_exclusive_sum(cnt);
    uint base = (lane == 0u) ? atomic_fetch_add_explicit(pairCount, total, memory_order_relaxed) : 0u;
    base = simd_broadcast_first(base);
    uint dst = base + off;
    if (cnt > 0u && dst      < maxPairs) { outA[dst]      = a0; outB[dst]      = b0; }
    if (cnt > 1u && dst + 1u < maxPairs) { outA[dst + 1u] = a1; outB[dst + 1u] = b1; }
    if (cnt > 2u && dst + 2u < maxPairs) { outA[dst + 2u] = a2; outB[dst + 2u] = b2; }
    if (cnt > 3u && dst + 3u < maxPairs) { outA[dst + 3u] = a3; outB[dst + 3u] = b3; }
}

inline bool msCollapsedTriDistSq(float3 a, float3 b, float3 c, float3 p, thread float& distSq) {
    bool abCollapsed = all(a == b);
    if (!abCollapsed && !all(a == c) && !all(b == c)) return false;
    float3 edge = abCollapsed ? (c - a) : (b - a);
    float3 ap = p - a;
    float lenSq = dot(edge, edge);
    float t = lenSq > 0.0f ? saturate(dot(ap, edge) / lenSq) : 0.0f;
    float3 diff = ap - t * edge;
    distSq = dot(diff, diff);
    return true;
}

inline float msTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float maxD2) {
    float3 ap = p - a, ab = b - a, ac = c - a;
    float3 n = cross(ab, ac);
    float nn = dot(n, n);
    if (nn <= 0.0f) {
        float collapsedD2;
        if (msCollapsedTriDistSq(a, b, c, p, collapsedD2)) return collapsedD2;
    }
    float dPlane = dot(ap, n);
    if (dPlane * dPlane > maxD2 * nn) return 1.0e20f;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 d = ap - ab * (d1 / (d1 - d3));
        return dot(d, d);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 d = ap - ac * (d2 / (d2 - d6));
        return dot(d, d);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float3 d = bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        return dot(d, d);
    }
    if (nn > 0.0f) return (dPlane * dPlane) / nn;
    float invD = 1.0f / (va + vb + vc);
    float3 d = ap - ab * (vb * invD) - ac * (vc * invD);
    return dot(d, d);
}

// ============================================================================
// Kernel 0: One-time private state initialization after reset
// ============================================================================
kernel void ms_clear_init(
    constant MeshletParams& u [[buffer(0)]],
    device uint4* vtA [[buffer(1)]],
    device uint4* vtB [[buffer(2)]],
    device uint4* eeA [[buffer(3)]],
    device uint4* eeB [[buffer(4)]],
    device uint4* revA [[buffer(5)]],
    device uint4* revB [[buffer(6)]],
    device uint* eeLongCnt [[buffer(7)]],
    device uint* doDiscFlag [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < u.vertexCount) {
        vtA[tid] = uint4(MS_INVALID_ID);
        vtB[tid] = uint4(MS_INVALID_ID);
    }
    if (tid < u.edgeCount) {
        eeA[tid] = uint4(MS_INVALID_ID);
        eeB[tid] = uint4(MS_INVALID_ID);
        revA[tid] = uint4(MS_INVALID_ID);
        revB[tid] = uint4(MS_INVALID_ID);
        if (u.longEdgeCount > 0u) eeLongCnt[tid] = 0u;
    }
    if (tid < 8u) doDiscFlag[tid] = 0u;
}

// ============================================================================
// Kernel 1: Gather reordered positions & evaluate CFL displacement trigger
// ============================================================================
kernel void ms_gather_pos_cfl(
    constant MeshletParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* reordToOrigV [[buffer(2)]],
    device float4* pos4Out [[buffer(3)]],
    device const float4* prevPos4 [[buffer(4)]],
    device atomic_uint* doDiscFlag [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* indirectArgs [[buffer(7)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bool forceDisc = false;
    if (tgId == 0u && lid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&doDiscFlag[u.flagSlot ^ 1u], 0u, memory_order_relaxed);
        atomic_store_explicit(&doDiscFlag[2u + (u.flagSlot ^ 1u)], 0u, memory_order_relaxed);
        if (u.stepIdx == 0u) {
            forceDisc = true;
            atomic_store_explicit(&doDiscFlag[2u + u.flagSlot], 0u, memory_order_relaxed);
            atomic_store_explicit(&doDiscFlag[4], 0u, memory_order_relaxed);
        } else {
            uint s = atomic_load_explicit(&doDiscFlag[4], memory_order_relaxed) + 1u;
            atomic_store_explicit(&doDiscFlag[4], s, memory_order_relaxed);
            if (s >= MS_DISC_STRIDE) forceDisc = true;
        }
    }

    uint rv = tgId * 256u + lid;
    bool fast = false;
    if (rv < u.vertexCount) {
        float3 p = msReadV3(pos, reordToOrigV[rv]);
        if (u.stepIdx != 0u) {
            float3 dpStep = p - pos4Out[rv].xyz;
            float3 dpCum  = p - prevPos4[rv].xyz;
            fast = (dot(dpStep, dpStep) > u.queryRadiusSq * MS_CFL_STEP_SCALE_SQ) ||
                   (dot(dpCum, dpCum)   > u.queryRadiusSq * MS_CFL_CUM_SCALE_SQ);
        }
        pos4Out[rv] = float4(p, 0.0f);
    }

    threadgroup uint sFast[8];
    if (lane == 0u) sFast[sgId] = simd_any(fast) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint anyF = (forceDisc ? 1u : 0u)
                  | sFast[0] | sFast[1] | sFast[2] | sFast[3] | sFast[4] | sFast[5] | sFast[6] | sFast[7];
        uint addVal = 1u + ((anyF != 0u) ? 65536u : 0u);
        uint total = atomic_fetch_add_explicit(&doDiscFlag[5], addVal, memory_order_relaxed) + addVal;
        if ((total & 0xFFFFu) == u.vTgCount) {
            atomic_store_explicit(&doDiscFlag[5], 0u, memory_order_relaxed);
            bool disc = ((total >> 16u) != 0u);
            atomic_store_explicit(&doDiscFlag[u.flagSlot], disc ? 1u : 0u, memory_order_relaxed);
            indirectArgs[0]  = disc ? u.leafTgCount    : 0u; indirectArgs[1]  = 1u; indirectArgs[2]  = 1u;
            indirectArgs[3]  = disc ? 0u : u.reuseVtTgCount; indirectArgs[4]  = 1u; indirectArgs[5]  = 1u;
            indirectArgs[6]  = disc ? u.vtTgCount      : 0u; indirectArgs[7]  = 1u; indirectArgs[8]  = 1u;
            indirectArgs[9]  = disc ? 0u : u.eeTgCount;      indirectArgs[10] = 1u; indirectArgs[11] = 1u;
            indirectArgs[12] = disc ? u.eeTgCount      : 0u; indirectArgs[13] = 1u; indirectArgs[14] = 1u;
            indirectArgs[15] = disc ? u.longTgCount    : 0u; indirectArgs[16] = 1u; indirectArgs[17] = 1u;
        }
    }
}

// ============================================================================
// Kernel 2: Build FP16 TriBoxes + MeshletBox32 + Slab32 + SuperBox32
// ============================================================================
kernel void ms_build_boxes(
    constant MeshletParams& u [[buffer(0)]],
    device const uint* meshletReordVerts [[buffer(1)]],
    device const float4* pos4 [[buffer(2)]],
    device MeshletBox32* superBoxes [[buffer(3)]],
    device const uint* meshletFaceCount [[buffer(4)]],
    device const uint* meshletFacesLocal [[buffer(5)]],
    device MeshletTriBox4* triBoxesOut [[buffer(6)]],
    device MeshletBox32* meshletBoxes32 [[buffer(7)]],
    device MeshletSlab32* meshletSlabs32 [[buffer(8)]],
    device atomic_uint* doDiscFlag [[buffer(9)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
    if (blk >= ((u.meshletCount + 31u) >> 5u)) return;

    threadgroup packed_float3 sLo[8], sHi[8], sVert[8][32];
    float3 sgLo(10000.0f), sgHi(-10000.0f);

    for (uint it = 0u; it < 4u; it++) {
        uint m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            uint rv = meshletReordVerts[m * MS_MAX_VERTS + lane];
            float3 p = (rv < u.vertexCount) ? pos4[rv].xyz : float3(0.0f);
            sVert[sgId][lane] = p;
            float3 lo = simd_min(p), hi = simd_max(p);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint fCnt = meshletFaceCount[m];
            half3 tLo = half3(65000.0h), tHi = half3(-65000.0h);
            float3 fn = float3(0.0f);
            if (lane < fCnt) {
                uint fp = meshletFacesLocal[m * MS_MAX_FACES + lane];
                float3 a = float3(sVert[sgId][fp & 31u]);
                float3 b = float3(sVert[sgId][(fp >> 8u) & 31u]);
                float3 c = float3(sVert[sgId][(fp >> 16u) & 31u]);
                float3 fLo = min(a, min(b, c)), fHi = max(a, max(b, c));
                tLo = msRoundDownHalf3(fLo);
                tHi = msRoundUpHalf3(fHi);
                if (kHasLongEdges) fn = cross(b - a, c - a);
            }
            ushort baseL = ushort(lane & ~3u);
            MeshletTriBox4 tb = {
                msShuffleHalf4(tLo.x, baseL), msShuffleHalf4(tLo.y, baseL), msShuffleHalf4(tLo.z, baseL),
                msShuffleHalf4(tHi.x, baseL), msShuffleHalf4(tHi.y, baseL), msShuffleHalf4(tHi.z, baseL)
            };
            if ((lane & 3u) == 0u) triBoxesOut[m * 8u + (lane >> 2u)] = tb;

            // Conservative oriented-slab normal for long-edge SAT (compiled out on fine scenes)
            if (kHasLongEdges) {
                float3 nSum = float3(simd_sum(fn.x), simd_sum(fn.y), simd_sum(fn.z));
                float nLen2 = dot(nSum, nSum);
                float3 nUnit = (nLen2 > 1.0e-8f) ? (nSum * rsqrt(nLen2)) : float3(0.0f, 0.0f, 1.0f);
                int3 nInt = clamp(int3(trunc(nUnit * 126.0f)), int3(-126), int3(126));
                int maxAxis = max(abs(nInt.x), max(abs(nInt.y), abs(nInt.z)));
                uint sbBlk = m >> 5u, sbSl = m & 31u;
                if (maxAxis < 120) {
                    float3 nQ = float3(nInt) * MS_SLAB_INV_SCALE;
                    float proj = dot(nQ, p);
                    float sMin = simd_min(proj) - 1.0e-4f;
                    float sMax = simd_max(proj) + 1.0e-4f;
                    if (lane == 0u) {
                        meshletSlabs32[sbBlk].nx[sbSl] = char(nInt.x);
                        meshletSlabs32[sbBlk].ny[sbSl] = char(nInt.y);
                        meshletSlabs32[sbBlk].nz[sbSl] = char(nInt.z);
                        meshletSlabs32[sbBlk].pad[sbSl] = 1;
                        meshletSlabs32[sbBlk].sMin[sbSl] = msRoundDownHalf(sMin);
                        meshletSlabs32[sbBlk].sMax[sbSl] = msRoundUpHalf(sMax);
                    }
                } else if (lane == 0u) {
                    meshletSlabs32[sbBlk].pad[sbSl] = 0;
                }
            }
            if (lane == 0u) {
                msStoreBox32(meshletBoxes32, m, lo, hi);
                sgLo = min(sgLo, lo);
                sgHi = max(sgHi, hi);
            }
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float3 outLo = float3(sLo[0]), outHi = float3(sHi[0]);
        for (uint i = 1u; i < 8u; i++) {
            outLo = min(outLo, float3(sLo[i]));
            outHi = max(outHi, float3(sHi[i]));
        }
        msStoreBox32(superBoxes, blk, outLo, outHi);
    }
}

// ============================================================================
// VT Discovery & Reuse Helpers
// ============================================================================
inline void msTestVtFace(
    bool reuse, uint rv, float3 myP,
    thread bool& adjLoaded, thread MeshletDirectNeighbors& myAdj0,
    device const void* reordVertAdj8,
    uint slot, uint maxSlot, uint faceCount,
    device const uint4* meshletFaceReordVerts,
    device const float4* pos4,
    thread Top4& top
) {
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    uint4 fv = meshletFaceReordVerts[slot];
    if (fv.w >= faceCount) return;
    uint ra = fv.x, rb = fv.y, rc = fv.z;
    if (rv == ra || rv == rb || rv == rc) return;
    float3 pa = pos4[ra].xyz, pb = pos4[rb].xyz, pc = pos4[rc].xyz;
    float3 gap = max(max(myP - max(pa, max(pb, pc)), min(pa, min(pb, pc)) - myP), float3(0.0f));
    if (dot(gap, gap) >= top.worst) return;
    float td2 = msTriDistSqBounded(pa, pb, pc, myP, top.worst);
    if (td2 < top.worst) {
        bool isLoc = false;
        if (reuse || td2 >= MS_CREASE_R2) {
            if (adjLoaded) {
                isLoc = msIsLocalFace(ra, rb, rc, myAdj0);
            } else {
                isLoc = msIsLocalFaceLazy(reordVertAdj8, rv, ra, rb, rc);
            }
            if (isLoc && td2 >= MS_CREASE_R2) return;
        }
        msTop4Insert(top, reuse ? (slot | (isLoc ? MS_LOCAL_BIT : 0u)) : slot, td2);
    }
}

// Spherical FP16 TriBox4 culling + exact FP32 Voronoi narrowphase for one candidate meshlet m.
inline void msTestMeshletVt(
    uint m, half3 mLoH, half3 mHiH,
    bool active, uint myRv, float3 myP, half3 myLoH, half3 myHiH,
    thread const MeshletVertLocalMask& myLoc, half creaseH,
    device const MeshletTriBox4* triBoxes,
    device const uint4* meshletFaceReordVerts,
    device const float4* pos4,
    device const void* reordVertAdj8,
    thread Top4& top, thread half& worstD2H
) {
    half3 pg = max(max(mLoH - myHiH, myLoH - mHiH), half3(0.0h));
    bool laneHit = active && (fma(pg.x, pg.x, fma(pg.y, pg.y, pg.z * pg.z)) <= worstD2H);
    if (!simd_any(laneHit)) return;

    uint tbBase = m * 8u, fBaseSlot = m * MS_MAX_FACES, passMask = 0u;
    bool isLoc0 = (m == myLoc.m0), isLoc1 = (m == myLoc.m1);
    bool anyLoc = simd_any(laneHit && (isLoc0 || isLoc1));
    if (laneHit) {
        if (anyLoc) {
            uint creaseMask = 0u;
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                half4 td2h = msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH);
                uint shift = g << 2u;
                passMask   |= (msMask4(td2h, worstD2H) << shift);
                creaseMask |= (msMask4(td2h, creaseH)  << shift);
            }
            if (isLoc0)      { passMask &= ~myLoc.inc0; passMask &= ~(myLoc.ring0 & ~creaseMask); }
            else if (isLoc1) { passMask &= ~myLoc.inc1; passMask &= ~(myLoc.ring1 & ~creaseMask); }
        } else {
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                half4 td2h = msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH);
                passMask |= (msMask4(td2h, worstD2H) << (g << 2u));
            }
        }
        if ((top.b0 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b0 & 31u));
        if ((top.b1 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b1 & 31u));
        if ((top.b2 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b2 & 31u));
        if ((top.b3 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b3 & 31u));
    }
    if (!simd_any(passMask != 0u)) return;

    while (passMask != 0u) {
        uint fi = ctz(passMask);
        passMask &= (passMask - 1u);
        uint slot = fBaseSlot + fi;
        uint4 fv = meshletFaceReordVerts[slot];
        uint ra = fv.x, rb = fv.y, rc = fv.z;
        if (myRv == ra || myRv == rb || myRv == rc) continue;
        float td2 = msTriDistSqBounded(pos4[ra].xyz, pos4[rb].xyz, pos4[rc].xyz, myP, top.worst);
        if (td2 < top.worst) {
            if (td2 >= MS_CREASE_R2 && msIsLocalFaceLazy(reordVertAdj8, myRv, ra, rb, rc)) continue;
            msTop4Insert(top, slot, td2);
            worstD2H = half(top.worst * 1.005f + 1.0e-6f);
        }
    }
}

inline void msFlushCandList(
    threadgroup const uint* sCand, uint head, uint tail,
    bool active, uint myRv, float3 myP, half3 myLoH, half3 myHiH,
    thread const MeshletVertLocalMask& myLoc, half creaseH,
    device const MeshletBox32* meshletBoxes32, device const MeshletTriBox4* triBoxes,
    device const uint4* meshletFaceReordVerts, device const float4* pos4,
    device const void* reordVertAdj8,
    thread Top4& top, thread half& worstD2H
) {
    for (uint pass = 0u; pass < 2u; pass++) {
        uint lo = (pass == 0u) ? 0u : tail;
        uint hi = (pass == 0u) ? head : MS_CAND_CAP;
        for (uint i = lo; i < hi; i++) {
            uint m = sCand[i], blk = m >> 5u, sl = m & 31u;
            half3 mLoH = half3(meshletBoxes32[blk].minX[sl], meshletBoxes32[blk].minY[sl], meshletBoxes32[blk].minZ[sl]);
            half3 mHiH = half3(meshletBoxes32[blk].maxX[sl], meshletBoxes32[blk].maxY[sl], meshletBoxes32[blk].maxZ[sl]);
            msTestMeshletVt(m, mLoH, mHiH, active, myRv, myP, myLoH, myHiH, myLoc, creaseH,
                            triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
        }
    }
}

inline void msTagLocalSlot(
    thread uint& b, float d, uint maxSlot,
    thread const MeshletDirectNeighbors& adj0,
    device const uint4* meshletFaceReordVerts
) {
    if (b < maxSlot && d < MS_CREASE_R2) {
        uint4 fv = meshletFaceReordVerts[b];
        if (msIsLocalFace(fv.x, fv.y, fv.z, adj0)) b |= MS_LOCAL_BIT;
    }
}

inline void msEmitVtTop4(
    bool doEmit, uint origV, uint lane, uint maxSlot, uint faceCount, uint maxVtPairs,
    thread const Top4& top, device const uint4* meshletFaceReordVerts,
    device atomic_uint* pairCounts, device uint* vtPairV, device uint* vtPairF
) {
    uint e0 = MS_INVALID_ID, e1 = MS_INVALID_ID, e2 = MS_INVALID_ID, e3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        uint ids[4] = {
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
        };
        for (uint k = 0u; k < 4u; k++) {
            uint f = (ids[k] < maxSlot) ? meshletFaceReordVerts[ids[k]].w : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt == 0u) e0 = f; else if (cnt == 1u) e1 = f; else if (cnt == 2u) e2 = f; else e3 = f;
                cnt++;
            }
        }
    }
    msEmitSimdPairs(lane, cnt, origV, e0, origV, e1, origV, e2, origV, e3,
                    maxVtPairs, &pairCounts[0], vtPairV, vtPairF);
}

// ============================================================================
// Kernel 3: Cooperative SuperBox32 + Slab32 + FP16 TriBox4 Discovery VT
// ============================================================================
kernel void ms_query_vt(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint2* clusterSpan [[buffer(2)]],
    device const uint* reordToOrigV [[buffer(3)]],
    device const void* reordVertAdj8 [[buffer(4)]],
    device const uint4* vtTop4In [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* vtPairV [[buffer(7)]],
    device uint* vtPairF [[buffer(8)]],
    device const MeshletTriBox4* triBoxes [[buffer(9)]],
    device const uint4* meshletFaceReordVerts [[buffer(10)]],
    device const MeshletVertLocalMask* vertLocalMask [[buffer(11)]],
    device const MeshletBox32* meshletBoxes32 [[buffer(12)]],
    device const MeshletSlab32* meshletSlabs32 [[buffer(13)]],
    device const MeshletBox32* superBoxes [[buffer(14)]],
    device uint4* vtTop4Out [[buffer(15)]],
    device float4* prevPos4 [[buffer(16)]],
    device const uint4* faceAdj4 [[buffer(17)]],
    device atomic_uint* doDiscFlag [[buffer(18)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
    if (tgId == 0u && sgId == 0u && lane == 0u) {
        atomic_store_explicit(&doDiscFlag[4], 0u, memory_order_relaxed);
    }

    uint cIdx = tgId * MS_SG_PER_TG + sgId;
    if (cIdx >= u.queryClusterCount) return;

    threadgroup uint sWork[MS_SG_PER_TG][MS_CAND_CAP];

    uint2 span = clusterSpan[cIdx];
    bool active = (lane < span.y);
    uint myRv = active ? (span.x + lane) : span.x;
    float3 myP = pos4[myRv].xyz;
    uint origV = active ? reordToOrigV[myRv] : MS_INVALID_ID;
    MeshletVertLocalMask myLoc = active ? vertLocalMask[myRv] : MeshletVertLocalMask{MS_INVALID_ID, MS_INVALID_ID, 0u, 0u, 0u, 0u};

    if (active) prevPos4[myRv] = float4(myP, 0.0f);

    float r2 = u.queryRadiusSq;
    Top4 top = msTop4Empty(r2);
    uint maxSlot = u.meshletCount * MS_MAX_FACES;

    // Warm-start Top-4 from previous step + SIMD lane neighbors + top-2 face 1-ring
    uint prevX = MS_INVALID_ID;
    if (u.stepIdx != 0u) {
        bool adjLoaded = false;
        MeshletDirectNeighbors myAdj0;
        if (active) {
            uint4 prev = vtTop4In[myRv];
            prevX = prev.x & MS_ID_MASK;
            if (prevX < maxSlot) {
                uint s[4] = { prev.x, prev.y, prev.z, prev.w };
                for (uint k = 0u; k < 4u; k++) {
                    if (s[k] == MS_INVALID_ID) continue;
                    msTestVtFace(false, myRv, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 s[k] & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
        }
        uint nbr1 = simd_shuffle_xor(prevX, 1), nbr4 = simd_shuffle_xor(prevX, 4);
        if (active && top.worst > 0.25f * r2) {
            msTestVtFace(false, myRv, myP, adjLoaded, myAdj0, reordVertAdj8, nbr1, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
            msTestVtFace(false, myRv, myP, adjLoaded, myAdj0, reordVertAdj8, nbr4, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        }
        if (active) {
            msTop4PromoteTop2(top);
            uint seeds[2] = { top.b0, top.b1 };
            for (uint si = 0u; si < 2u; si++) {
                if (seeds[si] < maxSlot) {
                    uint4 nbr = faceAdj4[seeds[si]];
                    uint na[3] = { nbr.x, nbr.y, nbr.z };
                    for (uint k = 0u; k < 3u; k++) {
                        if (na[k] == MS_INVALID_ID) break;
                        msTestVtFace(false, myRv, myP, adjLoaded, myAdj0, reordVertAdj8,
                                     na[k], maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    }
                }
            }
        }
    }

    half worstD2H = half(top.worst * 1.005f + 1.0e-6f);
    half creaseH  = half(MS_CREASE_R2 * 1.005f + 1.0e-6f);
    half3 myLoH = msRoundDownHalf3(myP), myHiH = msRoundUpHalf3(myP);
    half3 cLoH = msRoundDownHalf3(simd_min(myP)), cHiH = msRoundUpHalf3(simd_max(myP));
    half maxClusterW2H = half(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);

    uint head = 0u, tail = MS_CAND_CAP;
    uint numBox32 = (u.meshletCount + 31u) >> 5u;
    uint numSuper = (numBox32 + 31u) >> 5u;
    for (uint sb = 0u; sb < numSuper; sb++) {
        uint boxIdx = (sb << 5u) + lane;
        bool sbHit = false;
        if (boxIdx < numBox32) {
            half gx = max(max(superBoxes[sb].minX[lane] - cHiH.x, cLoH.x - superBoxes[sb].maxX[lane]), 0.0h);
            half gy = max(max(superBoxes[sb].minY[lane] - cHiH.y, cLoH.y - superBoxes[sb].maxY[lane]), 0.0h);
            half gz = max(max(superBoxes[sb].minZ[lane] - cHiH.z, cLoH.z - superBoxes[sb].maxZ[lane]), 0.0h);
            sbHit = (fma(gx, gx, fma(gy, gy, gz * gz)) <= maxClusterW2H);
        }
        uint sbMask = uint(simd_vote::vote_t(simd_ballot(sbHit)));

        while (sbMask != 0u) {
            uint blk = (sb << 5u) + ctz(sbMask);
            sbMask &= (sbMask - 1u);
            uint m = (blk << 5u) + lane;

            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                half gx = max(max(meshletBoxes32[blk].minX[lane] - cHiH.x, cLoH.x - meshletBoxes32[blk].maxX[lane]), 0.0h);
                half gy = max(max(meshletBoxes32[blk].minY[lane] - cHiH.y, cLoH.y - meshletBoxes32[blk].maxY[lane]), 0.0h);
                half gz = max(max(meshletBoxes32[blk].minZ[lane] - cHiH.z, cLoH.z - meshletBoxes32[blk].maxZ[lane]), 0.0h);
                half d2m = fma(gx, gx, fma(gy, gy, gz * gz));
                if (d2m <= maxClusterW2H) {
                    bool slabOk = true;
                    if (kHasLongEdges && meshletSlabs32[blk].pad[lane] != 0) {
                        float3 cLoF = float3(cLoH), cHiF = float3(cHiH);
                        slabOk = msSlabBoxHitSq(meshletSlabs32, blk, lane, (cLoF + cHiF) * 0.5f, (cHiF - cLoF) * 0.5f, float(maxClusterW2H));
                    }
                    hitZero = slabOk && (d2m == 0.0h);
                    hitFar  = slabOk && (d2m >  0.0h);
                }
            }
            uint nZ = popcount(uint(simd_vote::vote_t(simd_ballot(hitZero))));
            uint nF = popcount(uint(simd_vote::vote_t(simd_ballot(hitFar))));
            if (nZ + nF > 0u) {
                if (head + nZ + (MS_CAND_CAP - tail) + nF > MS_CAND_CAP) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    msFlushCandList(sWork[sgId], head, tail, active, myRv, myP, myLoH, myHiH, myLoc, creaseH,
                                    meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
                    head = 0u; tail = MS_CAND_CAP;
                    maxClusterW2H = half(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                if (nZ > 0u) {
                    uint offZ = simd_prefix_exclusive_sum(uint(hitZero));
                    if (hitZero) sWork[sgId][head + offZ] = m;
                    head += nZ;
                }
                if (nF > 0u) {
                    uint offF = simd_prefix_exclusive_sum(uint(hitFar));
                    if (hitFar) sWork[sgId][tail - 1u - offF] = m;
                    tail -= nF;
                }
            }
        }
    }
    if (head > 0u || tail < MS_CAND_CAP) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        msFlushCandList(sWork[sgId], head, tail, active, myRv, myP, myLoH, myHiH, myLoc, creaseH,
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
    }

    if (active) {
        if (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2) {
            MeshletDirectNeighbors adj0 = msLoadVertAdj8(reordVertAdj8, myRv);
            msTagLocalSlot(top.b0, top.d0, maxSlot, adj0, meshletFaceReordVerts);
            msTagLocalSlot(top.b1, top.d1, maxSlot, adj0, meshletFaceReordVerts);
            msTagLocalSlot(top.b2, top.d2, maxSlot, adj0, meshletFaceReordVerts);
            msTagLocalSlot(top.b3, top.d3, maxSlot, adj0, meshletFaceReordVerts);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv] = msTop4Pack(top);
    }
    msEmitVtTop4(active, origV, lane, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 4: Temporal Reuse VT (clean non-discovery steps)
// ============================================================================
kernel void ms_reuse_vt(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint* reordToOrigV [[buffer(2)]],
    device const void* reordVertAdj8 [[buffer(3)]],
    device const uint4* vtTop4In [[buffer(4)]],
    device uint4* vtTop4Out [[buffer(5)]],
    device const uint4* meshletFaceReordVerts [[buffer(6)]],
    device const uint4* faceAdj4 [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* vtPairV [[buffer(9)]],
    device uint* vtPairF [[buffer(10)]],
    device atomic_uint* doDiscFlag [[buffer(11)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) != 0u) return;

    uint maxSlot = u.meshletCount * MS_MAX_FACES;
    bool active = (tid < u.vertexCount);
    uint4 prev = active ? vtTop4In[tid] : uint4(MS_INVALID_ID);
    uint own0Id = (prev.x != MS_INVALID_ID) ? (prev.x & MS_ID_MASK) : MS_INVALID_ID;
    uint simdN1 = simd_shuffle_xor(own0Id, 1);
    uint simdN4 = simd_shuffle_xor(own0Id, 4);

    float r2 = u.queryRadiusSq;
    Top4 top = msTop4Empty(r2);
    uint origV = active ? reordToOrigV[tid] : MS_INVALID_ID;
    bool doEmit = false;

    if (active) {
        device const uint* vtTop4InFlat = reinterpret_cast<device const uint*>(vtTop4In);
        bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN4 < maxSlot);
        MeshletDirectNeighbors myAdj0 = msLoadVertAdj8(reordVertAdj8, tid);
        bool adjLoaded = true;
        if (!hasSeed) {
            for (uint tk = 0u; tk < 6u && !hasSeed; tk++) {
                uint nb = (tk < 4u) ? msLane4(myAdj0.first, tk) : ((tk == 4u) ? myAdj0.second.x : myAdj0.second.y);
                if (nb < u.vertexCount && (vtTop4InFlat[nb * 4u] & MS_ID_MASK) < maxSlot) hasSeed = true;
            }
        }
        if (!hasSeed) {
            vtTop4Out[tid] = uint4(MS_INVALID_ID);
        } else {
            float3 myP = pos4[tid].xyz;
            // 1) Own previous top-4
            if (own0Id < maxSlot) {
                uint s[4] = { prev.x, prev.y, prev.z, prev.w };
                for (uint k = 0u; k < 4u; k++) {
                    uint raw = s[k];
                    if (raw == MS_INVALID_ID) continue;
                    uint slot = raw & MS_ID_MASK;
                    if (slot >= maxSlot || msTop4Contains(top, slot)) continue;
                    uint4 fv = meshletFaceReordVerts[slot];
                    if (fv.w >= u.faceCount) continue;
                    float3 pa = pos4[fv.x].xyz, pb = pos4[fv.y].xyz, pc = pos4[fv.z].xyz;
                    float3 gap = max(max(myP - max(pa, max(pb, pc)), min(pa, min(pb, pc)) - myP), float3(0.0f));
                    if (dot(gap, gap) >= top.worst) continue;
                    float td2 = msTriDistSqBounded(pa, pb, pc, myP, top.worst);
                    if (td2 < top.worst) {
                        bool isLoc = ((raw & MS_LOCAL_BIT) != 0u);
                        if (isLoc && td2 >= MS_CREASE_R2) continue;
                        msTop4Insert(top, isLoc ? (slot | MS_LOCAL_BIT) : slot, td2);
                    }
                }
            }
            // 2) Spatial SIMD-shuffle + 1-ring topological neighbor seed propagation
            uint lastNs = MS_INVALID_ID, prevNs = MS_INVALID_ID;
            for (uint k = 0u; k < 8u; k++) {
                uint ns = MS_INVALID_ID;
                if (k == 0u) ns = simdN1;
                else if (k == 1u) ns = simdN4;
                else {
                    uint tk = k - 2u;
                    uint nb = (tk < 4u) ? msLane4(myAdj0.first, tk) : ((tk == 4u) ? myAdj0.second.x : myAdj0.second.y);
                    if (nb >= u.vertexCount) break;
                    ns = vtTop4InFlat[nb * 4u] & MS_ID_MASK;
                }
                if (ns < maxSlot && ns != lastNs && ns != prevNs) {
                    msTestVtFace(true, tid, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 ns, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    prevNs = lastNs;
                    lastNs = ns;
                }
            }
            // 3) 1-ring edge-adjacent face expansion around all 4 surviving seeds (deduped against seed 0)
            uint surv[4] = {
                (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
            };
            uint4 seen0 = uint4(MS_INVALID_ID), seen1 = uint4(MS_INVALID_ID);
            for (uint si = 0u; si < 4u; si++) {
                uint seed = surv[si];
                if (seed >= maxSlot) continue;
                uint4 nbr = faceAdj4[seed];
                if (si == 0u) seen0 = nbr;
                else if (si == 1u) seen1 = nbr;
                uint na[4] = { nbr.x, nbr.y, nbr.z, nbr.w };
                for (uint k = 0u; k < 4u; k++) {
                    uint nf = na[k];
                    if (nf >= maxSlot) break;
                    if (si != 0u && any(seen0 == nf)) continue;
                    if (si > 1u && any(seen1 == nf)) continue;
                    msTestVtFace(true, tid, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
            msPromoteDiverseSlot0(top, r2);
            vtTop4Out[tid] = msTop4Pack(top);
            doEmit = (top.b0 != MS_INVALID_ID);
        }
    }

    msEmitVtTop4(doEmit, origV, lane, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 5: 1-SIMDgroup-Per-Long-Edge Direct Whole-Edge Discovery (Epoch 3)
// Dispatched ONLY when longEdgeCount > 0 (0 threadgroups on fine scenes).
// Feeds eeLongCand/eeLongCnt into Epoch 4's ms_query_ee -> zero duplicate pairs.
// ============================================================================
inline void msPushLongCand(device uint* eeLongCand, device atomic_uint* eeLongCnt, uint reDst, uint cand) {
    if (atomic_load_explicit(&eeLongCnt[reDst], memory_order_relaxed) >= 4u) return;
    uint slot = atomic_fetch_add_explicit(&eeLongCnt[reDst], 1u, memory_order_relaxed);
    if (slot < 4u) eeLongCand[reDst * 4u + slot] = cand;
}

inline bool msSegExpandedBoxHit(float3 a0, float3 d, half3 mLoH, half3 mHiH, float rPad) {
    float3 lo = float3(mLoH) - rPad;
    float3 hi = float3(mHiH) + rPad;
    float tMin = 0.0f, tMax = 1.0f;
    if (abs(d.x) > 1.0e-7f) {
        float inv = 1.0f / d.x;
        float t0 = (lo.x - a0.x) * inv, t1 = (hi.x - a0.x) * inv;
        tMin = max(tMin, min(t0, t1)); tMax = min(tMax, max(t0, t1));
    } else if (a0.x < lo.x || a0.x > hi.x) return false;
    if (abs(d.y) > 1.0e-7f) {
        float inv = 1.0f / d.y;
        float t0 = (lo.y - a0.y) * inv, t1 = (hi.y - a0.y) * inv;
        tMin = max(tMin, min(t0, t1)); tMax = min(tMax, max(t0, t1));
    } else if (a0.y < lo.y || a0.y > hi.y) return false;
    if (abs(d.z) > 1.0e-7f) {
        float inv = 1.0f / d.z;
        float t0 = (lo.z - a0.z) * inv, t1 = (hi.z - a0.z) * inv;
        tMin = max(tMin, min(t0, t1)); tMax = min(tMax, max(t0, t1));
    } else if (a0.z < lo.z || a0.z > hi.z) return false;
    return tMin <= tMax;
}

inline float msEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA, float3 p2, float3 d2) {
    float3 r = p1 - p2;
    float e = dot(d2, d2);
    float invE = (e > 1.0e-12f) ? (1.0f / e) : 0.0f;
    float f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2);
    float denom = fma(a, e, -b * b);
    float s = (denom > 1.0e-12f * a * e) ? saturate(fma(b, f, -e * c) / denom) : 0.0f;
    float t = (b * s + f) * invE;
    if (t <= 0.0f)      { t = 0.0f; s = saturate(-c * invA); }
    else if (t >= 1.0f) { t = 1.0f; s = saturate((b - c) * invA); }
    float3 diff = (p1 + d1 * s) - (p2 + d2 * t);
    return dot(diff, diff);
}

kernel void ms_query_ee_long(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint* longEdgeIds [[buffer(2)]],
    device const uint4* reordEdgeInfo [[buffer(3)]],
    device const uint* meshletFaceCount [[buffer(4)]],
    device const uint* meshletReordVerts [[buffer(5)]],
    device const uint* meshletFacesLocal [[buffer(6)]],
    device const uint4* meshletFaceReordEdges [[buffer(7)]],
    device const MeshletBox32* meshletBoxes32 [[buffer(8)]],
    device const MeshletSlab32* meshletSlabs32 [[buffer(9)]],
    device const MeshletBox32* superBoxes [[buffer(10)]],
    device uint* eeLongCand [[buffer(11)]],
    device atomic_uint* eeLongCnt [[buffer(12)]],
    device atomic_uint* doDiscFlag [[buffer(13)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
    uint longIdx = tgId * MS_SG_PER_TG + sgId;
    if (longIdx >= u.longEdgeCount) return;

    uint myRe = longEdgeIds[longIdx];
    uint4 info = reordEdgeInfo[myRe];
    uint u0 = info.x, u1 = info.y, myOrigE = info.z;
    float3 a0 = pos4[u0].xyz, a1 = pos4[u1].xyz;
    float3 d1 = a1 - a0;
    float aLenSq = dot(d1, d1);
    float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
    float3 eLo = min(a0, a1), eHi = max(a0, a1);

    float r2 = u.queryRadiusSq;
    float rPad = sqrt(r2) * 1.005f + 1.0e-4f;
    half r2H = half(r2 * 1.005f + 1.0e-6f);
    half3 eLoH = msRoundDownHalf3(eLo), eHiH = msRoundUpHalf3(eHi);

    Top4 top = msTop4Empty(r2);

    threadgroup float sX[MS_SG_PER_TG][MS_MAX_VERTS];
    threadgroup float sY[MS_SG_PER_TG][MS_MAX_VERTS];
    threadgroup float sZ[MS_SG_PER_TG][MS_MAX_VERTS];
    threadgroup uint  sRv[MS_SG_PER_TG][MS_MAX_VERTS];

    uint numBox32 = (u.meshletCount + 31u) >> 5u;
    uint numSuper = (numBox32 + 31u) >> 5u;
    for (uint sb = 0u; sb < numSuper; sb++) {
        uint boxIdx = (sb << 5u) + lane;
        bool sbHit = false;
        if (boxIdx < numBox32) {
            half gx = max(max(superBoxes[sb].minX[lane] - eHiH.x, eLoH.x - superBoxes[sb].maxX[lane]), 0.0h);
            half gy = max(max(superBoxes[sb].minY[lane] - eHiH.y, eLoH.y - superBoxes[sb].maxY[lane]), 0.0h);
            half gz = max(max(superBoxes[sb].minZ[lane] - eHiH.z, eLoH.z - superBoxes[sb].maxZ[lane]), 0.0h);
            sbHit = (fma(gx, gx, fma(gy, gy, gz * gz)) <= r2H);
        }
        uint sbMask = uint(simd_vote::vote_t(simd_ballot(sbHit)));

        while (sbMask != 0u) {
            uint sub = ctz(sbMask);
            sbMask &= (sbMask - 1u);
            uint blk = (sb << 5u) + sub;
            uint m = (blk << 5u) + lane;

            bool hit = false;
            if (m < u.meshletCount) {
                half3 mLoH = half3(meshletBoxes32[blk].minX[lane], meshletBoxes32[blk].minY[lane], meshletBoxes32[blk].minZ[lane]);
                half3 mHiH = half3(meshletBoxes32[blk].maxX[lane], meshletBoxes32[blk].maxY[lane], meshletBoxes32[blk].maxZ[lane]);
                half3 pg = max(max(mLoH - eHiH, eLoH - mHiH), half3(0.0h));
                hit = (fma(pg.x, pg.x, fma(pg.y, pg.y, pg.z * pg.z)) <= r2H);
                if (hit) hit = msSlabSegHitSq(meshletSlabs32, blk, lane, a0, a1, r2);
                if (hit) hit = msSegExpandedBoxHit(a0, d1, mLoH, mHiH, rPad);
            }
            uint hm = uint(simd_vote::vote_t(simd_ballot(hit)));
            while (hm != 0u) {
                uint sl = ctz(hm);
                hm &= (hm - 1u);
                uint cm = (blk << 5u) + sl;
                uint vBase = cm * MS_MAX_VERTS;
                uint rvLoad = meshletReordVerts[vBase + lane];
                float4 pLoad = pos4[rvLoad];
                sRv[sgId][lane] = rvLoad;
                sX[sgId][lane] = pLoad.x; sY[sgId][lane] = pLoad.y; sZ[sgId][lane] = pLoad.z;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                uint fCnt = meshletFaceCount[cm];
                if (lane < fCnt) {
                    uint slot = cm * MS_MAX_FACES + lane;
                    uint fp = meshletFacesLocal[slot];
                    uint uniqMask = fp >> 24u;
                    if (uniqMask != 0u) {
                        uint l0 = fp & 31u, l1 = (fp >> 8u) & 31u, l2 = (fp >> 16u) & 31u;
                        uint4 fe = meshletFaceReordEdges[slot];
                        uint reArr[3] = { fe.x, fe.y, fe.z };
                        uint va[3] = { l0, l1, l2 };
                        uint vb[3] = { l1, l2, l0 };
                        for (uint k = 0u; k < 3u; k++) {
                            if ((uniqMask & (1u << k)) == 0u) continue;
                            uint reB = reArr[k];
                            if (reB == MS_INVALID_ID || reB == myRe) continue;
                            uint ra = sRv[sgId][va[k]], rb = sRv[sgId][vb[k]];
                            if (ra == u0 || ra == u1 || rb == u0 || rb == u1) continue;
                            float3 b0 = float3(sX[sgId][va[k]], sY[sgId][va[k]], sZ[sgId][va[k]]);
                            float3 b1 = float3(sX[sgId][vb[k]], sY[sgId][vb[k]], sZ[sgId][vb[k]]);
                            float3 eGap = max(max(eLo - max(b0, b1), min(b0, b1) - eHi), float3(0.0f));
                            float gap2 = dot(eGap, eGap);
                            if (gap2 >= r2) continue;
                            uint origB = reordEdgeInfo[reB].z;
                            if (myOrigE < origB) {
                                if (gap2 >= top.worst || msTop4Contains(top, reB)) continue;
                                float d2 = msEdgeEdgeDistSqFast(a0, d1, aLenSq, invA, b0, b1 - b0);
                                if (d2 < top.worst) msTop4Insert(top, reB, d2);
                            } else if (origB < myOrigE) {
                                if (atomic_load_explicit(&eeLongCnt[reB], memory_order_relaxed) >= 4u) continue;
                                float d2 = msEdgeEdgeDistSqFast(a0, d1, aLenSq, invA, b0, b1 - b0);
                                if (d2 < r2) msPushLongCand(eeLongCand, eeLongCnt, reB, myRe);
                            }
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Exact 32-lane SIMDgroup top-4 merge into eeLongCand[myRe]
    if (simd_any(top.b0 != MS_INVALID_ID || top.b1 != MS_INVALID_ID || top.b2 != MS_INVALID_ID || top.b3 != MS_INVALID_ID)) {
        for (uint pick = 0u; pick < 4u; pick++) {
            float bestD = r2;
            uint bestId = MS_INVALID_ID;
            if (top.b0 != MS_INVALID_ID && top.d0 < bestD) { bestD = top.d0; bestId = top.b0; }
            if (top.b1 != MS_INVALID_ID && top.d1 < bestD) { bestD = top.d1; bestId = top.b1; }
            if (top.b2 != MS_INVALID_ID && top.d2 < bestD) { bestD = top.d2; bestId = top.b2; }
            if (top.b3 != MS_INVALID_ID && top.d3 < bestD) { bestD = top.d3; bestId = top.b3; }
            float minD = simd_min(bestD);
            if (minD >= r2) break;
            uint winMask = uint(simd_vote::vote_t(simd_ballot(bestD == minD && bestId != MS_INVALID_ID)));
            if (winMask == 0u) break;
            uint winLane = ctz(winMask);
            uint winId = simd_shuffle(bestId, ushort(winLane));
            if (lane == 0u) msPushLongCand(eeLongCand, eeLongCnt, myRe, winId);
            if (top.b0 == winId) { top.b0 = MS_INVALID_ID; top.d0 = r2; }
            if (top.b1 == winId) { top.b1 = MS_INVALID_ID; top.d1 = r2; }
            if (top.b2 == winId) { top.b2 = MS_INVALID_ID; top.d2 = r2; }
            if (top.b3 == winId) { top.b3 = MS_INVALID_ID; top.d3 = r2; }
        }
    }
}

// ============================================================================
// EE Discovery & Reuse Helpers (SoA adjLo/adjHi + low-register narrowphase)
// ============================================================================
struct QueryEdge {
    uint re, origE, u0, u1, compKey;
    float3 p0, d1, loP, hiP;
    float aLenSq, invA;
};

inline QueryEdge msLoadQueryEdge(uint re, uint origE, uint u0, uint u1, uint compKey, device const float4* pos4) {
    float3 p0 = pos4[u0].xyz, p1 = pos4[u1].xyz, d1 = p1 - p0;
    float aLenSq = dot(d1, d1);
    return { re, origE, u0, u1, compKey, p0, d1, min(p0, p1), max(p0, p1), aLenSq, (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f };
}

inline uint4 msConsumeRev(uint readRev, uint re, device uint4* eeRevIn, thread bool& hasRev) {
    if (readRev == 0u) { hasRev = false; return uint4(MS_INVALID_ID); }
    uint4 rev = eeRevIn[re];
    hasRev = any(rev != uint4(MS_INVALID_ID));
    if (hasRev) eeRevIn[re] = uint4(MS_INVALID_ID);
    return rev;
}

inline void msReverifyOwnEdges(
    uint4 own, thread const QueryEdge& qe, uint edgeCount,
    device const uint4* reordEdgeInfo, device const float4* pos4, thread Top4& top
) {
    if (own.x == MS_INVALID_ID) return;
    for (uint k = 0u; k < 4u; k++) {
        uint packed = msLane4(own, k);
        if (packed == MS_INVALID_ID) continue;
        uint oe = packed & MS_ID_MASK;
        if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) continue;
        float thresh = ((packed & MS_LOCAL_BIT) != 0u) ? min(top.worst, MS_CREASE_R2) : top.worst;
        uint4 oInfo = reordEdgeInfo[oe];
        float3 q0 = pos4[oInfo.x].xyz, q1 = pos4[oInfo.y].xyz;
        float3 gap = max(max(qe.loP - max(q0, q1), min(q0, q1) - qe.hiP), float3(0.0f));
        if (dot(gap, gap) >= thresh) continue;
        float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, q1 - q0);
        if (dist2 < thresh) msTop4Insert(top, packed, dist2);
    }
}

inline void msTestEeCand(
    thread const QueryEdge& qe, uint oe, uint edgeCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const void* reordVertAdj8, device uint* eeRevOut,
    thread Top4& top
) {
    if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) return;
    uint4 oInfo = reordEdgeInfo[oe];
    bool isHi = (oInfo.z > qe.origE);
    if (!isHi && !doRevScatter) return;
    uint v0 = oInfo.x, v1 = oInfo.y;
    if (qe.u0 == v0 || qe.u0 == v1 || qe.u1 == v0 || qe.u1 == v1) return;

    float3 q0 = pos4[v0].xyz, q1 = pos4[v1].xyz;
    float3 gap = max(max(qe.loP - max(q0, q1), min(q0, q1) - qe.hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (!isHi) {
        if (gap2 < revGateSq) {
            eeRevOut[oe * 4u + (revSlot & 3u)] = qe.re;
        }
        return;
    }
    if (gap2 >= top.worst) return;

    float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, q1 - q0);
    if (dist2 >= top.worst) return;

    bool isLoc = ((oInfo.w >> 1u) == qe.compKey)
              && (msVertAdjContainsPair(reordVertAdj8, qe.u0, v0, v1)
                  || msVertAdjContainsPair(reordVertAdj8, qe.u1, v0, v1));
    if (isLoc && dist2 >= MS_CREASE_R2) return;
    msTop4Insert(top, oe | (isLoc ? MS_LOCAL_BIT : 0u), dist2);
}

inline void msTestEeQuad(
    uint4 q, uint count, thread const QueryEdge& qe, uint edgeCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const void* reordVertAdj8, device uint* eeRevOut,
    thread Top4& top
) {
    for (uint k = 0u; k < count; k++) {
        msTestEeCand(qe, msLane4(q, k), edgeCount, revGateSq, revSlot + k, doRevScatter,
                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
    }
}

inline void msExpandOneEdgeWing(
    uint pid, uint stepIdx, bool useExtra2, thread const QueryEdge& qe, uint edgeCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const uint4* reordEdgeAdjLo, device const uint4* reordEdgeAdjHi,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const void* reordVertAdj8, device uint* eeRevOut, thread Top4& top
) {
    uint4 lo = reordEdgeAdjLo[pid];
    msTestEeQuad(lo, 4u, qe, edgeCount, revGateSq, revSlot, doRevScatter,
                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
    if (useExtra2 && lo.w < edgeCount) {
        uint4 hi = reordEdgeAdjHi[pid];
        uint s0 = (stepIdx & 1u) << 1u;
        msTestEeCand(qe, msLane4(hi, s0), edgeCount, revGateSq, revSlot + 2u, doRevScatter,
                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        msTestEeCand(qe, msLane4(hi, s0 + 1u), edgeCount, revGateSq, revSlot + 3u, doRevScatter,
                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
    }
}

inline void msExpandEdgeWings(
    uint wingLim, uint stepIdx, bool useExtra2P0, bool useExtra2Rest,
    thread const QueryEdge& qe, uint edgeCount,
    float revGateSq, uint revSlot, bool doRevScatterP0, bool doRevScatterRest,
    device const uint4* reordEdgeAdjLo, device const uint4* reordEdgeAdjHi,
    device const uint4* reordEdgeInfo, device const float4* pos4,
    device const void* reordVertAdj8, device uint* eeRevOut, thread Top4& top
) {
    uint4 rawPids = uint4(top.b0, top.b1, top.b2, top.b3);
    uint4 pids = uint4(
        (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
    );
    if (wingLim == 2u) {
        uint p0 = MS_INVALID_ID, p1 = MS_INVALID_ID;
        uint rot = stepIdx % 3u;
        for (uint k = 0u; k < 4u; k++) {
            uint rk = msLane4(rawPids, k);
            if (rk != MS_INVALID_ID && (rk & MS_LOCAL_BIT) == 0u) {
                uint id = rk & MS_ID_MASK;
                if (id < edgeCount) {
                    if (p0 == MS_INVALID_ID) p0 = id;
                    else if (p1 == MS_INVALID_ID || ((k + rot) & 1u) == 0u) p1 = id;
                }
            }
        }
        if (p0 == MS_INVALID_ID) p0 = pids.x;
        if (p1 == MS_INVALID_ID || p1 == p0) {
            uint alt = msLane4(pids, 1u + rot);
            if (alt >= edgeCount || alt == p0) alt = pids.y;
            p1 = alt;
        }
        if (p0 < edgeCount) {
            msExpandOneEdgeWing(p0, stepIdx, useExtra2P0, qe, edgeCount, revGateSq, revSlot, doRevScatterP0,
                                reordEdgeAdjLo, reordEdgeAdjHi, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        if (p1 < edgeCount && p1 != p0) {
            msExpandOneEdgeWing(p1, stepIdx, useExtra2Rest, qe, edgeCount, revGateSq, revSlot + 1u, doRevScatterRest,
                                reordEdgeAdjLo, reordEdgeAdjHi, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        return;
    }
    for (uint pi = 0u; pi < wingLim; pi++) {
        uint pid = msLane4(pids, pi);
        if (pid < edgeCount) {
            msExpandOneEdgeWing(pid, stepIdx, (pi == 0u) ? useExtra2P0 : useExtra2Rest, qe, edgeCount,
                                revGateSq, revSlot + pi, (pi == 0u) ? doRevScatterP0 : doRevScatterRest,
                                reordEdgeAdjLo, reordEdgeAdjHi, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
    }
}

inline void msEmitEeTop4(
    bool doEmit, uint origE, uint lane, uint maxEePairs, thread const Top4& top,
    device const uint4* reordEdgeInfo, device atomic_uint* pairCounts,
    device uint* eePair0, device uint* eePair1
) {
    uint eB0 = MS_INVALID_ID, eB1 = MS_INVALID_ID, eB2 = MS_INVALID_ID, eB3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        uint ids[4] = { top.b0, top.b1, top.b2, top.b3 };
        for (uint k = 0u; k < 4u; k++) {
            if (ids[k] != MS_INVALID_ID) {
                uint o = reordEdgeInfo[ids[k] & MS_ID_MASK].z;
                if (o > origE) {
                    if (cnt == 0u) eB0 = o; else if (cnt == 1u) eB1 = o; else if (cnt == 2u) eB2 = o; else eB3 = o;
                    cnt++;
                }
            }
        }
    }
    msEmitSimdPairs(lane, cnt, origE, eB0, origE, eB1, origE, eB2, origE, eB3,
                    maxEePairs, &pairCounts[1], eePair0, eePair1);
}

// ============================================================================
// Kernel 6: Low-Register Temporal Reuse EE (clean steps, Epoch 3)
// ============================================================================
kernel void ms_reuse_ee(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* reordEdgeInfo [[buffer(2)]],
    device const uint4* vtTop4Slot [[buffer(3)]],
    device const uint4* meshletFaceReordEdges4 [[buffer(4)]],
    device const void* reordVertAdj8 [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* eePair0 [[buffer(7)]],
    device uint* eePair1 [[buffer(8)]],
    device const uint4* eeTop4In [[buffer(9)]],
    device uint4* eeTop4Out [[buffer(10)]],
    device uint4* eeRevIn [[buffer(11)]],
    device const uint4* reordEdgeAdjLo [[buffer(12)]],
    device const uint4* reordEdgeAdjHi [[buffer(13)]],
    device atomic_uint* doDiscFlag [[buffer(14)]],
    device uint* eeRevOut [[buffer(15)]],
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (re == 0u) atomic_store_explicit(&doDiscFlag[2u + (u.flagSlot ^ 1u)], kReuseScatter ? 1u : 0u, memory_order_relaxed);
    uint readRev = atomic_load_explicit(&doDiscFlag[2u + u.flagSlot], memory_order_relaxed);

    uint4 own = (re < u.edgeCount) ? eeTop4In[re] : uint4(MS_INVALID_ID);
    uint own0 = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    uint simdN1 = simd_shuffle_xor(own0, 1);

    Top4 top = msTop4Empty(u.queryRadiusSq);
    bool doEmit = false;
    uint origE = 0u;

    if (re < u.edgeCount) {
        uint4 eInfo = reordEdgeInfo[re];
        uint u0 = eInfo.x, u1 = eInfo.y, isLong = eInfo.w & 1u, compKey = eInfo.w >> 1u;
        origE = eInfo.z;
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
            uint maxSlot = u.meshletCount * MS_MAX_FACES;
            uint4 vt0Raw = vtTop4Slot[u0];
            uint4 vt1Raw = vtTop4Slot[u1];
            uint vt0x = vt0Raw.x & MS_ID_MASK;
            uint vt1x = vt1Raw.x & MS_ID_MASK;
            uint4 fe0 = (vt0x < maxSlot) ? meshletFaceReordEdges4[vt0x] : uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            uint4 fe1 = (vt1x < maxSlot && vt1x != vt0x) ? meshletFaceReordEdges4[vt1x] : uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            bool fe0Ok = (vt0x < maxSlot) && (kReuseScatter || fe0.w > origE);
            bool fe1Ok = (vt1x < maxSlot && vt1x != vt0x) && (kReuseScatter || fe1.w > origE);

            uint vt0y = (vt0Raw.y != MS_INVALID_ID) ? (vt0Raw.y & MS_ID_MASK) : MS_INVALID_ID;
            uint vt1y = (vt1Raw.y != MS_INVALID_ID) ? (vt1Raw.y & MS_ID_MASK) : MS_INVALID_ID;
            bool skip = (own.x == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount && !fe0Ok && !fe1Ok);
            if (skip) {
                skip = (vt0y >= maxSlot || meshletFaceReordEdges4[vt0y].w <= origE)
                    && (vt1y >= maxSlot || meshletFaceReordEdges4[vt1y].w <= origE);
            }

            if (skip) {
                eeTop4Out[re] = uint4(MS_INVALID_ID);
            } else {
                QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, compKey, pos4);
                float r2 = u.queryRadiusSq;
                float revGateSq = kReuseScatter ? (r2 * MS_EE_REVGATE_SCALE_SQ) : 0.0f;
                uint revSlot = kReuseScatter ? (((re * 2654435761u) + u.stepIdx) & 3u) : 0u;

                msReverifyOwnEdges(own, qe, u.edgeCount, reordEdgeInfo, pos4, top);
                if (hasRev) {
                    msTestEeQuad(rev, 4u, qe, u.edgeCount, 0.0f, 0u, false,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }

                // Current-step top-2 non-local VT faces per endpoint
                uint prevF = MS_INVALID_ID;
                for (uint qi = 0u; qi < 2u; qi++) {
                    uint fx = (qi == 0u) ? vt0x : vt1x;
                    uint fy = (qi == 0u) ? vt0y : vt1y;
                    for (uint fj = 0u; fj < 2u; fj++) {
                        uint fSlot = (fj == 0u) ? fx : fy;
                        if (fSlot >= maxSlot) continue;
                        if (fSlot == prevF || (qi == 1u && (fSlot == vt0x || fSlot == vt0y))) continue;
                        prevF = fSlot;
                        uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                        if (fe.w <= origE && !kReuseScatter) continue;
                        if ((qi != 0u || fj != 0u) && vt0x < maxSlot) {
                            if (fe.x == fe0.x || fe.x == fe0.y || fe.x == fe0.z) fe.x = MS_INVALID_ID;
                            if (fe.y == fe0.x || fe.y == fe0.y || fe.y == fe0.z) fe.y = MS_INVALID_ID;
                            if (fe.z == fe0.x || fe.z == fe0.y || fe.z == fe0.z) fe.z = MS_INVALID_ID;
                        }
                        uint rs = kReuseScatter ? (revSlot + ((qi + fj) & 3u)) : 0u;
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, revGateSq, rs, kReuseScatter,
                                     reordEdgeInfo, pos4, reordVertAdj8, kReuseScatter ? eeRevOut : nullptr, top);
                    }
                }

                // Topological self-neighbor propagation: 4 primary + 1 rotating extra (+ all 4 extra on midpoint refresh)
                uint4 adjLo = reordEdgeAdjLo[re];
                uint secSlot = 1u + (u.stepIdx % 3u);
                uint lastC0 = MS_INVALID_ID, lastSec = MS_INVALID_ID;
                for (uint k = 0u; k < 4u; k++) {
                    uint ne = msLane4(adjLo, k);
                    if (ne >= u.edgeCount) break;
                    uint4 nOwn = eeTop4In[ne];
                    if (nOwn.x == MS_INVALID_ID) continue;
                    uint c0 = nOwn.x & MS_ID_MASK;
                    if (c0 != lastC0) {
                        bool scatNb = kReuseScatter && (k < 2u);
                        msTestEeCand(qe, c0, u.edgeCount, revGateSq, revSlot + k, scatNb,
                                     reordEdgeInfo, pos4, reordVertAdj8, scatNb ? eeRevOut : nullptr, top);
                        lastC0 = c0;
                    }
                    uint rawSec = msLane4(nOwn, secSlot);
                    if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
                    if (rawSec != MS_INVALID_ID) {
                        uint sec = rawSec & MS_ID_MASK;
                        if (sec != lastSec && sec != lastC0) {
                            msTestEeCand(qe, sec, u.edgeCount, 0.0f, 0u, false,
                                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                            lastSec = sec;
                        }
                    }
                }
                if (adjLo.w < u.edgeCount) {
                    uint4 adjHi = reordEdgeAdjHi[re];
                    if (kReuseScatter) {
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = msLane4(adjHi, k);
                            if (ne >= u.edgeCount) break;
                            uint4 nOwn = eeTop4In[ne];
                            if (nOwn.x == MS_INVALID_ID) continue;
                            uint c0 = nOwn.x & MS_ID_MASK;
                            if (c0 != lastC0) {
                                msTestEeCand(qe, c0, u.edgeCount, revGateSq, revSlot + k, k < 2u,
                                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                                lastC0 = c0;
                            }
                            uint rawSec = msLane4(nOwn, secSlot);
                            if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
                            if (rawSec != MS_INVALID_ID) {
                                uint sec = rawSec & MS_ID_MASK;
                                if (sec != lastSec && sec != lastC0) {
                                    msTestEeCand(qe, sec, u.edgeCount, 0.0f, 0u, false,
                                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                                    lastSec = sec;
                                }
                            }
                        }
                    } else {
                        uint ne = ((u.stepIdx & 1u) == 0u) ? adjHi.x : adjHi.y;
                        if (ne < u.edgeCount) {
                            uint4 nOwn = eeTop4In[ne];
                            if (nOwn.x != MS_INVALID_ID) {
                                uint c0 = nOwn.x & MS_ID_MASK;
                                if (c0 != lastC0) {
                                    msTestEeCand(qe, c0, u.edgeCount, 0.0f, 0u, false,
                                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                                    lastC0 = c0;
                                }
                                uint rawSec = msLane4(nOwn, secSlot);
                                if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
                                if (rawSec != MS_INVALID_ID) {
                                    uint sec = rawSec & MS_ID_MASK;
                                    if (sec != lastSec && sec != lastC0) {
                                        msTestEeCand(qe, sec, u.edgeCount, 0.0f, 0u, false,
                                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                                    }
                                }
                            }
                        }
                    }
                }

                msTop4PromoteTop2(top);
                bool longEdge = kHasLongEdges && (isLong != 0u);
                if (simdN1 < u.edgeCount && (longEdge || top.worst == r2 || top.d0 < 0.72f * r2)) {
                    msTestEeCand(qe, simdN1, u.edgeCount, 0.0f, 0u, false,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
                if (longEdge || top.d0 < 0.72f * r2) {
                    bool extraWing = kReuseScatter || longEdge;
                    uint wingLim = (longEdge || (kReuseScatter && top.worst > 0.25f * r2)) ? 4u : 2u;
                    msExpandEdgeWings(wingLim, u.stepIdx, extraWing, extraWing,
                                      qe, u.edgeCount, revGateSq, revSlot, kReuseScatter, kReuseScatter,
                                      reordEdgeAdjLo, reordEdgeAdjHi, reordEdgeInfo, pos4, reordVertAdj8,
                                      kReuseScatter ? eeRevOut : nullptr, top);
                }

                msPromoteDiverseSlot0(top, r2);
                eeTop4Out[re] = msTop4Pack(top);
                doEmit = (top.b0 != MS_INVALID_ID);
            }
        } else {
            eeTop4Out[re] = uint4(MS_INVALID_ID);
        }
    }

    msEmitEeTop4(doEmit, origE, lane, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Kernel 7: Discovery EE (Epoch 4, discovery steps; single emitter of EE pairs)
// ============================================================================
kernel void ms_query_ee(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* reordEdgeInfo [[buffer(2)]],
    device const uint4* vtTop4Slot [[buffer(3)]],
    device const uint4* meshletFaceReordEdges4 [[buffer(4)]],
    device const void* reordVertAdj8 [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* eePair0 [[buffer(7)]],
    device uint* eePair1 [[buffer(8)]],
    device const uint4* eeTop4In [[buffer(9)]],
    device uint4* eeTop4Out [[buffer(10)]],
    device uint4* eeRevIn [[buffer(11)]],
    device uint* eeRevOut [[buffer(12)]],
    device const uint4* reordEdgeAdjLo [[buffer(13)]],
    device const uint4* reordEdgeAdjHi [[buffer(14)]],
    device const uint4* reordEdgeHop4 [[buffer(15)]],
    device const uint* eeLongCand [[buffer(16)]],
    device atomic_uint* eeLongCnt [[buffer(17)]],
    device atomic_uint* doDiscFlag [[buffer(18)]],
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (re == 0u) atomic_store_explicit(&doDiscFlag[2u + (u.flagSlot ^ 1u)], 1u, memory_order_relaxed);
    uint readRev = atomic_load_explicit(&doDiscFlag[2u + u.flagSlot], memory_order_relaxed);

    Top4 top = msTop4Empty(u.queryRadiusSq);
    bool doEmit = false;
    uint origE = 0u;

    if (re < u.edgeCount) {
        uint4 eInfo = reordEdgeInfo[re];
        uint u0 = eInfo.x, u1 = eInfo.y, isLong = eInfo.w & 1u, compKey = eInfo.w >> 1u;
        origE = eInfo.z;
        uint longCnt = kHasLongEdges
            ? min(4u, atomic_load_explicit(&eeLongCnt[re], memory_order_relaxed))
            : 0u;
        if (kHasLongEdges && longCnt > 0u) atomic_store_explicit(&eeLongCnt[re], 0u, memory_order_relaxed);

        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            uint maxSlot = u.meshletCount * MS_MAX_FACES;
            uint4 vt0 = vtTop4Slot[u0] & MS_ID_MASK;
            uint4 vt1 = vtTop4Slot[u1] & MS_ID_MASK;
            uint4 own = eeTop4In[re];
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);

            if (longCnt == 0u && vt0.x >= maxSlot && vt1.x >= maxSlot && own.x == MS_INVALID_ID && !hasRev) {
                eeTop4Out[re] = uint4(MS_INVALID_ID);
            } else {
                QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, compKey, pos4);
                float r2 = u.queryRadiusSq, revGateSq = r2 * MS_EE_REVGATE_SCALE_SQ;
                uint revSlot = ((re * 2654435761u) + u.stepIdx) & 3u;

                if (kHasLongEdges) {
                    for (uint k = 0u; k < longCnt; k++) {
                        msTestEeCand(qe, eeLongCand[re * 4u + k], u.edgeCount, 0.0f, 0u, false,
                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }
                msReverifyOwnEdges(own, qe, u.edgeCount, reordEdgeInfo, pos4, top);
                if (hasRev) {
                    msTestEeQuad(rev, 4u, qe, u.edgeCount, 0.0f, 0u, false,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }

                // All 4 VT faces from each endpoint (bilateral scatter on top-3 faces fj <= 2)
                for (uint qi = 0u; qi < 2u; qi++) {
                    uint4 vts = (qi == 0u) ? vt0 : vt1;
                    for (uint fj = 0u; fj < 4u; fj++) {
                        uint fSlot = msLane4(vts, fj);
                        if (fSlot >= maxSlot) continue;
                        if (qi == 1u && any(vt0 == fSlot)) continue;
                        bool doScat = (fj <= 2u);
                        uint4 fe4 = meshletFaceReordEdges4[fSlot];
                        if (fe4.w <= origE && !doScat) continue;
                        uint rs = revSlot + ((qi + fj) & 3u);
                        for (uint k = 0u; k < 3u; k++) {
                            msTestEeCand(qe, msLane4(fe4, k), u.edgeCount, revGateSq, rs + k, doScat,
                                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                        }
                    }
                }

                // Topological crease/2-ring fallback (always run for rest-close creases; otherwise when open)
                {
                    uint4 hop4 = reordEdgeHop4[re];
                    bool closeCrease = (hop4.x != MS_INVALID_ID) && ((hop4.x & MS_LOCAL_BIT) != 0u);
                    if (closeCrease || top.worst == r2) {
                        hop4.x = (hop4.x != MS_INVALID_ID) ? (hop4.x & MS_ID_MASK) : MS_INVALID_ID;
                        if (hop4.x < u.edgeCount) {
                            msTestEeQuad(hop4, 4u, qe, u.edgeCount, 0.0f, 0u, false,
                                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                        }
                    }
                }

                // Expand opposite-edge wings
                msTop4PromoteTop2(top);
                uint wingLim = ((kHasLongEdges && isLong != 0u) || (top.b0 != MS_INVALID_ID && top.worst > 0.25f * r2)) ? 4u : 2u;
                msExpandEdgeWings(wingLim, u.stepIdx, true, true, qe, u.edgeCount,
                                  revGateSq, revSlot, true, true,
                                  reordEdgeAdjLo, reordEdgeAdjHi, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);

                msPromoteDiverseSlot0(top, r2);
                eeTop4Out[re] = msTop4Pack(top);
                doEmit = (top.b0 != MS_INVALID_ID);
            }
        } else {
            eeTop4Out[re] = uint4(MS_INVALID_ID);
        }
    }

    msEmitEeTop4(doEmit, origE, lane, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}
