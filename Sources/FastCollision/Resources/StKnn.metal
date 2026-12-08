// =================================================================================================
// ST-kNN: Spatio-Temporal Top-K Self-Collision Detection for Deformable Meshes (Apple Metal)
//
// 4-Kernel Pipeline:
//   1. st_clear_hash  — Clears pair counters (+ hash counts & 2–8 KB L1 occupancy bitmask when
//                       doHash != 0) and packs float4(pos.xyz, as_float(compId)).
//   2. st_insert_hash — Populates a compact 4B direct-slot rotating face hash (L2-resident)
//                       and sets 1 occupancy bit per non-empty bucket (slot == 0 only).
//   3. st_prop_vt     — Morton-ordered per-vertex Top-4 VT propagation: temporal reuse, 1-ring
//                       Graph-JFA, bitmask-gated 2x2x2 rotating hash probe, target-face expansion.
//   4. st_prop_ee     — Morton-ordered per-edge canonical (oe > e) Top-4 EE propagation: temporal
//                       reuse, balanced Graph-JFA, VT-face-derived EE (zero edge hash), canonical
//                       non-1-ring 2-ring seeds, and target-edge expansion.
//
// Key Data Layout Invariants:
//   - pos4[v]        = float4(x, y, z, as_float(compId)) — free component ID on every vertex load.
//   - faces4[f]      = uint4(v0, v1, v2, compId)         — single 128-bit load per face candidate.
//   - edges2[e]      = uint2(u0, u1)                     — kept 8B/edge for L2 cache residency.
//   - faceEdges4[f]  = uint4(e0, e1, e2, maxEdgeId)      — O(1) whole-face canonical cull (fe.w <= e).
//   - faceHashMask   = 1 bit/bucket (2–8 KB)             — L1-resident empty-cell pre-filter.
//   - edgeAdj8[e*2]  = 6 balanced 1-ring neighbors in slots 0..5;
//                      2 closest canonical (nne > e) non-1-ring 2-ring seeds in fixed slots 6..7.
// =================================================================================================

#include <metal_stdlib>
using namespace metal;

constant uint INVALID_ID = 0xffffffffu;
constant uint CAND_K = 4u;
constant uint HASH_SLOTS_VT = 8u;
constant float LOCAL_CREASE_R2 = 0.0024f * 0.0024f; // 2.4 mm crease guard for sharp self-folds

// 48 bytes, 16-byte aligned; must stay layout-identical to Swift `StKnnParams`.
struct StMetalParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint maxVtPairs;
    uint maxEePairs;
    uint hashBuckets;
    uint hashMask;
    uint faceRotOffset; // precomputed (detectCount * 4099) % faceCount
    uint doHash;        // 1 = rebuild & probe rotating hash, 0 = hash-free ST-Prop
    float queryRadiusSq;
    float invCellSize;  // precomputed 1.0f / (queryRadius * 1.72f)
    uint _pad0;
};

inline uint hashCell3(int3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) + (uint(c.y) * 19349663u) + (uint(c.z) * 83492791u);
    return h & mask;
}

/// Exact squared point-to-triangle distance with a point-to-plane lower-bound early-out.
/// Returns `maxD2` immediately if the plane distance already equals or exceeds `maxD2`.
inline float triangleDistSqBounded(float3 a, float3 b, float3 c, float3 p, float maxD2) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;

    // Exact plane-distance lower bound: dPlane^2 / |n|^2 <= distSq(p, tri).
    // Guarded with (nn > 0.0f) so degenerate zero-area triangles fall through safely.
    float3 n = cross(ab, ac);
    float dPlane = dot(ap, n);
    float nn = dot(n, n);
    float dPlane2 = dPlane * dPlane;
    if (dPlane2 >= maxD2 * nn && nn > 0.0f) return maxD2;

    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);

    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }

    // Interior projection: reuse the already-computed plane distance when non-degenerate.
    if (nn > 0.0f) return dPlane2 / nn;
    float denom = 1.0f / (va + vb + vc);
    float3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return dot(diff, diff);
}

/// Exact squared distance between line segments (p1, p1 + d1) and (p2, p2 + d2).
inline float closestEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA,
                                       float3 p2, float3 d2, float e, float invE) {
    float3 r = p1 - p2;
    float f = dot(d2, r);
    float c = dot(d1, r);
    float b = dot(d1, d2);
    float ae = a * e;
    float denom = fma(a, e, -(b * b));
    float s = (denom > max(1.0e-12f, 1.0e-6f * ae)) ? saturate(fma(b, f, -(c * e)) / denom) : 0.0f;
    float t = fma(b, s, f) * invE;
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

// ---------- Kernel 1: Clear counters (+ hash counts & L1 bitmask when doHash != 0) & pack pos4 ----------
kernel void st_clear_hash(
    constant StMetalParams& u [[buffer(0)]],
    device uint* faceHashCount [[buffer(1)]],
    device const float* pos [[buffer(2)]],
    device atomic_uint* pairCounts [[buffer(3)]],
    device const uint* vertComp [[buffer(4)]],
    device float4* pos4Out [[buffer(5)]],
    device uint* faceHashMask [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (gid < u.vertexCount) {
        uint o = gid * 3u;
        pos4Out[gid] = float4(pos[o], pos[o + 1u], pos[o + 2u], as_type<float>(vertComp[gid]));
    }
    if (u.doHash != 0u) {
        uint maskWords = u.hashBuckets >> 5u;
        if (gid < maskWords) {
            faceHashMask[gid] = 0u;
        }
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
}

// ---------- Kernel 2: Compact 4B Lossy Rotating Direct-Slot Spatial Face Sampler + L1 Bitmask ----------
kernel void st_insert_hash(
    constant StMetalParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* faces4 [[buffer(2)]],
    device atomic_uint* faceHashCount [[buffer(3)]],
    device uint* faceHashSlots [[buffer(4)]],
    device atomic_uint* faceHashMask [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.faceCount) return;
    // Rotate insertion order each step so overflowing buckets sample different faces over time.
    uint f = gid + u.faceRotOffset;
    if (f >= u.faceCount) f -= u.faceCount;
    uint4 fv = faces4[f];
    float3 a = pos4[fv.x].xyz;
    float3 b = pos4[fv.y].xyz;
    float3 c = pos4[fv.z].xyz;
    float3 cent = (a + b + c) * (1.0f / 3.0f);
    int3 cell = int3(floor(cent * u.invCellSize));
    uint h = hashCell3(cell, u.hashMask);
    uint slot = atomic_fetch_add_explicit(&faceHashCount[h], 1u, memory_order_relaxed);
    if (slot == 0u) {
        atomic_fetch_or_explicit(&faceHashMask[h >> 5u], 1u << (h & 31u), memory_order_relaxed);
    }
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * HASH_SLOTS_VT + slot] = f;
    }
}

// ---------- Top-4 Register Cache Helpers ----------
inline void tryInsertTopK(uint candId, float d2, thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2) {
    if (d2 >= worstD2) return;
    bestId[worstIdx] = candId;
    bestD2[worstIdx] = d2;
    // Branchless tournament reduction to find the new worst slot among K=4 entries.
    uint w0 = (bestD2[1] > bestD2[0]) ? 1u : 0u;
    uint w1 = (bestD2[3] > bestD2[2]) ? 3u : 2u;
    worstIdx = (bestD2[w1] > bestD2[w0]) ? w1 : w0;
    worstD2 = bestD2[worstIdx];
}

inline bool alreadyInTopK(uint candId, thread const uint* bestId) {
    return (bestId[0] == candId) || (bestId[1] == candId) || (bestId[2] == candId) || (bestId[3] == candId);
}

inline bool isInAdj8(uint x, uint4 adj0, uint4 adj1) {
    return any(adj0 == x) || any(adj1 == x);
}

/// Evaluate a candidate face `f` against vertex `v` and update the Top-4 cache.
inline void evalFaceCand(
    uint v, uint myComp, float3 p, uint4 adj0, uint4 adj1, uint f,
    device const float4* pos4, device const uint4* faces4,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (f == INVALID_ID || alreadyInTopK(f, bestId)) return;
    uint4 fv = faces4[f];
    uint la = fv.x, lb = fv.y, lc = fv.z;

    // Cross-component faces cannot share a vertex or 1-ring neighbor with `v`.
    bool isLocal = false;
    if (fv.w == myComp) {
        if (v == la || v == lb || v == lc) return;
        isLocal = isInAdj8(la, adj0, adj1) || isInAdj8(lb, adj0, adj1) || isInAdj8(lc, adj0, adj1);
    }

    float3 a = pos4[la].xyz;
    float3 b = pos4[lb].xyz;
    float3 c = pos4[lc].xyz;
    float3 triLo = min(a, min(b, c));
    float3 triHi = max(a, max(b, c));
    float3 gap = max(max(p - triHi, triLo - p), float3(0.0f));
    float gap2 = dot(gap, gap);
    float limitD2 = isLocal ? min(worstD2, LOCAL_CREASE_R2) : worstD2;
    if (gap2 >= limitD2) return;

    float d2 = triangleDistSqBounded(a, b, c, p, limitD2);
    if (d2 < limitD2) {
        tryInsertTopK(f, d2, bestId, bestD2, worstIdx, worstD2);
    }
}

/// Pull top-2 temporal face candidates from one 1-ring neighbor vertex in a single uint2 load.
inline void pullVtNeighbor(
    uint nv, uint v, uint myComp, float3 p, uint4 adj0, uint4 adj1,
    device const uint2* vtCandIn2, device const float4* pos4, device const uint4* faces4,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (nv == INVALID_ID) return;
    uint2 c2 = vtCandIn2[nv * 2u];
    if (c2.x == INVALID_ID) return;
    evalFaceCand(v, myComp, p, adj0, adj1, c2.x, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
    evalFaceCand(v, myComp, p, adj0, adj1, c2.y, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
}

// ---------- Kernel 3: Morton-Ordered Spatio-Temporal Graph-JFA + L1 Bitmask VT Propagation ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* faces4 [[buffer(2)]],
    device const uint4* vertAdj8 [[buffer(3)]],
    device const uint4* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint4* vtCandIn [[buffer(7)]],
    device uint4* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device const uint* faceHashMask [[buffer(12)]],
    device const uint* vertOrder [[buffer(13)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bestId[CAND_K] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
    uint emitCnt = 0u;
    uint v = 0u;

    if (tid < u.vertexCount) {
        v = vertOrder[tid];
        uint4 own = vtCandIn[v];
        uint4 adj0 = vertAdj8[v * 2u];
        uint4 adj1 = vertAdj8[v * 2u + 1u];
        device const uint2* vtCandIn2 = (device const uint2*)vtCandIn;

        // Early-out on hash-free odd steps when neither `v` nor its 1-ring holds any seed.
        bool run = (u.doHash != 0u) || (own.x != INVALID_ID);
        if (!run) {
            run = (adj0.x != INVALID_ID && vtCandIn2[adj0.x * 2u].x != INVALID_ID)
               || (adj0.y != INVALID_ID && vtCandIn2[adj0.y * 2u].x != INVALID_ID)
               || (adj0.z != INVALID_ID && vtCandIn2[adj0.z * 2u].x != INVALID_ID)
               || (adj0.w != INVALID_ID && vtCandIn2[adj0.w * 2u].x != INVALID_ID)
               || (adj1.x != INVALID_ID && vtCandIn2[adj1.x * 2u].x != INVALID_ID)
               || (adj1.y != INVALID_ID && vtCandIn2[adj1.y * 2u].x != INVALID_ID);
        }

        if (!run) {
            vtCandOut[v] = uint4(INVALID_ID);
        } else {
            float4 p4 = pos4[v];
            float3 p = p4.xyz;
            uint myComp = as_type<uint>(p4.w);
            float trackR2 = u.queryRadiusSq;

            float bestD2[CAND_K] = { trackR2, trackR2, trackR2, trackR2 };
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalFaceCand(v, myComp, p, adj0, adj1, own.x, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, myComp, p, adj0, adj1, own.y, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, myComp, p, adj0, adj1, own.z, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, myComp, p, adj0, adj1, own.w, pos4, faces4, bestId, bestD2, worstIdx, worstD2);

            // 2) Graph-JFA: pull top-2 temporal candidates from up to 6 1-ring vertex neighbors
            pullVtNeighbor(adj0.x, v, myComp, p, adj0, adj1, vtCandIn2, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            pullVtNeighbor(adj0.y, v, myComp, p, adj0, adj1, vtCandIn2, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            pullVtNeighbor(adj0.z, v, myComp, p, adj0, adj1, vtCandIn2, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            pullVtNeighbor(adj0.w, v, myComp, p, adj0, adj1, vtCandIn2, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            pullVtNeighbor(adj1.x, v, myComp, p, adj0, adj1, vtCandIn2, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            pullVtNeighbor(adj1.y, v, myComp, p, adj0, adj1, vtCandIn2, pos4, faces4, bestId, bestD2, worstIdx, worstD2);

            // 3) Amortized 2x2x2 rotating spatial hash probe gated by 8KB L1 occupancy bitmask
            if (u.doHash != 0u) {
                int3 c0 = int3(floor(p * u.invCellSize - 0.5f));
                for (int dz = 0; dz <= 1; dz++) {
                    for (int dy = 0; dy <= 1; dy++) {
                        for (int dx = 0; dx <= 1; dx++) {
                            uint h = hashCell3(c0 + int3(dx, dy, dz), u.hashMask);
                            if ((faceHashMask[h >> 5u] & (1u << (h & 31u))) == 0u) continue;
                            uint cnt = faceHashCount[h];
                            if (cnt == 0u) continue;
                            cnt = min(cnt, HASH_SLOTS_VT);
                            uint hBase = h * HASH_SLOTS_VT;
                            for (uint s = 0u; s < cnt; s++) {
                                evalFaceCand(v, myComp, p, adj0, adj1, faceHashSlots[hBase + s], pos4, faces4, bestId, bestD2, worstIdx, worstD2);
                            }
                        }
                    }
                }
            }

            // 4) Target-mesh 1-ring face expansion around the closest hit, then place top-2 in slots [0..1]
            //    so next-substep Graph-JFA pulls and odd-step VT-derived EE see the closest faces first.
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestF0 = bestId[min0];
            if (bestF0 != INVALID_ID) {
                uint4 fa = faceAdj4[bestF0];
                evalFaceCand(v, myComp, p, adj0, adj1, fa.x, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
                evalFaceCand(v, myComp, p, adj0, adj1, fa.y, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
                evalFaceCand(v, myComp, p, adj0, adj1, fa.z, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
                for (uint k = 0u; k < CAND_K; k++) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                uint tid = bestId[0]; float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint min1 = 1u;
            for (uint k = 2u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                uint tid = bestId[1]; float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            vtCandOut[v] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            // Compact valid face IDs in-place to avoid an extra emitF[4] register array.
            for (uint k = 0u; k < CAND_K; k++) {
                if (bestId[k] != INVALID_ID) {
                    bestId[emitCnt++] = bestId[k];
                }
            }
        }
    }

    // SIMDgroup-coalesced output emit (1 atomic per 32-lane SIMDgroup).
    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[0], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
        for (uint k = 0u; k < maxW; k++) {
            vtPairV[dst + k] = v;
            vtPairF[dst + k] = bestId[k];
        }
    }
}

/// Evaluate a canonical candidate edge `oe > e` against edge `e = (u0, u1)` and update Top-4.
inline void evalEdgeCand(
    uint e, uint myComp, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread bool& adjLoaded, thread uint4& u0a0, thread uint4& u0a1, thread uint4& u1a0, thread uint4& u1a1,
    uint oe, device const float4* pos4, device const uint2* edges2, device const uint4* vertAdj8,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    // Enforce canonical ordering (oe > e) BEFORE Top-4 insertion so cache slots are never
    // occupied by lower-ID edges that would be dropped at emit time.
    if (oe == INVALID_ID || oe <= e || alreadyInTopK(oe, bestId)) return;
    uint2 ev = edges2[oe];
    uint v0 = ev.x, v1 = ev.y;
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;

    float4 q04 = pos4[v0];
    float3 q0 = q04.xyz;
    float3 q1 = pos4[v1].xyz;
    float3 loQ = min(q0, q1);
    float3 hiQ = max(q0, q1);
    float3 gap = max(max(loP - hiQ, loQ - hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worstD2) return;

    // Lazy 1-ring exclusion: only load endpoint vertAdj8 tables on same-component hits that
    // pass the AABB test. Cross-component pairs skip all 1-ring memory reads and comparisons.
    bool isLocal = false;
    if (as_type<uint>(q04.w) == myComp) {
        if (!adjLoaded) {
            u0a0 = vertAdj8[u0 * 2u];
            u0a1 = vertAdj8[u0 * 2u + 1u];
            u1a0 = vertAdj8[u1 * 2u];
            u1a1 = vertAdj8[u1 * 2u + 1u];
            adjLoaded = true;
        }
        isLocal = isInAdj8(v0, u0a0, u0a1) || isInAdj8(v1, u0a0, u0a1)
               || isInAdj8(v0, u1a0, u1a1) || isInAdj8(v1, u1a0, u1a1);
        if (isLocal && gap2 >= LOCAL_CREASE_R2) return;
    }

    float3 d2 = q1 - q0;
    float eLenSq = dot(d2, d2);
    float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    float limitD2 = isLocal ? min(worstD2, LOCAL_CREASE_R2) : worstD2;
    if (dist2 < limitD2) {
        tryInsertTopK(oe, dist2, bestId, bestD2, worstIdx, worstD2);
    }
}

/// Pull top-2 temporal edge candidates from an adjacent edge in a single uint2 load.
inline void pullEeNeighbor2(
    uint ne, uint e, uint myComp, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread bool& adjLoaded, thread uint4& u0a0, thread uint4& u0a1, thread uint4& u1a0, thread uint4& u1a1,
    device const uint2* eeCandIn2, device const float4* pos4, device const uint2* edges2, device const uint4* vertAdj8,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (ne == INVALID_ID) return;
    uint2 c2 = eeCandIn2[ne * 2u];
    if (c2.x == INVALID_ID) return;
    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, c2.x, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, c2.y, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
}

/// Pull top-1 temporal edge candidate from an adjacent edge.
inline void pullEeNeighbor1(
    uint ne, uint e, uint myComp, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread bool& adjLoaded, thread uint4& u0a0, thread uint4& u0a1, thread uint4& u1a0, thread uint4& u1a1,
    device const uint2* eeCandIn2, device const float4* pos4, device const uint2* edges2, device const uint4* vertAdj8,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (ne == INVALID_ID) return;
    uint c0 = eeCandIn2[ne * 2u].x;
    if (c0 == INVALID_ID) return;
    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, c0, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
}

/// Evaluate the 3 edges of face `f`, rejecting the whole face if maxEdgeId (`fe.w`) <= e.
inline void evalFaceEdges(
    uint f, uint e, uint myComp, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread bool& adjLoaded, thread uint4& u0a0, thread uint4& u0a1, thread uint4& u1a0, thread uint4& u1a1,
    device const uint4* faceEdges4, device const float4* pos4, device const uint2* edges2, device const uint4* vertAdj8,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (f == INVALID_ID) return;
    uint4 fe = faceEdges4[f];
    if (fe.w <= e) return; // All 3 edges of face f have ID <= e (non-canonical).
    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, fe.x, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, fe.y, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, fe.z, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
}

// ---------- Kernel 4: Morton-Ordered Canonical VT-Face-Derived + Graph-JFA EE Propagation ----------
kernel void st_prop_ee(
    constant StMetalParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint2* edges2 [[buffer(2)]],
    device const uint4* edgeAdj8 [[buffer(3)]],
    device const uint4* vtCandOut [[buffer(4)]],
    device const uint4* faceEdges4 [[buffer(5)]],
    device const uint4* eeCandIn [[buffer(6)]],
    device uint4* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const uint4* vertAdj8 [[buffer(11)]],
    device const uint4* edgeVertsOrdered [[buffer(12)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bestId[CAND_K] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
    uint emitCnt = 0u;
    uint e = 0u;

    if (tid < u.edgeCount) {
        uint4 eo = edgeVertsOrdered[tid];
        uint u0 = eo.x;
        uint u1 = eo.y;
        e = eo.z;

        uint4 vt0 = vtCandOut[u0];
        uint4 vt1 = vtCandOut[u1];
        uint4 own = eeCandIn[e];
        uint4 ea0 = edgeAdj8[e * 2u];
        uint4 ea1 = edgeAdj8[e * 2u + 1u];

        // Fixed slots 6..7 (ea1.zw) hold the 2 closest canonical non-1-ring 2-ring seeds.
        // Probed only when doHash != 0 so inactive edges still early-out on odd substeps.
        uint hop2a = (u.doHash != 0u && ea1.z != INVALID_ID && ea1.z > e) ? ea1.z : INVALID_ID;
        uint hop2b = (u.doHash != 0u && ea1.w != INVALID_ID && ea1.w > e) ? ea1.w : INVALID_ID;

        device const uint2* eeCandIn2 = (device const uint2*)eeCandIn;
        bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID)
                    || (hop2a != INVALID_ID) || (hop2b != INVALID_ID);
        if (!hasSeed) {
            hasSeed = (ea0.x != INVALID_ID && eeCandIn2[ea0.x * 2u].x != INVALID_ID)
                   || (ea0.y != INVALID_ID && eeCandIn2[ea0.y * 2u].x != INVALID_ID)
                   || (ea0.z != INVALID_ID && eeCandIn2[ea0.z * 2u].x != INVALID_ID)
                   || (ea0.w != INVALID_ID && eeCandIn2[ea0.w * 2u].x != INVALID_ID)
                   || (ea1.x != INVALID_ID && eeCandIn2[ea1.x * 2u].x != INVALID_ID)
                   || (ea1.y != INVALID_ID && eeCandIn2[ea1.y * 2u].x != INVALID_ID);
        }

        if (!hasSeed) {
            eeCandOut[e] = uint4(INVALID_ID);
        } else {
            float4 p04 = pos4[u0];
            float3 p0 = p04.xyz;
            uint myComp = as_type<uint>(p04.w);
            float3 p1 = pos4[u1].xyz;
            float3 d1 = p1 - p0;
            float aLenSq = dot(d1, d1);
            float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
            float3 loP = min(p0, p1);
            float3 hiP = max(p0, p1);
            float trackR2 = u.queryRadiusSq;

            bool adjLoaded = false;
            uint4 u0a0 = uint4(INVALID_ID), u0a1 = uint4(INVALID_ID);
            uint4 u1a0 = uint4(INVALID_ID), u1a1 = uint4(INVALID_ID);

            float bestD2[CAND_K] = { trackR2, trackR2, trackR2, trackR2 };
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, own.x, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, own.y, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, own.z, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, own.w, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);

            // 2) Graph-JFA: pull top-2 from primary balanced pair (u0, u1) + top-1 from remaining 4 neighbors
            pullEeNeighbor2(ea0.x, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, eeCandIn2, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            pullEeNeighbor2(ea0.y, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, eeCandIn2, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            pullEeNeighbor1(ea0.z, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, eeCandIn2, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            pullEeNeighbor1(ea0.w, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, eeCandIn2, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            pullEeNeighbor1(ea1.x, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, eeCandIn2, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            pullEeNeighbor1(ea1.y, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, eeCandIn2, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);

            // 3) VT-Face-Derived EE (zero edge hash): vt0 and vt1 are each duplicate-free and have
            //    their top-2 closest faces in .xy. Test top-2/endpoint on odd steps, all 4 on even steps,
            //    deduplicating vt1 against vt0 with a single SIMD `any(vt0 == f)` check.
            evalFaceEdges(vt0.x, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            evalFaceEdges(vt0.y, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            if (u.doHash != 0u) {
                evalFaceEdges(vt0.z, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                evalFaceEdges(vt0.w, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            }
            if (vt1.x != INVALID_ID && !any(vt0 == vt1.x)) {
                evalFaceEdges(vt1.x, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            }
            if (vt1.y != INVALID_ID && !any(vt0 == vt1.y)) {
                evalFaceEdges(vt1.y, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            }
            if (u.doHash != 0u) {
                if (vt1.z != INVALID_ID && !any(vt0 == vt1.z)) {
                    evalFaceEdges(vt1.z, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                }
                if (vt1.w != INVALID_ID && !any(vt0 == vt1.w)) {
                    evalFaceEdges(vt1.w, e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, faceEdges4, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 3b) Same-mesh non-1-ring 2-ring seeds (discovers valid same-layer pairs on fine meshes)
            if (hop2a != INVALID_ID) {
                evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, hop2a, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            }
            if (hop2b != INVALID_ID) {
                evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, hop2b, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
            }

            // 4) Target-mesh 1-ring edge expansion around closest hit (4 on odd steps, 6 on even steps)
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestE0 = bestId[min0];
            if (bestE0 != INVALID_ID) {
                uint4 se0 = edgeAdj8[bestE0 * 2u];
                evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, se0.x, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, se0.y, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, se0.z, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, se0.w, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                if (u.doHash != 0u) {
                    uint4 se1 = edgeAdj8[bestE0 * 2u + 1u];
                    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, se1.x, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                    evalEdgeCand(e, myComp, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjLoaded, u0a0, u0a1, u1a0, u1a1, se1.y, pos4, edges2, vertAdj8, bestId, bestD2, worstIdx, worstD2);
                }
                for (uint k = 0u; k < CAND_K; k++) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                uint tid = bestId[0]; float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint min1 = 1u;
            for (uint k = 2u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                uint tid = bestId[1]; float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            eeCandOut[e] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            // Compact valid edge IDs in-place (every non-INVALID entry is already canonical > e).
            for (uint k = 0u; k < CAND_K; k++) {
                if (bestId[k] != INVALID_ID) {
                    bestId[emitCnt++] = bestId[k];
                }
            }
        }
    }

    // SIMDgroup-coalesced output emit (1 atomic per 32-lane SIMDgroup).
    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[1], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
        for (uint k = 0u; k < maxW; k++) {
            eePair0[dst + k] = e;
            eePair1[dst + k] = bestId[k];
        }
    }
}
