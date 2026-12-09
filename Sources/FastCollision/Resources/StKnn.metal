#include <metal_stdlib>
using namespace metal;

#include "fcd_gpu_common.h"

constant uint INVALID_ID = FCD_INVALID_ID;
constant uint CAND_STRIDE = FCD_CAND_STRIDE;
constant uint CAND_K = FCD_CAND_K;
constant uint HASH_SLOTS_VT = FCD_HASH_SLOTS_VT;
constant float LOCAL_CREASE_R2 = FCD_LOCAL_CREASE_R2;

// Compile-time specializations bound by CollisionPipelines.swift:
//   0: kAlwaysHash  — hash is guaranteed active this substep (strips off-hash/CFL branches)
//   1: kRemap       — buffers are physically re-indexed in Morton order
//   2: kCompactTopo — vertAdj8/vertGraph8/faceAdj4/edgeAdj8 are stored as Int16 signed deltas from self
constant bool kAlwaysHash  [[function_constant(0)]];
constant bool kRemap       [[function_constant(1)]];
constant bool kCompactTopo [[function_constant(2)]];

typedef FcdStParams StMetalParams;
typedef FcdStFaceGeo StFaceGeo;
typedef FcdStEdgeGeo StEdgeGeo;
typedef FcdStTop4 StTop4;
typedef FcdStVtTop4 StVtTop4;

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
    return fcd_hash_cell3(c.x, c.y, c.z, mask);
}

inline float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    return fcd_tri_dist_sq_branchless(a, b, c, p);
}

inline float closestEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA,
                                       float3 p2, float3 d2, float e, float invE) {
    return fcd_edge_dist_sq_st(p1, d1, a, invA, p2, d2, e, invE);
}

// ---------- Kernel 0: Fused Ping-Pong CFL Motion Check + Indirect-Args Write (+ Morton Pos Gather) ----------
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
    uint slot = u.detectCount & 1u;
    if (v == 0u) {
        uint next = 1u - slot;
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&doHashFlag[next], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[next * 4u], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[(2u + slot) * 4u], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[(2u + next) * 4u], 0u, memory_order_relaxed);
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
        uint clearTg = (((u.hashBuckets + 3u) >> 2u) + 255u) >> 8u;
        atomic_store_explicit(&doHashFlag[slot], 1u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[slot * 4u], clearTg, memory_order_relaxed);
    }
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts (+ Morton Pos Gather) ----------
kernel void st_clear_hash(
    constant StMetalParams& u [[buffer(0)]],
    device uint* faceHashCount [[buffer(1)]],
    device atomic_uint* pairCounts [[buffer(2)]],
    device atomic_uint* doHashFlag [[buffer(3)]],
    device atomic_uint* indirectArgs [[buffer(4)]],
    device const float* pos [[buffer(5), function_constant(kRemap)]],
    device float* stPos [[buffer(6), function_constant(kRemap)]],
    device const uint* vertPerm [[buffer(7), function_constant(kRemap)]],
    constant uint& forgetBuild [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot = u.detectCount & 1u;
    if (gid == 0u) {
        uint next = 1u - slot;
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&doHashFlag[next], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[next * 4u], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[(2u + slot) * 4u], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[(2u + next) * 4u], 0u, memory_order_relaxed);
        if (forgetBuild != 0u) {
            atomic_store_explicit(&doHashFlag[slot], 0u, memory_order_relaxed);
            atomic_store_explicit(&doHashFlag[2], 0u, memory_order_relaxed);
            atomic_store_explicit(&doHashFlag[3], 0u, memory_order_relaxed);
            atomic_store_explicit(&indirectArgs[slot * 4u], 0u, memory_order_relaxed);
        }
    }
    if (kRemap && gid < u.vertexCount) {
        writeV3(stPos, gid, readV3(pos, vertPerm[gid]));
    }
    if ((u.doHash & FCD_ST_DO_HASH_MASK) == 0u && atomic_load_explicit(&doHashFlag[slot], memory_order_relaxed) == 0u) return;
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
// up to WIDE_FACE_MAX_CELLS cells (beyond that, centroid only). Extra entries only take
// free slots so they never displace a face filed under its own centroid.
constant int WIDE_FACE_SPAN = 2;
constant uint WIDE_FACE_MAX_CELLS = 4096u;

inline void fileFaceInBucket(uint f, uint h, uint detectCount,
                             device atomic_uint* faceHashCount, device uint* faceHashSlots, bool extra = false) {
    uint slot = atomic_fetch_add_explicit(&faceHashCount[h], 1u, memory_order_relaxed);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    } else if (!extra) {
        uint r = fcd_st_reservoir_slot(f, detectCount, slot);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
    }
}

// ---------- Kernel 2: Per-Step Geometry Records + Cooperative Wide-Face Filing + Long-Edge Queue ----------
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
    device uint* longEdgeQueue [[buffer(9)]],
    device atomic_uint* indirectArgs [[buffer(10)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint cflSlot = u.detectCount & 1u;
    bool refresh = ((u.doHash & FCD_ST_DO_HASH_MASK) != 0u) || (hashState[cflSlot] != 0u);
    if (gid == 0u && refresh) {
        hashState[2] = u.detectCount;
        hashState[3] = as_type<uint>(u.invHashCell);
    }
    bool isLong = false;
    if (gid < u.edgeCount) {
        uint eo = gid * 2u;
        uint v0 = edges[eo], v1 = edges[eo + 1u];
        float3 p0 = readV3(pos, v0);
        float3 p1 = readV3(pos, v1);
        StEdgeGeo g;
        g.p0 = float4(p0, as_type<float>(v0));
        g.p1 = float4(p1, as_type<float>(v1));
        edgeGeo[gid] = g;
        float3 d1 = p1 - p0;
        isLong = dot(d1, d1) > 4.0f * (u.queryRadius * u.queryRadius);
    }
    if (simd_any(isLong)) {
        uint mask = uint(simd_vote::vote_t(simd_ballot(isLong)));
        uint base = 0u;
        if (lane == 0u) {
            base = atomic_fetch_add_explicit(&indirectArgs[(2u + cflSlot) * 4u], popcount(mask), memory_order_relaxed);
        }
        base = simd_broadcast_first(base);
        if (isLong) {
            uint qIdx = base + popcount(mask & ((1u << lane) - 1u));
            if (qIdx < u.edgeCount) {
                longEdgeQueue[qIdx] = gid;
            }
        }
    }

    bool wide = false;
    uint f = gid;
    int3 cell(0), lo(0), span(0);
    if (gid < u.faceCount) {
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

        if (refresh) {
            float3 cent = (a + b + c) * (1.0f / 3.0f);
            cell = int3(floor(cent * u.invHashCell));
            lo = int3(floor(min(a, min(b, c)) * u.invHashCell));
            int3 hi = int3(floor(max(a, max(b, c)) * u.invHashCell));
            span = hi - lo + 1;
            wide = max(span.x, max(span.y, span.z)) > WIDE_FACE_SPAN
                && uint(span.x) * uint(span.y) * uint(span.z) <= WIDE_FACE_MAX_CELLS;
            if (!wide) {
                fileFaceInBucket(f, hashCell3(cell, u.hashMask), u.detectCount, faceHashCount, faceHashSlots, false);
            }
        }
    }

    if (simd_any(wide)) {
        uint wideMask = uint(simd_vote::vote_t(simd_ballot(wide)));
        while (wideMask != 0u) {
            uint src = ctz(wideMask);
            wideMask &= (wideMask - 1u);
            uint wf = simd_shuffle(f, ushort(src));
            int lx = simd_shuffle(lo.x, ushort(src));
            int ly = simd_shuffle(lo.y, ushort(src));
            int lz = simd_shuffle(lo.z, ushort(src));
            int sx = simd_shuffle(span.x, ushort(src));
            int sy = simd_shuffle(span.y, ushort(src));
            int sz = simd_shuffle(span.z, ushort(src));
            int cx = simd_shuffle(cell.x, ushort(src));
            int cy = simd_shuffle(cell.y, ushort(src));
            int cz = simd_shuffle(cell.z, ushort(src));
            uint sxy = uint(sx) * uint(sy);
            uint total = sxy * uint(sz);
            for (uint idx = lane; idx < total; idx += 32u) {
                uint iz = idx / sxy;
                uint rem = idx - iz * sxy;
                uint iy = rem / uint(sx);
                uint ix = rem - iy * uint(sx);
                int x = lx + int(ix), y = ly + int(iy), z = lz + int(iz);
                bool home = (x == cx && y == cy && z == cz);
                fileFaceInBucket(wf, hashCell3(int3(x, y, z), u.hashMask), u.detectCount,
                                 faceHashCount, faceHashSlots, !home);
            }
        }
    }
}

// 1-ring vertex adjacency decoded once per active query from either Int16 deltas or UInt32 IDs.
struct DirectNeighbors {
    uint4 first;
    uint4 second;
};

inline bool isDirectNeighbor(uint target, thread const DirectNeighbors& ring) {
    return any(ring.first == target) || any(ring.second == target);
}

inline uint decodeDelta16(short d, uint base) {
    return (d == -32768) ? INVALID_ID : uint(int(base) + int(d));
}

inline uint4 decodeDelta16x4(short4 d, uint base) {
    return select(uint4(int4(int(base)) + int4(d)), uint4(INVALID_ID), d == short4(-32768));
}

inline DirectNeighbors loadVertAdj8(device const uint* raw, uint baseV) {
    if (kCompactTopo) {
        device const short4* p = (device const short4*)raw;
        return DirectNeighbors{ decodeDelta16x4(p[baseV * 2u], baseV),
                                decodeDelta16x4(p[baseV * 2u + 1u], baseV) };
    }
    return ((device const DirectNeighbors*)raw)[baseV];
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
        bool isLocal = isDirectNeighbor(la, ring)
                    || isDirectNeighbor(lb, ring)
                    || isDirectNeighbor(lc, ring);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return;
        top.insert(f, d2, isLocal);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Rotating Spatial Sampler VT Propagation ----------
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
    device const uint* vertAdj8Raw [[buffer(17)]],
    device const uint* vertPerm [[buffer(18), function_constant(kRemap)]],
    device const uint* facePerm [[buffer(19), function_constant(kRemap)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint4 emitF = uint4(INVALID_ID);
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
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
            const DirectNeighbors ring = loadVertAdj8(vertAdj8Raw, v);
            float3 p = readV3(pos, v);
            const bool fastBudget = (u.doHash & FCD_ST_FLAG_FAST_BUDGET) != 0u;
            if ((u.doHash & FCD_ST_DO_HASH_MASK) == 2u || (!kAlwaysHash && effDoHash != 0u)) {
                prevPos4[v] = float4(p, 0.0f);
            }
            float trackR2 = u.queryRadius * u.queryRadius;

            StVtTop4 top;
            top.init(trackR2);

            evalFaceCand(v, p, ring, own.x, faceGeo, top);
            evalFaceCand(v, p, ring, own.y, faceGeo, top);
            evalFaceCand(v, p, ring, own.z, faceGeo, top);
            evalFaceCand(v, p, ring, own.w, faceGeo, top);

            if (hasRev) {
                evalFaceCand(v, p, ring, rev.x, faceGeo, top);
                evalFaceCand(v, p, ring, rev.y, faceGeo, top);
                evalFaceCand(v, p, ring, rev.z, faceGeo, top);
                evalFaceCand(v, p, ring, rev.w, faceGeo, top);
            }

            const uint vtGraphLim = fastBudget ? 3u : 6u;
            for (uint k = 0u; k < vtGraphLim; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv == INVALID_ID) continue;
                uint4 seeds = ((device const uint4*)vtCandIn)[nv];
                if (seeds.x != INVALID_ID) {
                    evalFaceCand(v, p, ring, seeds.x, faceGeo, top);
                    if (!fastBudget && !kAlwaysHash && effDoHash == 0u && seeds.y != INVALID_ID) {
                        evalFaceCand(v, p, ring, seeds.y, faceGeo, top);
                    }
                }
            }

            if ((kAlwaysHash || effDoHash != 0u) && top.d3 > 0.0f) {
                float invC = u.invHashCell;
                int3 c0 = int3(floor(p * invC - 0.5f));
                uint hx0 = uint(c0.x) * 73856093u;
                uint hy0 = uint(c0.y) * 19349663u;
                uint hz0 = uint(c0.z) * 83492791u;
                for (uint dz = 0u; dz <= 1u; dz++) {
                    uint hz = hz0 + dz * 83492791u;
                    for (uint dy = 0u; dy <= 1u; dy++) {
                        uint hyz = hy0 + dy * 19349663u + hz;
                        for (uint dx = 0u; dx <= 1u; dx++) {
                            if (top.d3 == 0.0f) break;
                            uint h = (hx0 + dx * 73856093u + hyz) & u.hashMask;
                            uint cnt = faceHashCount[h];
                            if (cnt == 0u) continue;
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

            uint expansions = uint(top.id0 != INVALID_ID) + uint(top.id1 != INVALID_ID)
                            + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
            if (fastBudget && expansions > 1u) expansions = 1u;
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
                            uint oppV = !isDirectNeighbor(fa, ring) ? fa
                                      : (!isDirectNeighbor(fb, ring) ? fb
                                      : (!isDirectNeighbor(fc, ring) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomic_store_explicit(&vtRevOut[oppV * 4u + 3u], ((k + u.detectCount) & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                            }
                        }
                    }
                }
                emitF = uint4(top.id0, top.id1, top.id2, top.id3);
                emitCnt = 1u + uint(top.id1 != INVALID_ID) + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
            }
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
        uint extV = (maxW > 0u && kRemap) ? vertPerm[v] : v;
        if (maxW > 0u) { vtPairV[dst]      = extV; vtPairF[dst]      = kRemap ? facePerm[emitF.x] : emitF.x; }
        if (maxW > 1u) { vtPairV[dst + 1u] = extV; vtPairF[dst + 1u] = kRemap ? facePerm[emitF.y] : emitF.y; }
        if (maxW > 2u) { vtPairV[dst + 2u] = extV; vtPairF[dst + 2u] = kRemap ? facePerm[emitF.z] : emitF.z; }
        if (maxW > 3u) { vtPairV[dst + 3u] = extV; vtPairF[dst + 3u] = kRemap ? facePerm[emitF.w] : emitF.w; }
    }
}

inline void evalEdgeCand(
    uint extE, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread const DirectNeighbors& adjU0,
    thread const DirectNeighbors& adjU1,
    uint oe, device const StEdgeGeo* edgeGeo, device const uint* edgePerm,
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
        if (dist2 >= LOCAL_CREASE_R2 &&
            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return;
        top.insert(oe, dist2);
    }
}

// ---------- Kernel 4a: Short-Edge VT-Face-Derived + Graph-JFA EE Propagation ----------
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
    device const uint* vertAdj8Raw [[buffer(11)]],
    device const uint* faceHashCount [[buffer(12)]],
    device const uint* faceHashSlots [[buffer(13)]],
    device const uint* doHashFlag [[buffer(14)]],
    device uint* eeRevIn [[buffer(15)]],
    device atomic_uint* eeRevOut [[buffer(16)]],
    device const uint* edgePerm [[buffer(17), function_constant(kRemap)]],
    uint e [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint4 emitE = uint4(INVALID_ID);
    uint emitCnt = 0u;
    uint extE = e;

    if (e < u.edgeCount) {
        const StEdgeGeo self = edgeGeo[e];
        float3 p0 = self.p0.xyz;
        float3 p1 = self.p1.xyz;
        float3 d1 = p1 - p0;
        float aLenSq = dot(d1, d1);
        float trackR2 = u.queryRadius * u.queryRadius;
        if (aLenSq <= 4.0f * trackR2) {
            uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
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
            if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
                ((device uint4*)eeCandOut)[e] = uint4(INVALID_ID);
            } else {
                extE = kRemap ? edgePerm[e] : e;
                float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
                float3 loP = min(p0, p1);
                float3 hiP = max(p0, p1);

                const DirectNeighbors adjU0 = loadVertAdj8(vertAdj8Raw, u0);
                const DirectNeighbors adjU1 = loadVertAdj8(vertAdj8Raw, u1);

                StTop4 top;
                top.init(trackR2);

                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, edgeGeo, edgePerm, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, edgeGeo, edgePerm, top);

                const bool fastBudget = (u.doHash & FCD_ST_FLAG_FAST_BUDGET) != 0u;
                uint secondarySlot = 1u + u.edgeProbePhase % 3u;
                const uint eeGraphLim = fastBudget ? 3u : 6u;
                for (uint k = 0u; k < eeGraphLim; k++) {
                    uint ne = loadAdj8Elem(edgeAdj8, e, k);
                    if (ne == INVALID_ID) break;
                    uint4 seeds = ((device const uint4*)eeCandIn)[ne];
                    if (seeds.x == INVALID_ID) continue;
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, seeds.x, edgeGeo, edgePerm, top);
                    if (!fastBudget) {
                        uint secondary = seeds[secondarySlot];
                        if (secondary == INVALID_ID) secondary = seeds.y;
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, edgeGeo, edgePerm, top);
                    }
                }

                uint eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
                bool sentReverse = false;
                if (vt0.x != INVALID_ID || vt1.x != INVALID_ID) {
                    uint candFaces[8] = { vt0.x, vt0.y, vt1.x, vt1.y, vt0.z, vt0.w, vt1.z, vt1.w };
                    const uint candFaceLim = fastBudget ? 4u : 8u;
                    for (uint i = 0u; i < candFaceLim; i++) {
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
                }

                bool openSlot = top.d3 == trackR2;
                if ((kAlwaysHash || effDoHash != 0u) && (openSlot || sentReverse)) {
                    float3 cellPos = (p0 + p1) * (0.5f * u.invHashCell);
                    if (openSlot) {
                        uint rot = ((u.detectCount * 2654435761u) >> 29) ^ (extE & 7u);
                        cellPos += float3(float(rot & 1u), float((rot >> 1) & 1u), float(rot >> 2)) - 0.5f;
                    }
                    uint h = hashCell3(int3(floor(cellPos)), u.hashMask);
                    uint cnt = min(faceHashCount[h], HASH_SLOTS_VT);
                    for (uint s = 0u; s < cnt; s++) {
                        uint feBase = faceHashSlots[h * 8u + s] * 3u;
                        for (uint k = 0u; k < 3u; k++) {
                            uint fe = faceEdges[feBase + k];
                            uint extFe = kRemap ? edgePerm[fe] : fe;
                            if (extFe < extE) {
                                if (openSlot) {
                                    atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e, memory_order_relaxed);
                                }
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, top);
                            }
                        }
                    }
                }

                if (hasRevE) {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.x, edgeGeo, edgePerm, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.y, edgeGeo, edgePerm, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.z, edgeGeo, edgePerm, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.w, edgeGeo, edgePerm, top);
                }

                // Wing frontier (see st_knn.cu): expand the four wings (edgeAdj8 slots 0..3) of the
                // closest entry not yet expanded, once for each of the first three entries the list
                // holds here (K-1 expansions, paper Sec. 3); in Tier-3 fastBudget, probe 2 wings of top.id0.
                uint rawExp = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                            + (top.id2 != INVALID_ID ? 1u : 0u);
                uint expansions = fastBudget ? min(rawExp, 1u) : rawExp;
                uint wingLim = fastBudget ? 2u : 4u;
                uint exp0 = INVALID_ID, exp1 = INVALID_ID;
                for (uint j = 0u; j < expansions; j++) {
                    uint seed = INVALID_ID;
                    if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
                    else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
                    else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
                    else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
                    if (seed == INVALID_ID) break;
                    if (j == 0u) exp0 = seed;
                    else if (j == 1u) exp1 = seed;
                    for (uint k = 0u; k < wingLim; k++) {
                        uint slot = fastBudget ? ((k + 2u * u.edgeProbePhase) & 3u) : k;
                        uint ne = loadAdj8Elem(edgeAdj8, seed, slot);
                        if (ne == INVALID_ID) continue;
                        uint extNe = kRemap ? edgePerm[ne] : ne;
                        if (extNe < extE) {
                            atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + j + k) & 3u)], e, memory_order_relaxed);
                        } else {
                            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                        }
                    }
                }

                ((device uint4*)eeCandOut)[e] = uint4(top.id0, top.id1, top.id2, top.id3);
                if (top.id0 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id0] : top.id0; if (ex > extE) emitE[emitCnt++] = ex; }
                if (top.id1 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id1] : top.id1; if (ex > extE) emitE[emitCnt++] = ex; }
                if (top.id2 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id2] : top.id2; if (ex > extE) emitE[emitCnt++] = ex; }
                if (top.id3 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id3] : top.id3; if (ex > extE) emitE[emitCnt++] = ex; }
            }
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
        if (maxW > 0u) { eePair0[dst]      = extE; eePair1[dst]      = emitE.x; }
        if (maxW > 1u) { eePair0[dst + 1u] = extE; eePair1[dst + 1u] = emitE.y; }
        if (maxW > 2u) { eePair0[dst + 2u] = extE; eePair1[dst + 2u] = emitE.z; }
        if (maxW > 3u) { eePair0[dst + 3u] = extE; eePair1[dst + 3u] = emitE.w; }
    }
}

inline void mergeWarpTop4(thread StTop4& top) {
    for (ushort offset = 1u; offset <= 16u; offset <<= 1u) {
        uint oi0 = simd_shuffle_xor(top.id0, offset);
        float od0 = simd_shuffle_xor(top.d0, offset);
        if (oi0 != INVALID_ID && !top.contains(oi0)) top.insert(oi0, od0);
        uint oi1 = simd_shuffle_xor(top.id1, offset);
        float od1 = simd_shuffle_xor(top.d1, offset);
        if (oi1 != INVALID_ID && !top.contains(oi1)) top.insert(oi1, od1);
        uint oi2 = simd_shuffle_xor(top.id2, offset);
        float od2 = simd_shuffle_xor(top.d2, offset);
        if (oi2 != INVALID_ID && !top.contains(oi2)) top.insert(oi2, od2);
        uint oi3 = simd_shuffle_xor(top.id3, offset);
        float od3 = simd_shuffle_xor(top.d3, offset);
        if (oi3 != INVALID_ID && !top.contains(oi3)) top.insert(oi3, od3);
    }
}

// ---------- Kernel 4b: Cooperative 1-SIMDgroup-per-Edge Long-Edge EE Propagation ----------
kernel void st_prop_ee_long(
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
    device const uint* vertAdj8Raw [[buffer(11)]],
    device const uint* faceHashCount [[buffer(12)]],
    device const uint* faceHashSlots [[buffer(13)]],
    device const uint* doHashFlag [[buffer(14)]],
    device uint* eeRevIn [[buffer(15)]],
    device atomic_uint* eeRevOut [[buffer(16)]],
    device const uint* longEdgeQueue [[buffer(17)]],
    device const uint* edgePerm [[buffer(18), function_constant(kRemap)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgId >= u.edgeCount) return;
    uint e = longEdgeQueue[tgId];
    uint extE = kRemap ? edgePerm[e] : e;
    uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
    const StEdgeGeo self = edgeGeo[e];
    uint u0 = as_type<uint>(self.p0.w);
    uint u1 = as_type<uint>(self.p1.w);
    uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
    uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
    uint4 own = ((device const uint4*)eeCandIn)[e];

    uint myRev = INVALID_ID;
    if (lane < 4u) {
        myRev = eeRevIn[e * 4u + lane];
        if (myRev != INVALID_ID) {
            eeRevIn[e * 4u + lane] = INVALID_ID;
        }
    }
    bool hasRevE = simd_any(myRev != INVALID_ID);

    bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID) || hasRevE;
    if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
        bool nbSeed = false;
        if (lane < 6u) {
            uint ne = loadAdj8Elem(edgeAdj8, e, lane);
            if (ne != INVALID_ID && eeCandIn[ne * CAND_STRIDE] != INVALID_ID) {
                nbSeed = true;
            }
        }
        hasSeed = simd_any(nbSeed);
    }
    if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
        if (lane < 4u) eeCandOut[e * 4u + lane] = INVALID_ID;
        return;
    }

    float3 p0 = self.p0.xyz;
    float3 p1 = self.p1.xyz;
    float3 d1 = p1 - p0;
    float aLenSq = dot(d1, d1);
    float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
    float3 loP = min(p0, p1);
    float3 hiP = max(p0, p1);
    float trackR2 = u.queryRadius * u.queryRadius;

    const DirectNeighbors adjU0 = loadVertAdj8(vertAdj8Raw, u0);
    const DirectNeighbors adjU1 = loadVertAdj8(vertAdj8Raw, u1);

    StTop4 top;
    top.init(trackR2);

    if (lane < 4u) {
        uint ownCand = own[lane];
        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ownCand, edgeGeo, edgePerm, top);
    }

    uint secondarySlot = 1u + u.edgeProbePhase % 3u;
    if (lane < 12u) {
        uint k = lane >> 1u;
        uint ne = loadAdj8Elem(edgeAdj8, e, k);
        if (ne != INVALID_ID) {
            uint4 seeds = ((device const uint4*)eeCandIn)[ne];
            if (seeds.x != INVALID_ID) {
                uint cand = ((lane & 1u) == 0u)
                    ? seeds.x
                    : ((seeds[secondarySlot] != INVALID_ID) ? seeds[secondarySlot] : seeds.y);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, cand, edgeGeo, edgePerm, top);
            }
        }
    }

    uint eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
    if ((vt0.x != INVALID_ID || vt1.x != INVALID_ID) && lane < 24u) {
        uint candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
        uint fi = lane / 3u;
        uint ek = lane - fi * 3u;
        uint f = candFaces[fi];
        if (f != INVALID_ID) {
            bool dup = false;
            for (uint j = 0u; j < fi; j++) {
                if (candFaces[j] == f) { dup = true; break; }
            }
            if (!dup) {
                uint fe = faceEdges[f * 3u + ek];
                uint extFe = kRemap ? edgePerm[fe] : fe;
                if (extFe < extE) {
                    atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + ek) & 3u)], e, memory_order_relaxed);
                } else {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, top);
                }
            }
        }
    }

    mergeWarpTop4(top);

    bool openSlot = top.d3 == trackR2;
    bool freshProbe = (kAlwaysHash || effDoHash != 0u);
    bool reuseProbe = !kAlwaysHash && effDoHash == 0u &&
                      u.detectCount - doHashFlag[2] == 1u && doHashFlag[3] != 0u;
    if (freshProbe || reuseProbe) {
        float invC = reuseProbe ? as_type<float>(doHashFlag[3]) : u.invHashCell;
        uint probes = reuseProbe ? 2u : 1u;
        bool rotProbe = freshProbe && openSlot;
        uint rot = ((u.detectCount * 2654435761u) >> 29) ^ (extE & 7u);
        float3 rotOff = float3(float(rot & 1u), float((rot >> 1) & 1u), float(rot >> 2)) - 0.5f;
        uint lastBucket = INVALID_ID;
        for (uint j = 0u; j < probes; j++) {
            float3 cellPos = reuseProbe ? (p0 + (0.25f + 0.5f * float(j)) * d1) * invC
                                        : (p0 + p1) * (0.5f * invC);
            if (rotProbe) cellPos += rotOff;
            uint h = hashCell3(int3(floor(cellPos)), u.hashMask);
            if (h == lastBucket) continue;
            lastBucket = h;
            uint cnt = min(faceHashCount[h], HASH_SLOTS_VT);
            if (lane < cnt * 3u) {
                uint s = lane / 3u;
                uint ek = lane - s * 3u;
                uint fe = faceEdges[faceHashSlots[h * 8u + s] * 3u + ek];
                uint extFe = kRemap ? edgePerm[fe] : fe;
                if (extFe < extE) {
                    if (freshProbe && openSlot) {
                        atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + ek) & 3u)], e, memory_order_relaxed);
                    }
                } else {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, top);
                }
            }
        }
        mergeWarpTop4(top);
    }

    if (freshProbe && top.id0 == INVALID_ID) {
        int3 home = int3(floor((p0 + p1) * (0.5f * u.invHashCell)));
        if (lane < 27u) {
            uint j = lane;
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
        mergeWarpTop4(top);
    }

    if (hasRevE) {
        if (lane < 4u) {
            evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, myRev, edgeGeo, edgePerm, top);
        }
        mergeWarpTop4(top);
    }

    // Wing frontier (see st_prop_ee), one wing per lane 0..3. The list is the same in every lane,
    // so the SIMD group runs the expansions in step.
    uint expansions = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                    + (top.id2 != INVALID_ID ? 1u : 0u);
    uint exp0 = INVALID_ID, exp1 = INVALID_ID;
    for (uint j = 0u; j < expansions; j++) {
        uint seed = INVALID_ID;
        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
        if (seed == INVALID_ID) break;
        if (j == 0u) exp0 = seed;
        else if (j == 1u) exp1 = seed;
        if (lane < 4u) {
            uint ne = loadAdj8Elem(edgeAdj8, seed, lane);
            if (ne != INVALID_ID) {
                uint extNe = kRemap ? edgePerm[ne] : ne;
                if (extNe < extE) {
                    atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + j + lane) & 3u)], e, memory_order_relaxed);
                } else {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                }
            }
        }
        mergeWarpTop4(top);
    }

    if (lane == 0u) {
        ((device uint4*)eeCandOut)[e] = uint4(top.id0, top.id1, top.id2, top.id3);
        uint4 emitE = uint4(INVALID_ID);
        uint emitCnt = 0u;
        if (top.id0 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id0] : top.id0; if (ex > extE) emitE[emitCnt++] = ex; }
        if (top.id1 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id1] : top.id1; if (ex > extE) emitE[emitCnt++] = ex; }
        if (top.id2 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id2] : top.id2; if (ex > extE) emitE[emitCnt++] = ex; }
        if (top.id3 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id3] : top.id3; if (ex > extE) emitE[emitCnt++] = ex; }
        if (emitCnt > 0u) {
            uint dst = atomic_fetch_add_explicit(&pairCounts[1], emitCnt, memory_order_relaxed);
            uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
            if (maxW > 0u) { eePair0[dst]      = extE; eePair1[dst]      = emitE.x; }
            if (maxW > 1u) { eePair0[dst + 1u] = extE; eePair1[dst + 1u] = emitE.y; }
            if (maxW > 2u) { eePair0[dst + 2u] = extE; eePair1[dst + 2u] = emitE.z; }
            if (maxW > 3u) { eePair0[dst + 3u] = extE; eePair1[dst + 3u] = emitE.w; }
        }
    }
}
