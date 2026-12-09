#include "fcd_internal.cuh"

namespace fcd {

static constexpr uint32_t LOCAL_BIT = 0x80000000u;
static constexpr uint32_t ID_MASK = 0x7fffffffu;

__device__ __forceinline__ uint32_t hashCell3(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    return fcd_hash_cell3(cx, cy, cz, mask);
}

__device__ __forceinline__ bool isLongEdgeSq(float aLenSq, float queryRadius) {
    const float r2 = queryRadius * queryRadius;
    return aLenSq > 4.0f * r2;
}

__device__ __forceinline__ uint32_t quadBallot(bool pred, uint32_t quadShift) {
    return (__ballot_sync(0xFFFFFFFFu, pred) >> quadShift) & 0xfu;
}

__device__ __forceinline__ uint32_t warpMaxU32(uint32_t val) {
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
    return val;
}

__device__ __forceinline__ float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    return fcd_tri_dist_sq_branchless(a, b, c, p);
}

__device__ __forceinline__ float closestEdgeEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA,
    float3 p2, float3 d2, float e, float invE
) {
    return fcd_edge_dist_sq_st(p1, d1, a, invA, p2, d2, e, invE);
}

// ---------- Kernel 0: Fused Ping-Pong CFL Motion Check ----------
__global__ void st_cfl_check_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ longState
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = u.detectCount & 1u;
    if (v == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        longState[0] = 0u;
        longState[1] = 0u;
        doHashFlag[1u - slot] = 0u;
    }
    bool moved = false;
    if (v < u.vertexCount) {
        const float3 p = readV3(pos, v);
        const float4 prev4 = __ldg(prevPos4 + v);
        const float3 dp = f3_sub(p, make_float3(prev4.x, prev4.y, prev4.z));
        moved = (f3_dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius);
    }
    if (__any_sync(0xFFFFFFFFu, moved) && lane == 0u) {
        atomicExch(doHashFlag + slot, 1u);
    }
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts ----------
__global__ void st_clear_hash_kernel(
    StCudaParams u,
    uint32_t forgetBuild,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ longState
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t slot = u.detectCount & 1u;
    if (gid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        longState[0] = 0u;
        longState[1] = 0u;
        if (doHashFlag) {
            doHashFlag[1u - slot] = 0u;
            if (forgetBuild != 0u) {
                doHashFlag[slot] = 0u;
                doHashFlag[2] = 0u;
                doHashFlag[3] = 0u;
            }
        }
    }
    if ((u.doHash & FCD_ST_DO_HASH_MASK) == 0u && (!doHashFlag || doHashFlag[slot] == 0u)) return;
    const uint32_t idx = gid * 4u;
    if (idx + 3u < u.hashBuckets) {
        reinterpret_cast<uint4*>(faceHashCount)[gid] = make_uint4(0u, 0u, 0u, 0u);
    } else {
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (idx + k < u.hashBuckets) {
                faceHashCount[idx + k] = 0u;
            }
        }
    }
}

// Faces spanning more cells than this on one axis are filed in every cell their bounds touch,
// up to WIDE_FACE_MAX_CELLS cells (beyond that, centroid only). Extra entries only take
// free slots so they never displace a face filed under its own centroid.
constexpr int32_t WIDE_FACE_SPAN = 2;
constexpr uint32_t WIDE_FACE_MAX_CELLS = 4096u;

__device__ __forceinline__ void fileFaceInBucket(
    uint32_t f, uint32_t h, uint32_t detectCount,
    uint32_t* __restrict__ faceHashCount, uint32_t* __restrict__ faceHashSlots, bool extra
) {
    const uint32_t slot = atomicAdd(faceHashCount + h, 1u);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    } else if (!extra) {
        const uint32_t r = fcd_st_reservoir_slot(f, detectCount, slot);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
    }
}

// ---------- Kernel 2: Per-Step Geometry Records + Cooperative Wide-Face Filing + Long-Edge Queue ----------
__global__ void st_pack_insert_hash_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ edges,
    StFaceGeo* __restrict__ faceGeo,
    StEdgeGeo* __restrict__ edgeGeo,
    uint32_t* __restrict__ hashState,   // [0..1] ping-pong CFL flags, [2] step of last build, [3] its 1/cell (bits)
    uint32_t* __restrict__ longState,   // [0] long-edge queue count, [1] warp work-stealing cursor
    uint32_t* __restrict__ longEdgeQueue
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t cflSlot = u.detectCount & 1u;
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    const bool refresh = (doHashMode != 0u) || (hashState && hashState[cflSlot] != 0u);
    if (gid == 0u && refresh && hashState) {
        hashState[2] = u.detectCount;
        hashState[3] = __float_as_uint(u.invHashCell);
    }

    bool isLong = false;
    if (gid < u.edgeCount) {
        const uint32_t eo = gid * 2u;
        const uint32_t v0 = __ldg(edges + eo);
        const uint32_t v1 = __ldg(edges + eo + 1u);
        const float3 q0 = readV3(pos, v0);
        const float3 q1 = readV3(pos, v1);
        edgeGeo[gid].p0 = make_float4(q0.x, q0.y, q0.z, __uint_as_float(v0));
        edgeGeo[gid].p1 = make_float4(q1.x, q1.y, q1.z, __uint_as_float(v1));
        const float3 d1 = f3_sub(q1, q0);
        isLong = isLongEdgeSq(f3_dot(d1, d1), u.queryRadius);
    }

    const uint32_t longMask = __ballot_sync(0xFFFFFFFFu, isLong);
    if (longMask != 0u) {
        const uint32_t nLong = __popc(longMask);
        const uint32_t firstLane = __ffs(longMask) - 1u;
        uint32_t base = 0u;
        if (lane == firstLane) {
            base = atomicAdd(longState + 0, nLong);
        }
        base = __shfl_sync(0xFFFFFFFFu, base, firstLane);
        if (isLong) {
            const uint32_t qIdx = base + __popc(longMask & ((1u << lane) - 1u));
            if (qIdx < u.edgeCount) {
                longEdgeQueue[qIdx] = gid;
            }
        }
    }

    bool wide = false;
    const uint32_t f = gid;
    int32_t ix = 0, iy = 0, iz = 0;
    int32_t lx = 0, ly = 0, lz = 0;
    int32_t sx = 0, sy = 0, sz = 0;
    if (gid < u.faceCount) {
        const uint32_t fo = f * 3u;
        const uint32_t la = __ldg(faces + fo);
        const uint32_t lb = __ldg(faces + fo + 1u);
        const uint32_t lc = __ldg(faces + fo + 2u);
        const float3 a = readV3(pos, la);
        const float3 b = readV3(pos, lb);
        const float3 c = readV3(pos, lc);
        faceGeo[f].a = make_float4(a.x, a.y, a.z, __uint_as_float(la));
        faceGeo[f].b = make_float4(b.x, b.y, b.z, __uint_as_float(lb));
        faceGeo[f].c = make_float4(c.x, c.y, c.z, __uint_as_float(lc));

        if (refresh) {
            const float inv3 = 1.0f / 3.0f;
            const float cx = (a.x + b.x + c.x) * inv3;
            const float cy = (a.y + b.y + c.y) * inv3;
            const float cz = (a.z + b.z + c.z) * inv3;
            ix = static_cast<int32_t>(floorf(cx * u.invHashCell));
            iy = static_cast<int32_t>(floorf(cy * u.invHashCell));
            iz = static_cast<int32_t>(floorf(cz * u.invHashCell));
            lx = static_cast<int32_t>(floorf(fminf(a.x, fminf(b.x, c.x)) * u.invHashCell));
            ly = static_cast<int32_t>(floorf(fminf(a.y, fminf(b.y, c.y)) * u.invHashCell));
            lz = static_cast<int32_t>(floorf(fminf(a.z, fminf(b.z, c.z)) * u.invHashCell));
            const int32_t hx = static_cast<int32_t>(floorf(fmaxf(a.x, fmaxf(b.x, c.x)) * u.invHashCell));
            const int32_t hy = static_cast<int32_t>(floorf(fmaxf(a.y, fmaxf(b.y, c.y)) * u.invHashCell));
            const int32_t hz = static_cast<int32_t>(floorf(fmaxf(a.z, fmaxf(b.z, c.z)) * u.invHashCell));
            sx = hx - lx + 1;
            sy = hy - ly + 1;
            sz = hz - lz + 1;
            wide = max(sx, max(sy, sz)) > WIDE_FACE_SPAN
                && static_cast<uint32_t>(sx) * static_cast<uint32_t>(sy) * static_cast<uint32_t>(sz) <= WIDE_FACE_MAX_CELLS;
            if (!wide) {
                fileFaceInBucket(f, hashCell3(ix, iy, iz, u.hashMask), u.detectCount,
                                 faceHashCount, faceHashSlots, false);
            }
        }
    }

    // Cooperative warp-level filing for wide faces so a coarse triangle does not stall 31 lanes.
    uint32_t wideMask = __ballot_sync(0xFFFFFFFFu, wide);
    while (wideMask != 0u) {
        const uint32_t src = __ffs(wideMask) - 1u;
        wideMask &= (wideMask - 1u);
        const uint32_t wf = __shfl_sync(0xFFFFFFFFu, f, src);
        const int32_t wlx = __shfl_sync(0xFFFFFFFFu, lx, src);
        const int32_t wly = __shfl_sync(0xFFFFFFFFu, ly, src);
        const int32_t wlz = __shfl_sync(0xFFFFFFFFu, lz, src);
        const int32_t wsx = __shfl_sync(0xFFFFFFFFu, sx, src);
        const int32_t wsy = __shfl_sync(0xFFFFFFFFu, sy, src);
        const int32_t wsz = __shfl_sync(0xFFFFFFFFu, sz, src);
        const int32_t wcx = __shfl_sync(0xFFFFFFFFu, ix, src);
        const int32_t wcy = __shfl_sync(0xFFFFFFFFu, iy, src);
        const int32_t wcz = __shfl_sync(0xFFFFFFFFu, iz, src);
        const uint32_t sxy = static_cast<uint32_t>(wsx) * static_cast<uint32_t>(wsy);
        const uint32_t total = sxy * static_cast<uint32_t>(wsz);
        for (uint32_t idx = lane; idx < total; idx += 32u) {
            const uint32_t cz = idx / sxy;
            const uint32_t rem = idx - cz * sxy;
            const uint32_t cy = rem / static_cast<uint32_t>(wsx);
            const uint32_t cx = rem - cy * static_cast<uint32_t>(wsx);
            const int32_t x = wlx + static_cast<int32_t>(cx);
            const int32_t y = wly + static_cast<int32_t>(cy);
            const int32_t z = wlz + static_cast<int32_t>(cz);
            const bool home = (x == wcx && y == wcy && z == wcz);
            fileFaceInBucket(wf, hashCell3(x, y, z, u.hashMask), u.detectCount,
                             faceHashCount, faceHashSlots, !home);
        }
    }
}

// ---------- Compact / Full 1-Ring Adjacency ----------
// Both paths load on demand via __ldg inside the rare Top-4 insertion check so VT/EE kernels
// keep zero live 1-ring registers across candidate loops; compact mode fetches 16B and tests via __vcmpeq2.
template <bool kCompactAdj>
struct RingCache;

template <>
struct RingCache<true> {
    __device__ __forceinline__ void initInvalid() {}
    __device__ __forceinline__ void load(const void* __restrict__, uint32_t) {}

    __device__ __forceinline__ bool contains(uint32_t target, uint32_t baseV, const void* __restrict__ raw) const {
        const int32_t diff = static_cast<int32_t>(target) - static_cast<int32_t>(baseV);
        if (diff < -32767 || diff > 32767) return false;
        const uint4 packed = __ldg(static_cast<const uint4*>(raw) + baseV);
        const uint32_t d16 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(diff)));
        const uint32_t dPair = d16 | (d16 << 16u);
        return (__vcmpeq2(packed.x, dPair) | __vcmpeq2(packed.y, dPair) |
                __vcmpeq2(packed.z, dPair) | __vcmpeq2(packed.w, dPair)) != 0u;
    }
};

template <>
struct RingCache<false> {
    __device__ __forceinline__ void initInvalid() {}
    __device__ __forceinline__ void load(const void* __restrict__, uint32_t) {}

    __device__ __forceinline__ bool contains(uint32_t target, uint32_t baseV, const void* __restrict__ raw) const {
        const uint4* p = static_cast<const uint4*>(raw);
        const uint4 first = __ldg(p + baseV * 2u);
        if (target == first.x || target == first.y || target == first.z || target == first.w) return true;
        const uint4 second = __ldg(p + baseV * 2u + 1u);
        return target == second.x || target == second.y || target == second.z || target == second.w;
    }
};

template <bool kMasked>
__device__ __forceinline__ bool betterCand(float dA, uint32_t idA, float dB, uint32_t idB) {
    const uint32_t rawA = kMasked ? (idA & ID_MASK) : idA;
    const uint32_t rawB = kMasked ? (idB & ID_MASK) : idB;
    return (dA < dB) || (dA == dB && rawA < rawB);
}

// ---------- Scalar-Register Sorted Top-4 Caches ----------
struct StTop4 {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    __device__ __forceinline__ bool contains(uint32_t id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    __device__ __forceinline__ bool insert(uint32_t id, float dist2) {
        if (dist2 >= d3) return false;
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
        return true;
    }

    __device__ __forceinline__ void eraseId(uint32_t target, float r2) {
        if (id0 == target) {
            id0 = id1; d0 = d1; id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if (id1 == target) {
            id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if (id2 == target) {
            id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if (id3 == target) {
            id3 = INVALID_ID; d3 = r2;
        }
    }

    __device__ __forceinline__ uint32_t slotId(uint32_t k) const {
        return (k == 0u) ? id0 : ((k == 1u) ? id1 : ((k == 2u) ? id2 : id3));
    }
};

// Packed VT Top-4: bit 31 of each valid id encodes whether the face touches the vertex's 1-ring.
struct StVtTop4 {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    __device__ __forceinline__ bool containsRaw(uint32_t rawId) const {
        return (rawId == (id0 & ID_MASK)) || (rawId == (id1 & ID_MASK))
            || (rawId == (id2 & ID_MASK)) || (rawId == (id3 & ID_MASK));
    }

    __device__ __forceinline__ bool insert(uint32_t rawId, float dist2, bool isLocal) {
        if (dist2 >= d3) return false;
        const uint32_t packed = rawId | (isLocal ? LOCAL_BIT : 0u);
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = packed;
                } else {
                    d1 = dist2; id1 = packed;
                }
            } else {
                d2 = dist2; id2 = packed;
            }
        } else {
            d3 = dist2; id3 = packed;
        }
        return true;
    }

    __device__ __forceinline__ void eraseRaw(uint32_t rawId, float r2) {
        if ((id0 & ID_MASK) == rawId) {
            id0 = id1; d0 = d1; id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if ((id1 & ID_MASK) == rawId) {
            id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if ((id2 & ID_MASK) == rawId) {
            id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if ((id3 & ID_MASK) == rawId) {
            id3 = INVALID_ID; d3 = r2;
        }
    }

    __device__ __forceinline__ uint32_t slotPacked(uint32_t k) const {
        return (k == 0u) ? id0 : ((k == 1u) ? id1 : ((k == 2u) ? id2 : id3));
    }

    __device__ __forceinline__ void promoteNonLocal() {
        if (id0 == INVALID_ID || (id0 & LOCAL_BIT) == 0u) return;
        if (id1 != INVALID_ID && (id1 & LOCAL_BIT) == 0u) {
            uint32_t ti = id1; float td = d1;
            id1 = id0; d1 = d0;
            id0 = ti;  d0 = td;
        } else if (id2 != INVALID_ID && (id2 & LOCAL_BIT) == 0u) {
            uint32_t ti = id2; float td = d2;
            id2 = id1; d2 = d1;
            id1 = id0; d1 = d0;
            id0 = ti;  d0 = td;
        } else if (id3 != INVALID_ID && (id3 & LOCAL_BIT) == 0u) {
            uint32_t ti = id3; float td = d3;
            id3 = id2; d3 = d2;
            id2 = id1; d2 = d1;
            id1 = id0; d1 = d0;
            id0 = ti;  d0 = td;
        }
    }
};

// Exact convergent 4-lane XOR-shuffle Top-4 merge (zero shared memory, zero CTA barriers).
__device__ __forceinline__ void mergeQuadVtTop4(StVtTop4& top, float r2) {
    StVtTop4 cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 1);
        float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, 1);
        if (betterCand<true>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 2);
        pd  = __shfl_xor_sync(0xFFFFFFFFu, wd, 2);
        if (betterCand<true>(pd, pid, wd, wid)) { wid = pid; wd = pd; }

        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        if (rank < 3u && wid != INVALID_ID) {
            cur.eraseRaw(wid & ID_MASK, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

__device__ __forceinline__ void mergeQuadEeTop4(StTop4& top, float r2) {
    StTop4 cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 1);
        float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, 1);
        if (betterCand<false>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 2);
        pd  = __shfl_xor_sync(0xFFFFFFFFu, wd, 2);
        if (betterCand<false>(pd, pid, wd, wid)) { wid = pid; wd = pd; }

        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        if (rank < 3u && wid != INVALID_ID) {
            cur.eraseId(wid, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

__device__ __forceinline__ void mergeWarpEeTop4(StTop4& top, float r2) {
    StTop4 cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            const uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
            const float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, off);
            if (betterCand<false>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        }
        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        if (rank < 3u && wid != INVALID_ID) {
            cur.eraseId(wid, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

template <bool kCompactAdj>
__device__ __forceinline__ bool evalFaceCand(
    uint32_t v, float3 p, const RingCache<kCompactAdj>& ring, const void* __restrict__ vertAdj8Raw,
    uint32_t f, const StFaceGeo* __restrict__ faceGeo,
    StVtTop4& top
) {
    if (top.d3 == 0.0f || f == INVALID_ID || top.containsRaw(f)) return false;
    const float4 ga = __ldg(&faceGeo[f].a);
    const float4 gb = __ldg(&faceGeo[f].b);
    const float4 gc = __ldg(&faceGeo[f].c);
    const uint32_t la = __float_as_uint(ga.w);
    const uint32_t lb = __float_as_uint(gb.w);
    const uint32_t lc = __float_as_uint(gc.w);
    if (v == la || v == lb || v == lc) return false;
    const float3 a = make_float3(ga.x, ga.y, ga.z);
    const float3 b = make_float3(gb.x, gb.y, gb.z);
    const float3 c = make_float3(gc.x, gc.y, gc.z);
    const float3 triLo = f3_min(a, f3_min(b, c));
    const float3 triHi = f3_max(a, f3_max(b, c));
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(p, triHi), f3_sub(triLo, p)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= top.d3) return false;
    const float d2 = triangleDistSq(a, b, c, p);
    if (d2 < top.d3) {
        const bool isLocal = ring.contains(la, v, vertAdj8Raw)
                          || ring.contains(lb, v, vertAdj8Raw)
                          || ring.contains(lc, v, vertAdj8Raw);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return false;
        return top.insert(f, d2, isLocal);
    }
    return false;
}

// ---------- Kernel 3: Adjacent 4-Lane Sub-Warp Cooperative VT Propagation ----------
template <bool kCompactAdj>
__global__ void __launch_bounds__(128) st_prop_vt_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const StFaceGeo* __restrict__ faceGeo,
    const uint32_t* __restrict__ vertGraph8,
    const void* __restrict__ vertAdj8Raw,
    const uint32_t* __restrict__ faceAdj4,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ vtCandIn,
    uint32_t* __restrict__ vtCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    float4* __restrict__ prevPos4,
    const uint32_t* __restrict__ doHashFlag,
    const uint32_t* __restrict__ vertFace2,
    uint32_t* __restrict__ vtRevIn,
    uint32_t* __restrict__ vtRevOut
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t v = tid >> 2u;
    const bool inBounds = (v < u.vertexCount);
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    const bool fastBudget = (u.doHash & FCD_ST_FLAG_FAST_BUDGET) != 0u;
    const uint32_t effDoHash = (doHashMode != 0u) ? 1u : (doHashFlag ? doHashFlag[u.detectCount & 1u] : 0u);

    uint32_t myOwn = INVALID_ID;
    uint32_t myRev = INVALID_ID;
    if (inBounds) {
        myOwn = __ldg(vtCandIn + v * CAND_STRIDE + sub);
        myRev = vtRevIn[v * CAND_STRIDE + sub];
    }
    const bool hasRev = quadBallot(myRev != INVALID_ID, quadShift) != 0u;
    if (inBounds && hasRev) {
        vtRevIn[v * CAND_STRIDE + sub] = INVALID_ID;
    }

    bool hasSeed = quadBallot(myOwn != INVALID_ID || myRev != INVALID_ID, quadShift) != 0u;
    if (effDoHash == 0u) {
        bool nbrHit = false;
        if (inBounds && !hasSeed) {
            const uint32_t gBase = v * 8u;
            const uint32_t nv0 = __ldg(vertGraph8 + gBase + sub);
            if (nv0 != INVALID_ID && __ldg(vtCandIn + nv0 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
            if (!nbrHit && sub < 2u) {
                const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + sub);
                if (nv1 != INVALID_ID && __ldg(vtCandIn + nv1 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
            }
        }
        if (quadBallot(nbrHit, quadShift) != 0u) hasSeed = true;
    }

    const bool active = inBounds && (effDoHash != 0u || hasSeed);
    if (inBounds && !active) {
        vtCandOut[v * CAND_STRIDE + sub] = INVALID_ID;
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float trackR2 = u.queryRadius * u.queryRadius;
    StVtTop4 top;
    top.init(trackR2);

    RingCache<kCompactAdj> ring;
    ring.initInvalid();
    float3 p = make_float3(0.0f, 0.0f, 0.0f);
    if (active) {
        ring.load(vertAdj8Raw, v);
        p = readV3(pos, v);
        if (sub == 0u && (doHashMode == 2u || (doHashMode == 0u && effDoHash != 0u))) {
            prevPos4[v] = make_float4(p.x, p.y, p.z, 0.0f);
        }
    }

    // 1) Own temporal + reverse-neighbor candidates
    bool dirty = false;
    if (active) {
        dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, myOwn, faceGeo, top);
        if (hasRev) {
            dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, myRev, faceGeo, top);
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadVtTop4(top, trackR2);
    }

    // 2) Graph-JFA neighbor propagation across 4 lanes
    dirty = false;
    if (active) {
        const uint32_t gBase = v * 8u;
        const uint32_t nv0 = __ldg(vertGraph8 + gBase + sub);
        if (nv0 != INVALID_ID) {
            const uint4 seeds = __ldg(reinterpret_cast<const uint4*>(vtCandIn) + nv0);
            if (seeds.x != INVALID_ID) {
                dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, seeds.x, faceGeo, top);
                if (!fastBudget && effDoHash == 0u && seeds.y != INVALID_ID) {
                    dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, seeds.y, faceGeo, top);
                }
            }
        }
        if (!fastBudget) {
            if (effDoHash == 0u) {
                const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + (sub & 1u));
                if (nv1 != INVALID_ID) {
                    const uint32_t seed = __ldg(vtCandIn + nv1 * CAND_STRIDE + (sub >> 1u));
                    if (seed != INVALID_ID) {
                        dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, seed, faceGeo, top);
                    }
                }
            } else if (sub < 2u) {
                const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + sub);
                if (nv1 != INVALID_ID) {
                    const uint32_t seed = __ldg(vtCandIn + nv1 * CAND_STRIDE);
                    if (seed != INVALID_ID) {
                        dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, seed, faceGeo, top);
                    }
                }
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadVtTop4(top, trackR2);
    }

    // 3) Flattened 2x2x2 spatial hash across 4 lanes
    if (effDoHash != 0u && __any_sync(0xFFFFFFFFu, active && top.d3 > 0.0f)) {
        const int32_t c0x = static_cast<int32_t>(floorf(p.x * u.invHashCell - 0.5f));
        const int32_t c0y = static_cast<int32_t>(floorf(p.y * u.invHashCell - 0.5f));
        const int32_t c0z = static_cast<int32_t>(floorf(p.z * u.invHashCell - 0.5f));
        const int32_t dx = static_cast<int32_t>(sub & 1u);
        const int32_t dy = static_cast<int32_t>(sub >> 1u);
        #pragma unroll
        for (int32_t dz = 0; dz <= 1; ++dz) {
            const bool qNeed = active && (top.d3 > 0.0f);
            const uint32_t myHash = qNeed ? hashCell3(c0x + dx, c0y + dy, c0z + dz, u.hashMask) : 0u;
            uint32_t myCnt = qNeed ? __ldg(faceHashCount + myHash) : 0u;
            if (myCnt > HASH_SLOTS_VT) myCnt = HASH_SLOTS_VT;

            const uint32_t c0Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 0u);
            const uint32_t c1Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 1u);
            const uint32_t c2Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 2u);
            const uint32_t c3Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 3u);
            const uint32_t p0 = c0Cnt;
            const uint32_t p1 = p0 + c1Cnt;
            const uint32_t p2 = p1 + c2Cnt;
            const uint32_t total = p2 + c3Cnt;

            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 0u);
            const uint32_t h1 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 1u);
            const uint32_t h2 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 2u);
            const uint32_t h3 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 3u);

            dirty = false;
            if (qNeed && total > 0u) {
                for (uint32_t idx = sub; idx < total; idx += 4u) {
                    if (top.d3 == 0.0f) break;
                    uint32_t bHash, slot;
                    if (idx < p0)      { bHash = h0; slot = idx; }
                    else if (idx < p1) { bHash = h1; slot = idx - p0; }
                    else if (idx < p2) { bHash = h2; slot = idx - p1; }
                    else               { bHash = h3; slot = idx - p2; }
                    const uint32_t candF = __ldg(faceHashSlots + bHash * 8u + slot);
                    dirty |= evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, candF, faceGeo, top);
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeQuadVtTop4(top, trackR2);
            }
        }
    }

    // 4) Best-first frontier expansion across 4 lanes
    const uint32_t rawExp = active
        ? ((top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u) +
           (top.id2 != INVALID_ID ? 1u : 0u) + (top.id3 != INVALID_ID ? 1u : 0u))
        : 0u;
    const uint32_t expansions = fastBudget ? (rawExp > 0u ? 1u : 0u) : rawExp;
    const uint32_t maxExp = warpMaxU32(expansions);
    uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID, exp2 = INVALID_ID;
    for (uint32_t j = 0u; j < maxExp; ++j) {
        dirty = false;
        if (active && j < expansions) {
            const uint32_t r0 = (top.id0 != INVALID_ID) ? (top.id0 & ID_MASK) : INVALID_ID;
            const uint32_t r1 = (top.id1 != INVALID_ID) ? (top.id1 & ID_MASK) : INVALID_ID;
            const uint32_t r2 = (top.id2 != INVALID_ID) ? (top.id2 & ID_MASK) : INVALID_ID;
            const uint32_t r3 = (top.id3 != INVALID_ID) ? (top.id3 & ID_MASK) : INVALID_ID;
            uint32_t seed = INVALID_ID;
            if (r0 != INVALID_ID && r0 != exp0 && r0 != exp1 && r0 != exp2) seed = r0;
            else if (r1 != INVALID_ID && r1 != exp0 && r1 != exp1 && r1 != exp2) seed = r1;
            else if (r2 != INVALID_ID && r2 != exp0 && r2 != exp1 && r2 != exp2) seed = r2;
            else if (r3 != INVALID_ID && r3 != exp0 && r3 != exp1 && r3 != exp2) seed = r3;
            if (seed != INVALID_ID) {
                if (j == 0u) exp0 = seed;
                else if (j == 1u) exp1 = seed;
                else if (j == 2u) exp2 = seed;
                const uint32_t adjF = __ldg(faceAdj4 + seed * 4u + sub);
                dirty = evalFaceCand<kCompactAdj>(v, p, ring, vertAdj8Raw, adjF, faceGeo, top);
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeQuadVtTop4(top, trackR2);
        }
    }

    // 5) Diversity-preserving promotion, output write, parallel reverse scatter, and coalesced emit
    uint32_t outRaw = INVALID_ID;
    bool outLoc = false;
    if (active) {
        top.promoteNonLocal();
        const uint32_t outPacked = top.slotPacked(sub);
        if (outPacked != INVALID_ID) {
            outRaw = outPacked & ID_MASK;
            outLoc = (outPacked & LOCAL_BIT) != 0u;
        }
        vtCandOut[v * CAND_STRIDE + sub] = outRaw;
    }

    const uint32_t nlMask = quadBallot(active && outRaw != INVALID_ID && !outLoc, quadShift);
    if (active && outRaw != INVALID_ID) {
        const uint2 vf = __ldg(reinterpret_cast<const uint2*>(vertFace2) + v);
        const uint32_t myF0 = vf.x;
        if (myF0 != INVALID_ID) {
            const uint32_t myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
            const uint32_t fa = __float_as_uint(__ldg(&faceGeo[outRaw].a.w));
            const uint32_t fb = __float_as_uint(__ldg(&faceGeo[outRaw].b.w));
            const uint32_t fc = __float_as_uint(__ldg(&faceGeo[outRaw].c.w));
            if (!outLoc) {
                const uint32_t baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                const uint32_t nlDone = __popc(nlMask & ((1u << sub) - 1u));
                if (nlDone == 0u) {
                    const uint32_t s0 = baseSlot;
                    const uint32_t s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                    const uint32_t s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                    atomicExch(&vtRevOut[fa * 4u + s0], myF0);
                    atomicExch(&vtRevOut[fb * 4u + s1], myF1);
                    atomicExch(&vtRevOut[fc * 4u + s2], myF0);
                } else {
                    const uint32_t nlSlot = (baseSlot + nlDone) % 3u;
                    const uint32_t corner = (v + u.detectCount + nlDone - 1u) % 3u;
                    const uint32_t tv = (corner == 0u) ? fa : ((corner == 1u) ? fb : fc);
                    atomicExch(&vtRevOut[tv * 4u + nlSlot], ((nlDone & 1u) != 0u) ? myF1 : myF0);
                }
            } else {
                const uint32_t oppV = !ring.contains(fa, v, vertAdj8Raw) ? fa
                                    : (!ring.contains(fb, v, vertAdj8Raw) ? fb
                                    : (!ring.contains(fc, v, vertAdj8Raw) ? fc : INVALID_ID));
                if (oppV != INVALID_ID) {
                    atomicExch(&vtRevOut[oppV * 4u + 3u], (((sub + u.detectCount) & 1u) != 0u) ? myF1 : myF0);
                }
            }
        }
    }

    const uint32_t emitCnt = (active && outRaw != INVALID_ID) ? 1u : 0u;
    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 0, dst);
    if (emitCnt != 0u && dst < u.maxVtPairs) {
        vtPairV[dst] = v;
        vtPairF[dst] = outRaw;
    }
}

template <bool kCompactAdj>
__device__ __forceinline__ bool evalEdgeCand(
    uint32_t e, uint32_t u0, uint32_t u1,
    float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    const RingCache<kCompactAdj>& adjU0, const RingCache<kCompactAdj>& adjU1,
    const void* __restrict__ vertAdj8Raw,
    uint32_t oe, const StEdgeGeo* __restrict__ edgeGeo,
    StTop4& top
) {
    if (top.d3 == 0.0f || oe == INVALID_ID || oe <= e || top.contains(oe)) return false;
    const float4 g0 = __ldg(&edgeGeo[oe].p0);
    const float4 g1 = __ldg(&edgeGeo[oe].p1);
    const uint32_t v0 = __float_as_uint(g0.w);
    const uint32_t v1 = __float_as_uint(g1.w);
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return false;
    const float3 q0 = make_float3(g0.x, g0.y, g0.z);
    const float3 q1 = make_float3(g1.x, g1.y, g1.z);
    const float3 d2 = f3_sub(q1, q0);
    const float3 loQ = f3_min(q0, q1);
    const float3 hiQ = f3_max(q0, q1);
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(loP, hiQ), f3_sub(loQ, hiP)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= top.d3) return false;
    const float eLenSq = f3_dot(d2, d2);
    const float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    const float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < top.d3) {
        if (dist2 >= LOCAL_CREASE_R2 &&
            (adjU0.contains(v0, u0, vertAdj8Raw) || adjU0.contains(v1, u0, vertAdj8Raw) ||
             adjU1.contains(v0, u1, vertAdj8Raw) || adjU1.contains(v1, u1, vertAdj8Raw))) {
            return false;
        }
        return top.insert(oe, dist2);
    }
    return false;
}

// ---------- Kernel 4: Adjacent 4-Lane Sub-Warp Cooperative EE Propagation (Short Edges Only) ----------
template <bool kCompactAdj>
__global__ void __launch_bounds__(128) st_prop_ee_kernel(
    StCudaParams u,
    const StEdgeGeo* __restrict__ edgeGeo,
    const uint32_t* __restrict__ edgeAdj8,
    const uint32_t* __restrict__ vtCandOut,
    const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ eeCandIn,
    uint32_t* __restrict__ eeCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const void* __restrict__ vertAdj8Raw,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t e = tid >> 2u;
    const bool inBounds = (e < u.edgeCount);
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    const bool fastBudget = (u.doHash & FCD_ST_FLAG_FAST_BUDGET) != 0u;
    const uint32_t effDoHash = (doHashMode != 0u) ? 1u : (doHashFlag ? doHashFlag[u.detectCount & 1u] : 0u);
    const float trackR2 = u.queryRadius * u.queryRadius;

    uint32_t u0 = 0u, u1 = 0u;
    float3 p0 = make_float3(0.0f, 0.0f, 0.0f);
    float3 d1 = make_float3(0.0f, 0.0f, 0.0f);
    float aLenSq = 0.0f;
    bool shortEdge = false;
    if (inBounds) {
        const float4 selfP0 = __ldg(&edgeGeo[e].p0);
        const float4 selfP1 = __ldg(&edgeGeo[e].p1);
        u0 = __float_as_uint(selfP0.w);
        u1 = __float_as_uint(selfP1.w);
        p0 = make_float3(selfP0.x, selfP0.y, selfP0.z);
        const float3 p1 = make_float3(selfP1.x, selfP1.y, selfP1.z);
        d1 = f3_sub(p1, p0);
        aLenSq = f3_dot(d1, d1);
        shortEdge = !isLongEdgeSq(aLenSq, u.queryRadius);
    }

    uint32_t myOwn = INVALID_ID;
    uint32_t myRev = INVALID_ID;
    uint32_t myVt0 = INVALID_ID;
    uint32_t myVt1 = INVALID_ID;
    if (shortEdge) {
        myOwn = __ldg(eeCandIn + e * CAND_STRIDE + sub);
        myRev = eeRevIn[e * CAND_STRIDE + sub];
        myVt0 = __ldg(vtCandOut + u0 * CAND_STRIDE + sub);
        myVt1 = __ldg(vtCandOut + u1 * CAND_STRIDE + sub);
    }

    const bool hasRevE = quadBallot(myRev != INVALID_ID, quadShift) != 0u;
    if (shortEdge && hasRevE) {
        eeRevIn[e * CAND_STRIDE + sub] = INVALID_ID;
    }

    bool hasSeed = quadBallot(myOwn != INVALID_ID || myRev != INVALID_ID || myVt0 != INVALID_ID || myVt1 != INVALID_ID, quadShift) != 0u;
    if (effDoHash == 0u) {
        bool nbrHit = false;
        if (shortEdge && !hasSeed) {
            const uint32_t gBase = e * 8u;
            const uint32_t ne0 = __ldg(edgeAdj8 + gBase + sub);
            if (ne0 != INVALID_ID && __ldg(eeCandIn + ne0 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
            if (!nbrHit && sub < 2u) {
                const uint32_t ne1 = __ldg(edgeAdj8 + gBase + 4u + sub);
                if (ne1 != INVALID_ID && __ldg(eeCandIn + ne1 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
            }
        }
        if (quadBallot(nbrHit, quadShift) != 0u) hasSeed = true;
    }

    const bool active = shortEdge && (effDoHash != 0u || hasSeed);
    if (shortEdge && !active) {
        eeCandOut[e * CAND_STRIDE + sub] = INVALID_ID;
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
    const float3 p1 = f3_add(p0, d1);
    const float3 loP = f3_min(p0, p1);
    const float3 hiP = f3_max(p0, p1);

    RingCache<kCompactAdj> adjU0, adjU1;
    adjU0.initInvalid();
    adjU1.initInvalid();
    if (active) {
        adjU0.load(vertAdj8Raw, u0);
        adjU1.load(vertAdj8Raw, u1);
    }

    StTop4 top;
    top.init(trackR2);

    // 1) Own temporal candidates
    bool dirty = false;
    if (active) {
        dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myOwn, edgeGeo, top);
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadEeTop4(top, trackR2);
    }

    // 2) Graph-JFA: 6 edge neighbors x 2 seeds (normal) or 4 neighbors x 1 seed (fastBudget)
    dirty = false;
    if (active) {
        const uint32_t gBase = e * 8u;
        if (fastBudget) {
            const uint32_t ne = __ldg(edgeAdj8 + gBase + sub);
            if (ne != INVALID_ID) {
                const uint32_t s0 = __ldg(eeCandIn + ne * CAND_STRIDE);
                if (s0 != INVALID_ID) {
                    dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, s0, edgeGeo, top);
                }
            }
        } else {
            const uint32_t secondarySlot = 1u + (u.edgeProbePhase % 3u);
            const uint32_t nbrOffset = sub >> 1u;
            const bool isSec = (sub & 1u) != 0u;
            #pragma unroll
            for (uint32_t r = 0u; r < 3u; ++r) {
                const uint32_t ne = __ldg(edgeAdj8 + gBase + r * 2u + nbrOffset);
                if (ne == INVALID_ID) break;
                const uint32_t neBase = ne * CAND_STRIDE;
                const uint32_t s0 = __ldg(eeCandIn + neBase);
                if (s0 == INVALID_ID) continue;
                uint32_t cand = s0;
                if (isSec) {
                    cand = __ldg(eeCandIn + neBase + secondarySlot);
                    if (cand == INVALID_ID) cand = __ldg(eeCandIn + neBase + 1u);
                }
                dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, cand, edgeGeo, top);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadEeTop4(top, trackR2);
    }

    // 3) VT-Face-Derived EE: deduplicate vt1 against vt0 via quad shuffles, then test
    const uint32_t v0_0 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 0u);
    const uint32_t v0_1 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 1u);
    const uint32_t v0_2 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 2u);
    const uint32_t v0_3 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 3u);
    const uint32_t v1_0 = __shfl_sync(0xFFFFFFFFu, myVt1, quadShift + 0u);
    const uint32_t v1_1 = __shfl_sync(0xFFFFFFFFu, myVt1, quadShift + 1u);
    const bool dupVt1 = (myVt1 == v0_0) || (myVt1 == v0_1) || (myVt1 == v0_2) || (myVt1 == v0_3);

    const uint32_t eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
    bool laneSentRev = false;
    dirty = false;
    if (active) {
        if (fastBudget) {
            // Single-pass 4-lane probe of top-2 VT faces from each endpoint (vt0.xy, vt1.xy)
            uint32_t f = (sub == 0u) ? v0_0 : ((sub == 1u) ? v0_1 : ((sub == 2u) ? v1_0 : v1_1));
            if (sub >= 2u && (f == v0_0 || f == v0_1)) f = INVALID_ID;
            if (f != INVALID_ID) {
                const uint32_t feBase = f * 3u;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t fe = __ldg(faceEdges + feBase + k);
                    if (fe < e) {
                        laneSentRev = true;
                        atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + sub + k) & 3u)], e);
                    } else {
                        dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                    }
                }
            }
        } else {
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t f = (pass == 0u) ? myVt0 : (dupVt1 ? INVALID_ID : myVt1);
                if (f == INVALID_ID) continue;
                const uint32_t feBase = f * 3u;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t fe = __ldg(faceEdges + feBase + k);
                    if (fe < e) {
                        laneSentRev = true;
                        atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + sub + k) & 3u)], e);
                    } else {
                        dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                    }
                }
            }
        }
    }
    const bool sentReverse = quadBallot(laneSentRev, quadShift) != 0u;
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadEeTop4(top, trackR2);
    }

    // 3b) Short-edge spatial probe with open-slot 2x2x2 midpoint cell rotation
    dirty = false;
    if (active && effDoHash != 0u) {
        const bool openSlot = (top.d3 == trackR2);
        if (openSlot || sentReverse) {
            float3 cellPos = f3_mul(f3_fma(d1, 0.5f, p0), u.invHashCell);
            if (openSlot) {
                const uint32_t rot = ((u.detectCount * 2654435761u) >> 29) ^ (e & 7u);
                cellPos.x += static_cast<float>(rot & 1u) - 0.5f;
                cellPos.y += static_cast<float>((rot >> 1) & 1u) - 0.5f;
                cellPos.z += static_cast<float>(rot >> 2) - 0.5f;
            }
            const uint32_t h = hashCell3(
                static_cast<int32_t>(floorf(cellPos.x)),
                static_cast<int32_t>(floorf(cellPos.y)),
                static_cast<int32_t>(floorf(cellPos.z)), u.hashMask);
            uint32_t cnt = __ldg(faceHashCount + h);
            if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
            const uint32_t totalEdges = cnt * 3u;
            for (uint32_t idx = sub; idx < totalEdges; idx += 4u) {
                const uint32_t s = idx / 3u;
                const uint32_t k = idx - s * 3u;
                const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h * 8u + s) * 3u + k);
                if (fe < e) {
                    if (openSlot) {
                        atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e);
                    }
                } else {
                    dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                }
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadEeTop4(top, trackR2);
    }

    // 3c) Reverse-neighbor feedback (after spatial probe so openSlot is preserved)
    dirty = false;
    if (active && hasRevE) {
        dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myRev, edgeGeo, top);
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadEeTop4(top, trackR2);
    }

    // 4) Wing frontier (with canonical reverse scatter for ne < e). On a triangulated sheet every
    //    Top-K edge except the nearest shares a triangle with a strictly closer one (paper Sec. 3),
    //    so an edge entering the Top-4 is a wing (edgeAdj8 slots 0..3) of an entry closer than it.
    //    Expand the wings of the closest entry not yet expanded, one wing per lane, once for each of
    //    the first three entries the list holds here: K-1 expansions find such an edge in the step it
    //    enters. An entry the frontier itself inserts closer than the remaining ones is expanded first.
    //    In Tier-3 fastBudget mode, do a single 1-expansion pass on top.id0 (4 wings across 4 lanes).
    const uint32_t rawExp = active
        ? ((top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u) + (top.id2 != INVALID_ID ? 1u : 0u))
        : 0u;
    const uint32_t expansions = fastBudget ? (rawExp > 0u ? 1u : 0u) : rawExp;
    const uint32_t maxExp = warpMaxU32(expansions);
    // The second and third entries are the next seeds unless an expansion inserts a closer entry:
    // read their wings now, so that the later expansions do not wait for the load.
    const uint32_t seed1 = (expansions > 1u) ? top.id1 : INVALID_ID;
    const uint32_t seed2 = (expansions > 2u) ? top.id2 : INVALID_ID;
    const uint32_t wing1 = (seed1 != INVALID_ID) ? __ldg(edgeAdj8 + seed1 * 8u + sub) : INVALID_ID;
    const uint32_t wing2 = (seed2 != INVALID_ID) ? __ldg(edgeAdj8 + seed2 * 8u + sub) : INVALID_ID;
    uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID;
    for (uint32_t j = 0u; j < maxExp; ++j) {
        dirty = false;
        if (j < expansions) {
            // The list is sorted by distance: take its first entry not expanded yet.
            uint32_t seed = INVALID_ID;
            if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
            else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
            else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
            else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
            if (seed != INVALID_ID) {
                if (j == 0u) exp0 = seed;
                else if (j == 1u) exp1 = seed;
                const uint32_t ne = (seed == seed1) ? wing1
                                  : ((seed == seed2) ? wing2 : __ldg(edgeAdj8 + seed * 8u + sub));
                if (ne != INVALID_ID) {
                    if (ne < e) {
                        atomicExch(&eeRevOut[ne * 4u + ((eeRevSlot + j + sub) & 3u)], e);
                    } else {
                        dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, ne, edgeGeo, top);
                    }
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeQuadEeTop4(top, trackR2);
        }
    }

    // 5) Write eeCandOut and coalesced 1-pair-per-lane emit
    uint32_t outE = INVALID_ID;
    if (active) {
        outE = top.slotId(sub);
        eeCandOut[e * CAND_STRIDE + sub] = outE;
    }

    const uint32_t emitCnt = (active && outE != INVALID_ID && outE > e) ? 1u : 0u;
    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 1, dst);
    if (emitCnt != 0u && dst < u.maxEePairs) {
        eePair0[dst] = e;
        eePair1[dst] = outE;
    }
}

// ---------- Kernel 5: Fixed-Grid Warp-Stealing Cooperative Long-Edge EE Tail (CUDA-Graph-Safe) ----------
template <bool kCompactAdj>
__global__ void __launch_bounds__(128) st_prop_ee_long_kernel(
    StCudaParams u,
    const StEdgeGeo* __restrict__ edgeGeo,
    const uint32_t* __restrict__ edgeAdj8,
    const uint32_t* __restrict__ vtCandOut,
    const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ eeCandIn,
    uint32_t* __restrict__ eeCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const void* __restrict__ vertAdj8Raw,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    uint32_t* __restrict__ longState,
    const uint32_t* __restrict__ longEdgeQueue
) {
    const uint32_t totalLong = min(longState[0], u.edgeCount);
    if (totalLong == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t cflSlot = u.detectCount & 1u;
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    const uint32_t effDoHash = (doHashMode != 0u) ? 1u : (doHashFlag ? doHashFlag[cflSlot] : 0u);
    const float trackR2 = u.queryRadius * u.queryRadius;
    const bool freshProbe = (effDoHash != 0u);
    const bool reuseProbe = (effDoHash == 0u) && doHashFlag &&
                            (u.detectCount - doHashFlag[2] == 1u) && (doHashFlag[3] != 0u);

    while (true) {
        uint32_t qIdx = 0u;
        if (lane == 0u) {
            qIdx = atomicAdd(longState + 1, 1u);
        }
        qIdx = __shfl_sync(0xFFFFFFFFu, qIdx, 0);
        if (qIdx >= totalLong) break;

        const uint32_t e = __ldg(longEdgeQueue + qIdx);
        const float4 selfP0 = __ldg(&edgeGeo[e].p0);
        const float4 selfP1 = __ldg(&edgeGeo[e].p1);
        const uint32_t u0 = __float_as_uint(selfP0.w);
        const uint32_t u1 = __float_as_uint(selfP1.w);
        const float3 p0 = make_float3(selfP0.x, selfP0.y, selfP0.z);
        const float3 p1 = make_float3(selfP1.x, selfP1.y, selfP1.z);
        const float3 d1 = f3_sub(p1, p0);
        const float aLenSq = f3_dot(d1, d1);
        const float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
        const float3 loP = f3_min(p0, p1);
        const float3 hiP = f3_max(p0, p1);

        const uint32_t myOwn = (lane < 4u) ? __ldg(eeCandIn + e * CAND_STRIDE + lane) : INVALID_ID;
        const uint32_t myRev = (lane < 4u) ? eeRevIn[e * CAND_STRIDE + lane] : INVALID_ID;
        const bool hasRevE = __any_sync(0xFFFFFFFFu, myRev != INVALID_ID);
        if (hasRevE && lane < 4u) {
            eeRevIn[e * CAND_STRIDE + lane] = INVALID_ID;
        }

        const bool hasOwn = __any_sync(0xFFFFFFFFu, myOwn != INVALID_ID);
        const bool hasVt = (__ldg(vtCandOut + u0 * CAND_STRIDE) != INVALID_ID)
                        || (__ldg(vtCandOut + u1 * CAND_STRIDE) != INVALID_ID);
        bool hasSeed = hasOwn || hasVt || hasRevE;
        if (!hasSeed && !freshProbe) {
            bool nbrHit = false;
            if (lane < 6u) {
                const uint32_t ne = __ldg(edgeAdj8 + e * 8u + lane);
                if (ne != INVALID_ID && __ldg(eeCandIn + ne * CAND_STRIDE) != INVALID_ID) nbrHit = true;
            }
            hasSeed = __any_sync(0xFFFFFFFFu, nbrHit);
        }
        if (!hasSeed && !freshProbe) {
            if (lane < 4u) {
                eeCandOut[e * CAND_STRIDE + lane] = INVALID_ID;
            }
            continue;
        }

        RingCache<kCompactAdj> adjU0, adjU1;
        adjU0.load(vertAdj8Raw, u0);
        adjU1.load(vertAdj8Raw, u1);

        StTop4 top;
        top.init(trackR2);
        const uint32_t eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;

        // 1) Own (0..3) + Graph-JFA 6 neighbors x 2 seeds (8..19) in parallel
        bool dirty = false;
        if (lane < 4u) {
            dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myOwn, edgeGeo, top);
        } else if (lane >= 8u && lane < 20u) {
            const uint32_t idx = lane - 8u;
            const uint32_t k = idx >> 1u;
            const bool isSec = (idx & 1u) != 0u;
            const uint32_t ne = __ldg(edgeAdj8 + e * 8u + k);
            if (ne != INVALID_ID) {
                const uint32_t neBase = ne * CAND_STRIDE;
                const uint32_t s0 = __ldg(eeCandIn + neBase);
                if (s0 != INVALID_ID) {
                    uint32_t cand = s0;
                    if (isSec) {
                        const uint32_t secSlot = 1u + (u.edgeProbePhase % 3u);
                        cand = __ldg(eeCandIn + neBase + secSlot);
                        if (cand == INVALID_ID) cand = __ldg(eeCandIn + neBase + 1u);
                    }
                    dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, cand, edgeGeo, top);
                }
            }
        }

        // 2) VT-Face-Derived EE: 8 faces x 3 edges = 24 candidates across lanes 0..23
        if (hasVt && lane < 24u) {
            const uint32_t fi = lane / 3u;
            const uint32_t ek = lane - fi * 3u;
            uint32_t f = (fi < 4u)
                ? __ldg(vtCandOut + u0 * CAND_STRIDE + fi)
                : __ldg(vtCandOut + u1 * CAND_STRIDE + (fi - 4u));
            if (fi >= 4u && f != INVALID_ID) {
                const uint4 vt0 = __ldg(reinterpret_cast<const uint4*>(vtCandOut) + u0);
                if (f == vt0.x || f == vt0.y || f == vt0.z || f == vt0.w) f = INVALID_ID;
            }
            if (f != INVALID_ID) {
                const uint32_t fe = __ldg(faceEdges + f * 3u + ek);
                if (fe < e) {
                    atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + fi + ek) & 3u)], e);
                } else {
                    dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }

        // 3) Parallel midpoint / quarter-point spatial probe + 27-cell recovery across all 32 lanes
        if (freshProbe) {
            const bool openSlot = (top.d3 == trackR2);
            const float3 midpoint = f3_mul(f3_fma(d1, 0.5f, p0), u.invHashCell);
            const int32_t mx = static_cast<int32_t>(floorf(midpoint.x));
            const int32_t my = static_cast<int32_t>(floorf(midpoint.y));
            const int32_t mz = static_cast<int32_t>(floorf(midpoint.z));
            float3 probePos = midpoint;
            if (openSlot) {
                const uint32_t rot = ((u.detectCount * 2654435761u) >> 29) ^ (e & 7u);
                probePos.x += static_cast<float>(rot & 1u) - 0.5f;
                probePos.y += static_cast<float>((rot >> 1) & 1u) - 0.5f;
                probePos.z += static_cast<float>(rot >> 2) - 0.5f;
            }
            const uint32_t h = hashCell3(
                static_cast<int32_t>(floorf(probePos.x)),
                static_cast<int32_t>(floorf(probePos.y)),
                static_cast<int32_t>(floorf(probePos.z)), u.hashMask);
            uint32_t cnt = __ldg(faceHashCount + h);
            if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
            dirty = false;
            if (lane < cnt * 3u) {
                const uint32_t s = lane / 3u;
                const uint32_t k = lane - s * 3u;
                const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h * 8u + s) * 3u + k);
                if (fe < e) {
                    if (openSlot) {
                        atomicExch(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e);
                    }
                } else {
                    dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop4(top, trackR2);
            }

            // Center-to-tip first-frame crossing recovery: lanes 0..26 probe all 27 cells in 1 step.
            if (top.id0 == INVALID_ID) {
                dirty = false;
                if (lane < 27u) {
                    const int32_t dx = static_cast<int32_t>(lane % 3u);
                    const int32_t dy = static_cast<int32_t>((lane / 3u) % 3u);
                    const int32_t dz = static_cast<int32_t>(lane / 9u);
                    const uint32_t nh = hashCell3(
                        mx + (dx == 2 ? -1 : dx),
                        my + (dy == 2 ? -1 : dy),
                        mz + (dz == 2 ? -1 : dz), u.hashMask);
                    uint32_t count = __ldg(faceHashCount + nh);
                    if (count > HASH_SLOTS_VT) count = HASH_SLOTS_VT;
                    for (uint32_t s = 0u; s < count; ++s) {
                        const uint32_t base = __ldg(faceHashSlots + nh * 8u + s) * 3u;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            const uint32_t fe = __ldg(faceEdges + base + k);
                            dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                        }
                    }
                }
                if (__any_sync(0xFFFFFFFFu, dirty)) {
                    mergeWarpEeTop4(top, trackR2);
                }
            }
        } else if (reuseProbe) {
            const float invC = __uint_as_float(doHashFlag[3]);
            const float3 cp0 = f3_mul(f3_fma(d1, 0.25f, p0), invC);
            const float3 cp1 = f3_mul(f3_fma(d1, 0.75f, p0), invC);
            const uint32_t h0 = hashCell3(
                static_cast<int32_t>(floorf(cp0.x)),
                static_cast<int32_t>(floorf(cp0.y)),
                static_cast<int32_t>(floorf(cp0.z)), u.hashMask);
            const uint32_t h1 = hashCell3(
                static_cast<int32_t>(floorf(cp1.x)),
                static_cast<int32_t>(floorf(cp1.y)),
                static_cast<int32_t>(floorf(cp1.z)), u.hashMask);
            dirty = false;
            uint32_t cnt0 = __ldg(faceHashCount + h0);
            if (cnt0 > HASH_SLOTS_VT) cnt0 = HASH_SLOTS_VT;
            if (lane < cnt0 * 3u) {
                const uint32_t s = lane / 3u;
                const uint32_t k = lane - s * 3u;
                const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h0 * 8u + s) * 3u + k);
                if (fe > e) {
                    dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                }
            }
            if (h1 != h0) {
                uint32_t cnt1 = __ldg(faceHashCount + h1);
                if (cnt1 > HASH_SLOTS_VT) cnt1 = HASH_SLOTS_VT;
                if (lane < cnt1 * 3u) {
                    const uint32_t s = lane / 3u;
                    const uint32_t k = lane - s * 3u;
                    const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h1 * 8u + s) * 3u + k);
                    if (fe > e) {
                        dirty |= evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, top);
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop4(top, trackR2);
            }
        }

        // 3c) Reverse-neighbor feedback (after spatial probe / 27-cell recovery so top.id0==INVALID_ID is preserved)
        if (hasRevE) {
            dirty = false;
            if (lane < 4u) {
                dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myRev, edgeGeo, top);
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop4(top, trackR2);
            }
        }

        // 4) Wing frontier (see st_prop_ee_kernel), one wing per lane 0..3. The list is the same in
        //    every lane, so the warp runs the expansions in step.
        const uint32_t expansions = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                                  + (top.id2 != INVALID_ID ? 1u : 0u);
        uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID;
        for (uint32_t j = 0u; j < expansions; ++j) {
            uint32_t seed = INVALID_ID;
            if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
            else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
            else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
            else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
            if (seed == INVALID_ID) break;
            if (j == 0u) exp0 = seed;
            else if (j == 1u) exp1 = seed;
            dirty = false;
            if (lane < 4u) {
                const uint32_t ne = __ldg(edgeAdj8 + seed * 8u + lane);
                if (ne != INVALID_ID) {
                    if (ne < e) {
                        atomicExch(&eeRevOut[ne * 4u + ((eeRevSlot + j + lane) & 3u)], e);
                    } else {
                        dirty = evalEdgeCand<kCompactAdj>(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, ne, edgeGeo, top);
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop4(top, trackR2);
            }
        }

        // 5) Write eeCandOut and emit (lanes 0..3)
        const uint32_t outE = (lane < 4u) ? top.slotId(lane) : INVALID_ID;
        if (lane < 4u) {
            eeCandOut[e * CAND_STRIDE + lane] = outE;
        }
        const uint32_t emitCnt = (lane < 4u && outE != INVALID_ID && outE > e) ? 1u : 0u;
        uint32_t dst = 0u;
        warpReserveSlots(emitCnt, pairCounts + 1, dst);
        if (emitCnt != 0u && dst < u.maxEePairs) {
            eePair0[dst] = e;
            eePair1[dst] = outE;
        }
    }
}

template <bool kCompactAdj>
static void dispatchStProp(
    const StCudaParams& params,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_stLongState,
    const uint32_t* d_stLongEdgeQueue,
    const uint32_t* d_vertGraph8,
    const void* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    const uint32_t* d_faceHashCount,
    const uint32_t* d_faceHashSlots,
    const StFaceGeo* d_stFaceGeo,
    const StEdgeGeo* d_stEdgeGeo,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_vtRevIn,
    uint32_t* d_vtRevOut,
    uint32_t* d_eeRevIn,
    uint32_t* d_eeRevOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    cudaStream_t stream
) {
    const uint32_t vtBlocks = (params.vertexCount * 4u + 127u) / 128u;
    if (vtBlocks > 0u) {
        st_prop_vt_kernel<kCompactAdj><<<vtBlocks, 128, 0, stream>>>(
            params, d_pos, d_stFaceGeo, d_vertGraph8, d_vertAdj8, d_faceAdj4,
            d_faceHashCount, d_faceHashSlots,
            d_vtCandIn, d_vtCandOut,
            d_pairCounts, d_vtPairV, d_vtPairF,
            d_stPrevPos4, d_stDoHashFlag,
            d_vertFace2, d_vtRevIn, d_vtRevOut
        );
    }

    const uint32_t eeBlocks = (params.edgeCount * 4u + 127u) / 128u;
    if (eeBlocks > 0u) {
        // Run cooperative long-edge tail before short edges so higher-ID short edges keep
        // canonical reverse-hint priority when colliding on the same destination slot.
        const uint32_t longRaw = (params.edgeCount + 3u) / 4u;
        const uint32_t longBlocks = (longRaw < 256u) ? longRaw : 256u;
        st_prop_ee_long_kernel<kCompactAdj><<<longBlocks, 128, 0, stream>>>(
            params, d_stEdgeGeo, d_edgeAdj8,
            d_vtCandOut, d_faceEdges,
            d_eeCandIn, d_eeCandOut,
            d_pairCounts, d_eePair0, d_eePair1,
            d_vertAdj8, d_faceHashCount, d_faceHashSlots,
            d_stDoHashFlag,
            d_eeRevIn, d_eeRevOut,
            d_stLongState, d_stLongEdgeQueue
        );

        st_prop_ee_kernel<kCompactAdj><<<eeBlocks, 128, 0, stream>>>(
            params, d_stEdgeGeo, d_edgeAdj8,
            d_vtCandOut, d_faceEdges,
            d_eeCandIn, d_eeCandOut,
            d_pairCounts, d_eePair0, d_eePair1,
            d_vertAdj8, d_faceHashCount, d_faceHashSlots,
            d_stDoHashFlag,
            d_eeRevIn, d_eeRevOut
        );
    }
}

cudaError_t launchStKnn(
    const StCudaParams& params,
    bool cflCheck,
    bool forgetBuild,
    bool compactAdj,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_stLongState,
    uint32_t* d_stLongEdgeQueue,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint32_t* d_vertGraph8,
    const void* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    uint32_t* d_faceHashCount,
    uint32_t* d_faceHashSlots,
    StFaceGeo* d_stFaceGeo,
    StEdgeGeo* d_stEdgeGeo,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_vtRevIn,
    uint32_t* d_vtRevOut,
    uint32_t* d_eeRevIn,
    uint32_t* d_eeRevOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    cudaStream_t stream
) {
    const uint32_t clearThreads = (params.hashBuckets + 3u) / 4u;
    const uint32_t clearBlocks = (clearThreads + 255u) / 256u;
    const uint32_t packBlocks = (max(params.faceCount, params.edgeCount) + 255u) / 256u;

    if ((params.doHash & FCD_ST_DO_HASH_MASK) != 0u) {
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(
            params, 0u, d_faceHashCount, d_pairCounts, d_stDoHashFlag, d_stLongState);
    } else if (cflCheck) {
        const uint32_t cflBlocks = (params.vertexCount + 255u) / 256u;
        if (cflBlocks > 0u) {
            st_cfl_check_kernel<<<cflBlocks, 256, 0, stream>>>(
                params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_pairCounts, d_stLongState);
        }
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(
            params, 0u, d_faceHashCount, d_pairCounts, d_stDoHashFlag, d_stLongState);
    } else {
        st_clear_hash_kernel<<<1, 32, 0, stream>>>(
            params, forgetBuild ? 1u : 0u, d_faceHashCount, d_pairCounts, d_stDoHashFlag, d_stLongState);
    }

    if (packBlocks > 0u) {
        st_pack_insert_hash_kernel<<<packBlocks, 256, 0, stream>>>(
            params, d_pos, d_faces, d_faceHashCount, d_faceHashSlots,
            d_edges, d_stFaceGeo, d_stEdgeGeo, d_stDoHashFlag, d_stLongState, d_stLongEdgeQueue);
    }

    if (compactAdj) {
        dispatchStProp<true>(
            params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_stLongState, d_stLongEdgeQueue,
            d_vertGraph8, d_vertAdj8, d_faceAdj4, d_faceEdges, d_edgeAdj8, d_vertFace2,
            d_faceHashCount, d_faceHashSlots, d_stFaceGeo, d_stEdgeGeo,
            d_vtCandIn, d_vtCandOut, d_eeCandIn, d_eeCandOut,
            d_vtRevIn, d_vtRevOut, d_eeRevIn, d_eeRevOut,
            d_pairCounts, d_vtPairV, d_vtPairF, d_eePair0, d_eePair1, stream);
    } else {
        dispatchStProp<false>(
            params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_stLongState, d_stLongEdgeQueue,
            d_vertGraph8, d_vertAdj8, d_faceAdj4, d_faceEdges, d_edgeAdj8, d_vertFace2,
            d_faceHashCount, d_faceHashSlots, d_stFaceGeo, d_stEdgeGeo,
            d_vtCandIn, d_vtCandOut, d_eeCandIn, d_eeCandOut,
            d_vtRevIn, d_vtRevOut, d_eeRevIn, d_eeRevOut,
            d_pairCounts, d_vtPairV, d_vtPairF, d_eePair0, d_eePair1, stream);
    }
    return cudaGetLastError();
}

} // namespace fcd
