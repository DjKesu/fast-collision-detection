#include "meshlet_knn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fcd {

namespace {

constexpr uint32_t MS_INVALID_ID          = 0xFFFFFFFFu;
constexpr uint32_t MS_LOCAL_BIT           = 0x80000000u;
constexpr uint32_t MS_ID_MASK             = 0x7FFFFFFFu;
constexpr uint32_t MS_MAX_FACES           = 32u;
constexpr uint32_t MS_MAX_VERTS           = 32u;
constexpr uint32_t MS_MAX_CLUSTER_VERTS   = 32u;
constexpr uint32_t MS_SG_PER_TG           = 2u;
constexpr uint32_t MS_LONG_WARPS_PER_TG   = 4u;
constexpr uint32_t MS_CAND_CAP            = 64u;
constexpr uint32_t MS_DISC_STRIDE         = 6u;
constexpr float    MS_CREASE_R            = 0.0024f;
constexpr float    MS_CREASE_R2           = MS_CREASE_R * MS_CREASE_R;
constexpr float    MS_CFL_STEP_SCALE_SQ   = 0.55f * 0.55f;
constexpr float    MS_CFL_CUM_SCALE_SQ    = 1.25f * 1.25f;
constexpr float    MS_EE_REVGATE_SCALE_SQ = 0.58f * 0.58f;
constexpr float    MS_SLAB_INV_SCALE      = 1.0f / 127.0f;
constexpr float    MS_MESHLET_DIAG_MULT   = 7.0f;
constexpr float    MS_COARSE_EDGE_MULT    = 2.0f;
constexpr float    MS_LONG_EDGE_MULT      = 2.1f;
constexpr float    MS_CLUSTER_DIAG_MULT   = 14.0f;

struct MeshletCudaParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t meshletCount;
    uint32_t queryClusterCount;
    uint32_t longEdgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    float    queryRadiusSq;
    uint32_t flagSlot;
    uint32_t stepIdx;
    uint32_t pad0;
};

struct MeshletDirectNeighbors {
    uint4 first;
    uint4 second;
};

struct MeshletVertLocalMask {
    uint32_t m0, m1;
    uint32_t inc0, ring0;
    uint32_t inc1, ring1;
};

// 4-wide FP16 triangle AABB slab (48 bytes / 4 faces) packed as __half2 pairs for spherical culling.
struct alignas(16) MeshletTriBox4 {
    __half2 minX01, minX23, minY01, minY23;
    __half2 minZ01, minZ23, maxX01, maxX23;
    __half2 maxY01, maxY23, maxZ01, maxZ23;
};

// 32-wide FP16 AABB slab (384 bytes / 32 boxes) shared by MeshletBox32 and SuperBox32.
struct alignas(16) MeshletBox32 {
    __half minX[32], minY[32], minZ[32];
    __half maxX[32], maxY[32], maxZ[32];
};

// 32-wide conservative oriented-slab SAT bounds (256 bytes / 32 meshlets = 8B/meshlet).
struct alignas(16) MeshletSlab32 {
    int8_t nx[32], ny[32], nz[32], pad[32];
    __half sMin[32], sMax[32];
};

struct MsTop4 {
    uint32_t b0, b1, b2, b3;
    float    d0, d1, d2, d3;
    float    worst;
};

struct Half3 {
    __half x, y, z;
};

// ============================================================================
// Device FP16, Warp, Quad, Compact Adjacency, Slab SAT & Top-4 Helpers
// ============================================================================
__device__ __forceinline__ float3 msReadV3(const float* __restrict__ pos, uint32_t idx) {
    return readV3(pos, idx);
}

__device__ __forceinline__ Half3 msRoundDownHalf3(float3 v) {
    return { __float2half_rd(v.x), __float2half_rd(v.y), __float2half_rd(v.z) };
}

__device__ __forceinline__ Half3 msRoundUpHalf3(float3 v) {
    return { __float2half_ru(v.x), __float2half_ru(v.y), __float2half_ru(v.z) };
}

__device__ __forceinline__ void msStoreBox32(MeshletBox32* boxes, uint32_t idx, float3 lo, float3 hi) {
    const uint32_t blk = idx >> 5u, sl = idx & 31u;
    boxes[blk].minX[sl] = __float2half_rd(lo.x);
    boxes[blk].minY[sl] = __float2half_rd(lo.y);
    boxes[blk].minZ[sl] = __float2half_rd(lo.z);
    boxes[blk].maxX[sl] = __float2half_ru(hi.x);
    boxes[blk].maxY[sl] = __float2half_ru(hi.y);
    boxes[blk].maxZ[sl] = __float2half_ru(hi.z);
}

__device__ __forceinline__ __half msHalfGapSq3(
    __half aLoX, __half aLoY, __half aLoZ, __half aHiX, __half aHiY, __half aHiZ,
    Half3 bLo, Half3 bHi
) {
    const __half z = __float2half(0.0f);
    const __half gx = __hmax(__hmax(__hsub(aLoX, bHi.x), __hsub(bLo.x, aHiX)), z);
    const __half gy = __hmax(__hmax(__hsub(aLoY, bHi.y), __hsub(bLo.y, aHiY)), z);
    const __half gz = __hmax(__hmax(__hsub(aLoZ, bHi.z), __hsub(bLo.z, aHiZ)), z);
    return __hfma(gx, gx, __hfma(gy, gy, __hmul(gz, gz)));
}

__device__ __forceinline__ void msTriBoxDistSq4(
    const MeshletTriBox4& tb, Half3 lo, Half3 hi,
    __half2& out01, __half2& out23
) {
    const __half2 z2   = __float2half2_rn(0.0f);
    const __half2 loX2 = __half2half2(lo.x), hiX2 = __half2half2(hi.x);
    const __half2 loY2 = __half2half2(lo.y), hiY2 = __half2half2(hi.y);
    const __half2 loZ2 = __half2half2(lo.z), hiZ2 = __half2half2(hi.z);

    const __half2 gx01 = __hmax2(__hmax2(__hsub2(tb.minX01, hiX2), __hsub2(loX2, tb.maxX01)), z2);
    const __half2 gy01 = __hmax2(__hmax2(__hsub2(tb.minY01, hiY2), __hsub2(loY2, tb.maxY01)), z2);
    const __half2 gz01 = __hmax2(__hmax2(__hsub2(tb.minZ01, hiZ2), __hsub2(loZ2, tb.maxZ01)), z2);
    out01 = __hfma2(gx01, gx01, __hfma2(gy01, gy01, __hmul2(gz01, gz01)));

    const __half2 gx23 = __hmax2(__hmax2(__hsub2(tb.minX23, hiX2), __hsub2(loX2, tb.maxX23)), z2);
    const __half2 gy23 = __hmax2(__hmax2(__hsub2(tb.minY23, hiY2), __hsub2(loY2, tb.maxY23)), z2);
    const __half2 gz23 = __hmax2(__hmax2(__hsub2(tb.minZ23, hiZ2), __hsub2(loZ2, tb.maxZ23)), z2);
    out23 = __hfma2(gx23, gx23, __hfma2(gy23, gy23, __hmul2(gz23, gz23)));
}

__device__ __forceinline__ uint32_t msMask4(__half2 d01, __half2 d23, __half thresh) {
    return (static_cast<uint32_t>(__hle(__low2half(d01), thresh)))
         | (static_cast<uint32_t>(__hle(__high2half(d01), thresh)) << 1u)
         | (static_cast<uint32_t>(__hle(__low2half(d23), thresh)) << 2u)
         | (static_cast<uint32_t>(__hle(__high2half(d23), thresh)) << 3u);
}

__device__ __forceinline__ void msShuffleHalf4(__half v, int baseL, __half2& out01, __half2& out23) {
    const uint16_t raw = __half_as_ushort(v);
    const uint16_t h0 = __shfl_sync(0xFFFFFFFFu, raw, baseL);
    const uint16_t h1 = __shfl_sync(0xFFFFFFFFu, raw, baseL + 1);
    const uint16_t h2 = __shfl_sync(0xFFFFFFFFu, raw, baseL + 2);
    const uint16_t h3 = __shfl_sync(0xFFFFFFFFu, raw, baseL + 3);
    out01 = __halves2half2(__ushort_as_half(h0), __ushort_as_half(h1));
    out23 = __halves2half2(__ushort_as_half(h2), __ushort_as_half(h3));
}

__device__ __forceinline__ float warpMinF(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warpMaxF(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warpSumF(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float3 warpMinF3(float3 v) {
    return make_float3(warpMinF(v.x), warpMinF(v.y), warpMinF(v.z));
}

__device__ __forceinline__ float3 warpMaxF3(float3 v) {
    return make_float3(warpMaxF(v.x), warpMaxF(v.y), warpMaxF(v.z));
}

__device__ __forceinline__ uint32_t msQuadBallot(bool pred, uint32_t quadShift) {
    return (__ballot_sync(0xFFFFFFFFu, pred) >> quadShift) & 0xFu;
}

// Conservative oriented-slab squared-distance test for a segment (a0, a1) against meshlet slab.
__device__ __forceinline__ bool msSlabSegHitSq(
    const MeshletSlab32* __restrict__ slabs, uint32_t blk, uint32_t sl,
    float3 a0, float3 a1, float maxD2
) {
    if (slabs[blk].pad[sl] == 0) return true;
    const float3 n = make_float3(
        static_cast<float>(slabs[blk].nx[sl]) * MS_SLAB_INV_SCALE,
        static_cast<float>(slabs[blk].ny[sl]) * MS_SLAB_INV_SCALE,
        static_cast<float>(slabs[blk].nz[sl]) * MS_SLAB_INV_SCALE
    );
    const float sMin = __half2float(slabs[blk].sMin[sl]);
    const float sMax = __half2float(slabs[blk].sMax[sl]);
    const float p0 = f3_dot(n, a0), p1 = f3_dot(n, a1);
    const float lo = fminf(p0, p1), hi = fmaxf(p0, p1);
    const float d = fmaxf(0.0f, fmaxf(sMin - hi, lo - sMax) - 1.0e-4f);
    return (d * d) <= maxD2;
}

// Conservative oriented-slab squared-distance test for a cluster AABB (cMid, cHalf).
__device__ __forceinline__ bool msSlabBoxHitSq(
    const MeshletSlab32* __restrict__ slabs, uint32_t blk, uint32_t sl,
    float3 cMid, float3 cHalf, float maxD2
) {
    if (slabs[blk].pad[sl] == 0) return true;
    const float3 n = make_float3(
        static_cast<float>(slabs[blk].nx[sl]) * MS_SLAB_INV_SCALE,
        static_cast<float>(slabs[blk].ny[sl]) * MS_SLAB_INV_SCALE,
        static_cast<float>(slabs[blk].nz[sl]) * MS_SLAB_INV_SCALE
    );
    const float sMin = __half2float(slabs[blk].sMin[sl]);
    const float sMax = __half2float(slabs[blk].sMax[sl]);
    const float center = f3_dot(n, cMid);
    const float rad = fabsf(n.x) * cHalf.x + fabsf(n.y) * cHalf.y + fabsf(n.z) * cHalf.z;
    const float d = fmaxf(0.0f, fmaxf(sMin - (center + rad), (center - rad) - sMax) - 1.0e-4f);
    return (d * d) <= maxD2;
}

// Conservative Kay-Kajiya segment vs [mLo - rPad, mHi + rPad] slab test.
__device__ __forceinline__ bool msSegExpandedBoxHit(
    float3 a0, float3 d, Half3 mLoH, Half3 mHiH, float rPad
) {
    const float loX = __half2float(mLoH.x) - rPad, hiX = __half2float(mHiH.x) + rPad;
    const float loY = __half2float(mLoH.y) - rPad, hiY = __half2float(mHiH.y) + rPad;
    const float loZ = __half2float(mLoH.z) - rPad, hiZ = __half2float(mHiH.z) + rPad;
    float tMin = 0.0f, tMax = 1.0f;
    if (fabsf(d.x) > 1.0e-7f) {
        const float inv = 1.0f / d.x;
        const float t0 = (loX - a0.x) * inv, t1 = (hiX - a0.x) * inv;
        tMin = fmaxf(tMin, fminf(t0, t1)); tMax = fminf(tMax, fmaxf(t0, t1));
    } else if (a0.x < loX || a0.x > hiX) return false;
    if (fabsf(d.y) > 1.0e-7f) {
        const float inv = 1.0f / d.y;
        const float t0 = (loY - a0.y) * inv, t1 = (hiY - a0.y) * inv;
        tMin = fmaxf(tMin, fminf(t0, t1)); tMax = fminf(tMax, fmaxf(t0, t1));
    } else if (a0.y < loY || a0.y > hiY) return false;
    if (fabsf(d.z) > 1.0e-7f) {
        const float inv = 1.0f / d.z;
        const float t0 = (loZ - a0.z) * inv, t1 = (hiZ - a0.z) * inv;
        tMin = fmaxf(tMin, fminf(t0, t1)); tMax = fminf(tMax, fmaxf(t0, t1));
    } else if (a0.z < loZ || a0.z > hiZ) return false;
    return tMin <= tMax;
}

__device__ __forceinline__ uint32_t msLane4(uint4 v, uint32_t k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

// On-demand 1-ring vertex adjacency (zero persistent registers; compact mode uses 16B __ldg + __vcmpeq2).
template <bool kCompactV>
__device__ __forceinline__ bool msVertAdjContains(const void* __restrict__ raw, uint32_t baseV, uint32_t target) {
    if constexpr (kCompactV) {
        const int32_t diff = static_cast<int32_t>(target) - static_cast<int32_t>(baseV);
        if (diff < -32767 || diff > 32767) return false;
        const uint4 packed = __ldg(static_cast<const uint4*>(raw) + baseV);
        const uint32_t d16 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(diff)));
        const uint32_t dPair = d16 | (d16 << 16u);
        return (__vcmpeq2(packed.x, dPair) | __vcmpeq2(packed.y, dPair) |
                __vcmpeq2(packed.z, dPair) | __vcmpeq2(packed.w, dPair)) != 0u;
    } else {
        const uint4* p = static_cast<const uint4*>(raw);
        const uint4 f = __ldg(p + baseV * 2u);
        if (target == f.x || target == f.y || target == f.z || target == f.w) return true;
        const uint4 s = __ldg(p + baseV * 2u + 1u);
        return target == s.x || target == s.y || target == s.z || target == s.w;
    }
}

template <bool kCompactV>
__device__ __forceinline__ bool msVertAdjContainsPair(
    const void* __restrict__ raw, uint32_t baseV, uint32_t t0, uint32_t t1
) {
    if constexpr (kCompactV) {
        const int32_t d0 = static_cast<int32_t>(t0) - static_cast<int32_t>(baseV);
        const int32_t d1 = static_cast<int32_t>(t1) - static_cast<int32_t>(baseV);
        const bool ok0 = (d0 >= -32767 && d0 <= 32767);
        const bool ok1 = (d1 >= -32767 && d1 <= 32767);
        if (!ok0 && !ok1) return false;
        const uint4 packed = __ldg(static_cast<const uint4*>(raw) + baseV);
        if (ok0) {
            const uint32_t p0 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(d0)));
            const uint32_t dp0 = p0 | (p0 << 16u);
            if ((__vcmpeq2(packed.x, dp0) | __vcmpeq2(packed.y, dp0) |
                 __vcmpeq2(packed.z, dp0) | __vcmpeq2(packed.w, dp0)) != 0u) return true;
        }
        if (ok1) {
            const uint32_t p1 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(d1)));
            const uint32_t dp1 = p1 | (p1 << 16u);
            if ((__vcmpeq2(packed.x, dp1) | __vcmpeq2(packed.y, dp1) |
                 __vcmpeq2(packed.z, dp1) | __vcmpeq2(packed.w, dp1)) != 0u) return true;
        }
        return false;
    } else {
        const uint4* p = static_cast<const uint4*>(raw);
        const uint4 f = __ldg(p + baseV * 2u);
        if (t0 == f.x || t0 == f.y || t0 == f.z || t0 == f.w ||
            t1 == f.x || t1 == f.y || t1 == f.z || t1 == f.w) return true;
        const uint4 s = __ldg(p + baseV * 2u + 1u);
        return (t0 == s.x || t0 == s.y || t0 == s.z || t0 == s.w ||
                t1 == s.x || t1 == s.y || t1 == s.z || t1 == s.w);
    }
}

template <bool kCompactV>
__device__ __forceinline__ bool msIsLocalFaceLazy(
    const void* __restrict__ raw, uint32_t baseV, uint32_t ra, uint32_t rb, uint32_t rc
) {
    if constexpr (kCompactV) {
        const int32_t da = static_cast<int32_t>(ra) - static_cast<int32_t>(baseV);
        const int32_t db = static_cast<int32_t>(rb) - static_cast<int32_t>(baseV);
        const int32_t dc = static_cast<int32_t>(rc) - static_cast<int32_t>(baseV);
        const bool oka = (da >= -32767 && da <= 32767);
        const bool okb = (db >= -32767 && db <= 32767);
        const bool okc = (dc >= -32767 && dc <= 32767);
        if (!oka && !okb && !okc) return false;
        const uint4 packed = __ldg(static_cast<const uint4*>(raw) + baseV);
        auto hit = [&](int32_t d) {
            const uint32_t u16 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(d)));
            const uint32_t dp = u16 | (u16 << 16u);
            return (__vcmpeq2(packed.x, dp) | __vcmpeq2(packed.y, dp) |
                    __vcmpeq2(packed.z, dp) | __vcmpeq2(packed.w, dp)) != 0u;
        };
        return (oka && hit(da)) || (okb && hit(db)) || (okc && hit(dc));
    } else {
        const uint4* p = static_cast<const uint4*>(raw);
        const uint4 f = __ldg(p + baseV * 2u);
        if (ra == f.x || ra == f.y || ra == f.z || ra == f.w ||
            rb == f.x || rb == f.y || rb == f.z || rb == f.w ||
            rc == f.x || rc == f.y || rc == f.z || rc == f.w) return true;
        const uint4 s = __ldg(p + baseV * 2u + 1u);
        return (ra == s.x || ra == s.y || ra == s.z || ra == s.w ||
                rb == s.x || rb == s.y || rb == s.z || rb == s.w ||
                rc == s.x || rc == s.y || rc == s.z || rc == s.w);
    }
}

template <bool kCompactV>
__device__ __forceinline__ uint32_t msLoadVertAdjAt(const void* __restrict__ raw, uint32_t baseV, uint32_t idx) {
    if constexpr (kCompactV) {
        const int16_t d = __ldg(static_cast<const int16_t*>(raw) + baseV * 8u + idx);
        return (d == -32768) ? MS_INVALID_ID : static_cast<uint32_t>(static_cast<int32_t>(baseV) + static_cast<int32_t>(d));
    } else {
        return __ldg(static_cast<const uint32_t*>(raw) + baseV * 8u + idx);
    }
}

template <bool kCompactE>
__device__ __forceinline__ uint32_t msLoadEdgeAdjAt(const void* __restrict__ raw, uint32_t re, uint32_t idx) {
    if constexpr (kCompactE) {
        const int16_t d = __ldg(static_cast<const int16_t*>(raw) + re * 8u + idx);
        return (d == -32768) ? MS_INVALID_ID : static_cast<uint32_t>(static_cast<int32_t>(re) + static_cast<int32_t>(d));
    } else {
        return __ldg(static_cast<const uint32_t*>(raw) + re * 8u + idx);
    }
}

// ============================================================================
// Scalar & Quad-Cooperative Sorted Top-4 Caches
// ============================================================================
__device__ __forceinline__ MsTop4 msTop4Empty(float r2) {
    return { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, r2, r2, r2, r2, r2 };
}

__device__ __forceinline__ bool msTop4Contains(const MsTop4& t, uint32_t id) {
    return ((t.b0 & MS_ID_MASK) == id) || ((t.b1 & MS_ID_MASK) == id) ||
           ((t.b2 & MS_ID_MASK) == id) || ((t.b3 & MS_ID_MASK) == id);
}

__device__ __forceinline__ void msTop4Insert(MsTop4& t, uint32_t id, float d) {
    if (t.d0 >= t.d1 && t.d0 >= t.d2 && t.d0 >= t.d3)      { t.b0 = id; t.d0 = d; }
    else if (t.d1 >= t.d2 && t.d1 >= t.d3)                 { t.b1 = id; t.d1 = d; }
    else if (t.d2 >= t.d3)                                 { t.b2 = id; t.d2 = d; }
    else                                                   { t.b3 = id; t.d3 = d; }
    t.worst = fmaxf(fmaxf(t.d0, t.d1), fmaxf(t.d2, t.d3));
}

__device__ __forceinline__ void msTop4PromoteBest(MsTop4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
}

__device__ __forceinline__ void msTop4PromoteTop2(MsTop4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint32_t tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint32_t tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
}

__device__ __forceinline__ void msPromoteDiverseSlot0(MsTop4& t, float r2) {
    msTop4PromoteTop2(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint32_t bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 1u)      { uint32_t tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint32_t tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint32_t tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
    }
    if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) != 0u) {
        uint32_t bestNl = 0u;
        float bestD = r2;
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 2u)      { uint32_t tb = t.b1; t.b1 = t.b2; t.b2 = tb; float td = t.d1; t.d1 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint32_t tb = t.b1; t.b1 = t.b3; t.b3 = tb; float td = t.d1; t.d1 = t.d3; t.d3 = td; }
    }
}

__device__ __forceinline__ uint4 msTop4Pack(const MsTop4& t) {
    return make_uint4(t.b0, t.b1, t.b2, t.b3);
}

// Sorted 4-entry register cache for 4-lane intra-warp cooperative VT/EE kernels.
struct MsSortedTop4 {
    uint32_t id0, id1, id2, id3;
    float    d0, d1, d2, d3;

    __device__ __forceinline__ void init(float r2) {
        id0 = MS_INVALID_ID; id1 = MS_INVALID_ID; id2 = MS_INVALID_ID; id3 = MS_INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    __device__ __forceinline__ bool containsRaw(uint32_t rawId) const {
        return ((id0 & MS_ID_MASK) == rawId) || ((id1 & MS_ID_MASK) == rawId) ||
               ((id2 & MS_ID_MASK) == rawId) || ((id3 & MS_ID_MASK) == rawId);
    }

    __device__ __forceinline__ bool insert(uint32_t packedId, float dist2) {
        if (dist2 >= d3) return false;
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = packedId;
                } else {
                    d1 = dist2; id1 = packedId;
                }
            } else {
                d2 = dist2; id2 = packedId;
            }
        } else {
            d3 = dist2; id3 = packedId;
        }
        return true;
    }

    __device__ __forceinline__ void eraseRaw(uint32_t rawId, float r2) {
        if ((id0 & MS_ID_MASK) == rawId) {
            id0 = id1; d0 = d1; id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = MS_INVALID_ID; d3 = r2;
        } else if ((id1 & MS_ID_MASK) == rawId) {
            id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = MS_INVALID_ID; d3 = r2;
        } else if ((id2 & MS_ID_MASK) == rawId) {
            id2 = id3; d2 = d3; id3 = MS_INVALID_ID; d3 = r2;
        } else if ((id3 & MS_ID_MASK) == rawId) {
            id3 = MS_INVALID_ID; d3 = r2;
        }
    }

    __device__ __forceinline__ uint32_t slotPacked(uint32_t k) const {
        return (k == 0u) ? id0 : ((k == 1u) ? id1 : ((k == 2u) ? id2 : id3));
    }

    __device__ __forceinline__ void promoteDiverseTop2() {
        if (id0 != MS_INVALID_ID && (id0 & MS_LOCAL_BIT) != 0u) {
            if (id1 != MS_INVALID_ID && (id1 & MS_LOCAL_BIT) == 0u) {
                uint32_t ti = id0; id0 = id1; id1 = ti;
                float td = d0; d0 = d1; d1 = td;
            } else if (id2 != MS_INVALID_ID && (id2 & MS_LOCAL_BIT) == 0u) {
                uint32_t ti = id0; id0 = id2; id2 = ti;
                float td = d0; d0 = d2; d2 = td;
            } else if (id3 != MS_INVALID_ID && (id3 & MS_LOCAL_BIT) == 0u) {
                uint32_t ti = id0; id0 = id3; id3 = ti;
                float td = d0; d0 = d3; d3 = td;
            }
        }
        if (id1 != MS_INVALID_ID && (id1 & MS_LOCAL_BIT) != 0u) {
            if (id2 != MS_INVALID_ID && (id2 & MS_LOCAL_BIT) == 0u) {
                uint32_t ti = id1; id1 = id2; id2 = ti;
                float td = d1; d1 = d2; d2 = td;
            } else if (id3 != MS_INVALID_ID && (id3 & MS_LOCAL_BIT) == 0u) {
                uint32_t ti = id1; id1 = id3; id3 = ti;
                float td = d1; d1 = d3; d3 = td;
            }
        }
    }
};

__device__ __forceinline__ bool msBetterMasked(float dA, uint32_t idA, float dB, uint32_t idB) {
    return (dA < dB) || (dA == dB && (idA & MS_ID_MASK) < (idB & MS_ID_MASK));
}

// Convergent 4-lane XOR-shuffle Top-4 union merge (zero shared memory, zero CTA barriers).
__device__ __forceinline__ void msMergeQuadTop4(MsSortedTop4& top, float r2) {
    MsSortedTop4 cur = top;
    uint32_t o0 = MS_INVALID_ID, o1 = MS_INVALID_ID, o2 = MS_INVALID_ID, o3 = MS_INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 1);
        float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, 1);
        if (msBetterMasked(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 2);
        pd  = __shfl_xor_sync(0xFFFFFFFFu, wd, 2);
        if (msBetterMasked(pd, pid, wd, wid)) { wid = pid; wd = pd; }

        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        if (rank < 3u && wid != MS_INVALID_ID) {
            cur.eraseRaw(wid & MS_ID_MASK, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

__device__ __forceinline__ void msEmitWarpPairs(
    uint32_t cnt,
    uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1,
    uint32_t a2, uint32_t b2, uint32_t a3, uint32_t b3,
    uint32_t maxPairs, uint32_t* pairCount, uint32_t* outA, uint32_t* outB
) {
    uint32_t dst = 0u;
    warpReserveSlots(cnt, pairCount, dst);
    if (cnt > 0u && dst      < maxPairs) { outA[dst]      = a0; outB[dst]      = b0; }
    if (cnt > 1u && dst + 1u < maxPairs) { outA[dst + 1u] = a1; outB[dst + 1u] = b1; }
    if (cnt > 2u && dst + 2u < maxPairs) { outA[dst + 2u] = a2; outB[dst + 2u] = b2; }
    if (cnt > 3u && dst + 3u < maxPairs) { outA[dst + 3u] = a3; outB[dst + 3u] = b3; }
}

__device__ __forceinline__ float msTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float maxD2) {
    const float3 ap = f3_sub(p, a), ab = f3_sub(b, a), ac = f3_sub(c, a);
    const float3 n = f3_cross(ab, ac);
    const float nn = f3_dot(n, n);
    if (nn <= 0.0f) {
        float collapsedD2 = 0.0f;
        if (fcd_collapsed_tri_dist_sq(a, b, c, p, collapsedD2)) return collapsedD2;
    }
    const float dPlane = f3_dot(ap, n);
    if (dPlane * dPlane > maxD2 * nn) return 1.0e20f;
    const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return f3_dot(ap, ap);
    const float3 bp = f3_sub(p, b);
    const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return f3_dot(bp, bp);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float3 d = f3_sub(ap, f3_mul(ab, d1 / (d1 - d3)));
        return f3_dot(d, d);
    }
    const float3 cp = f3_sub(p, c);
    const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return f3_dot(cp, cp);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float3 d = f3_sub(ap, f3_mul(ac, d2 / (d2 - d6)));
        return f3_dot(d, d);
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float3 d = f3_sub(bp, f3_mul(f3_sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
        return f3_dot(d, d);
    }
    if (nn > 0.0f) return (dPlane * dPlane) / nn;
    const float invD = 1.0f / (va + vb + vc);
    const float3 d = f3_sub(f3_sub(ap, f3_mul(ab, vb * invD)), f3_mul(ac, vc * invD));
    return f3_dot(d, d);
}

__device__ __forceinline__ float msEdgeEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA, float3 p2, float3 d2
) {
    const float3 r = f3_sub(p1, p2);
    const float e = f3_dot(d2, d2);
    const float invE = (e > 1.0e-12f) ? (1.0f / e) : 0.0f;
    const float f = f3_dot(d2, r), c = f3_dot(d1, r), b = f3_dot(d1, d2);
    const float denom = fmaf(a, e, -b * b);
    float s = (denom > 1.0e-12f * a * e) ? __saturatef(fmaf(b, f, -e * c) / denom) : 0.0f;
    float t = (b * s + f) * invE;
    if (t <= 0.0f)      { t = 0.0f; s = __saturatef(-c * invA); }
    else if (t >= 1.0f) { t = 1.0f; s = __saturatef((b - c) * invA); }
    const float3 diff = f3_sub(f3_add(p1, f3_mul(d1, s)), f3_add(p2, f3_mul(d2, t)));
    return f3_dot(diff, diff);
}

// ============================================================================
// Kernel 1: Gather reordered positions & evaluate CFL displacement trigger
// ============================================================================
__global__ __launch_bounds__(256, 4)
void ms_gather_pos_cfl_kernel(
    MeshletCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ reordToOrigV,
    float4* __restrict__ pos4Out,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ doDiscFlag,
    uint32_t* __restrict__ pairCounts
) {
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid  = threadIdx.x;
    const uint32_t lane = lid & 31u;

    if (tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        doDiscFlag[u.flagSlot ^ 1u] = 0u;
        doDiscFlag[2u + (u.flagSlot ^ 1u)] = 0u;
        if (u.stepIdx == 0u) {
            doDiscFlag[u.flagSlot] = 1u;
            doDiscFlag[2u + u.flagSlot] = 0u;
            doDiscFlag[4] = 0u;
        } else {
            const uint32_t s = doDiscFlag[4] + 1u;
            doDiscFlag[4] = s;
            if (s >= MS_DISC_STRIDE) doDiscFlag[u.flagSlot] = 1u;
        }
    }

    const uint32_t rv = tgId * 256u + lid;
    bool fast = false;
    if (rv < u.vertexCount) {
        const float3 p = msReadV3(pos, __ldg(reordToOrigV + rv));
        if (u.stepIdx != 0u) {
            const float4 cur = pos4Out[rv];
            const float4 prv = __ldg(prevPos4 + rv);
            const float3 dpStep = make_float3(p.x - cur.x, p.y - cur.y, p.z - cur.z);
            const float3 dpCum  = make_float3(p.x - prv.x, p.y - prv.y, p.z - prv.z);
            fast = (f3_dot(dpStep, dpStep) > u.queryRadiusSq * MS_CFL_STEP_SCALE_SQ) ||
                   (f3_dot(dpCum,  dpCum)  > u.queryRadiusSq * MS_CFL_CUM_SCALE_SQ);
        }
        pos4Out[rv] = make_float4(p.x, p.y, p.z, 0.0f);
    }
    if (__any_sync(0xFFFFFFFFu, fast) && lane == 0u) {
        atomicExch(doDiscFlag + u.flagSlot, 1u);
    }
}

// ============================================================================
// Kernel 2: Build FP16 TriBoxes + MeshletBox32 + Slab32 + SuperBox32
// ============================================================================
__global__ __launch_bounds__(256, 4)
void ms_build_boxes_kernel(
    MeshletCudaParams u,
    const uint32_t* __restrict__ meshletOrigVerts,
    const float* __restrict__ pos,
    MeshletBox32* __restrict__ superBoxes,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletFacesLocal,
    MeshletTriBox4* __restrict__ triBoxesOut,
    MeshletBox32* __restrict__ meshletBoxes32,
    MeshletSlab32* __restrict__ meshletSlabs32,
    const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t blk = blockIdx.x;
    if (blk >= ((u.meshletCount + 31u) >> 5u)) return;

    const uint32_t lid  = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;

    __shared__ float sLoX[8], sLoY[8], sLoZ[8];
    __shared__ float sHiX[8], sHiY[8], sHiZ[8];
    __shared__ float sVertX[8][32], sVertY[8][32], sVertZ[8][32];

    float3 sgLo = make_float3(10000.0f, 10000.0f, 10000.0f);
    float3 sgHi = make_float3(-10000.0f, -10000.0f, -10000.0f);

    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            const uint32_t ov = __ldg(meshletOrigVerts + m * MS_MAX_VERTS + lane);
            const float3 p = (ov < u.vertexCount) ? msReadV3(pos, ov) : make_float3(0.0f, 0.0f, 0.0f);
            sVertX[sgId][lane] = p.x;
            sVertY[sgId][lane] = p.y;
            sVertZ[sgId][lane] = p.z;
            const float3 lo = warpMinF3(p), hi = warpMaxF3(p);
            __syncwarp();

            const uint32_t fCnt = __ldg(meshletFaceCount + m);
            __half tLoX = __float2half(65000.0f), tLoY = __float2half(65000.0f), tLoZ = __float2half(65000.0f);
            __half tHiX = __float2half(-65000.0f), tHiY = __float2half(-65000.0f), tHiZ = __float2half(-65000.0f);
            float3 fn = make_float3(0.0f, 0.0f, 0.0f);
            if (lane < fCnt) {
                const uint32_t fp = __ldg(meshletFacesLocal + m * MS_MAX_FACES + lane);
                const uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                const float3 a = make_float3(sVertX[sgId][ia], sVertY[sgId][ia], sVertZ[sgId][ia]);
                const float3 b = make_float3(sVertX[sgId][ib], sVertY[sgId][ib], sVertZ[sgId][ib]);
                const float3 c = make_float3(sVertX[sgId][ic], sVertY[sgId][ic], sVertZ[sgId][ic]);
                const float3 fLo = f3_min(a, f3_min(b, c)), fHi = f3_max(a, f3_max(b, c));
                tLoX = __float2half_rd(fLo.x); tLoY = __float2half_rd(fLo.y); tLoZ = __float2half_rd(fLo.z);
                tHiX = __float2half_ru(fHi.x); tHiY = __float2half_ru(fHi.y); tHiZ = __float2half_ru(fHi.z);
                fn = f3_cross(f3_sub(b, a), f3_sub(c, a));
            }
            const int baseL = static_cast<int>(lane & ~3u);
            MeshletTriBox4 tb;
            msShuffleHalf4(tLoX, baseL, tb.minX01, tb.minX23);
            msShuffleHalf4(tLoY, baseL, tb.minY01, tb.minY23);
            msShuffleHalf4(tLoZ, baseL, tb.minZ01, tb.minZ23);
            msShuffleHalf4(tHiX, baseL, tb.maxX01, tb.maxX23);
            msShuffleHalf4(tHiY, baseL, tb.maxY01, tb.maxY23);
            msShuffleHalf4(tHiZ, baseL, tb.maxZ01, tb.maxZ23);
            if ((lane & 3u) == 0u) triBoxesOut[m * 8u + (lane >> 2u)] = tb;

            // Conservative oriented-slab normal (skip projection reductions when axis-aligned)
            const float3 nSum = make_float3(warpSumF(fn.x), warpSumF(fn.y), warpSumF(fn.z));
            const float nLen2 = f3_dot(nSum, nSum);
            const float3 nUnit = (nLen2 > 1.0e-8f) ? f3_mul(nSum, rsqrtf(nLen2)) : make_float3(0.0f, 0.0f, 1.0f);
            const int nxI = max(-126, min(126, static_cast<int>(truncf(nUnit.x * 126.0f))));
            const int nyI = max(-126, min(126, static_cast<int>(truncf(nUnit.y * 126.0f))));
            const int nzI = max(-126, min(126, static_cast<int>(truncf(nUnit.z * 126.0f))));
            const int maxAxis = max(abs(nxI), max(abs(nyI), abs(nzI)));
            const uint32_t sbBlk = m >> 5u, sbSl = m & 31u;
            if (maxAxis < 120) {
                const float3 nQ = make_float3(nxI * MS_SLAB_INV_SCALE, nyI * MS_SLAB_INV_SCALE, nzI * MS_SLAB_INV_SCALE);
                const float proj = f3_dot(nQ, p);
                const float sMin = warpMinF(proj) - 1.0e-4f;
                const float sMax = warpMaxF(proj) + 1.0e-4f;
                if (lane == 0u) {
                    meshletSlabs32[sbBlk].nx[sbSl]   = static_cast<int8_t>(nxI);
                    meshletSlabs32[sbBlk].ny[sbSl]   = static_cast<int8_t>(nyI);
                    meshletSlabs32[sbBlk].nz[sbSl]   = static_cast<int8_t>(nzI);
                    meshletSlabs32[sbBlk].pad[sbSl]  = 1;
                    meshletSlabs32[sbBlk].sMin[sbSl] = __float2half_rd(sMin);
                    meshletSlabs32[sbBlk].sMax[sbSl] = __float2half_ru(sMax);
                }
            } else if (lane == 0u) {
                meshletSlabs32[sbBlk].pad[sbSl] = 0;
            }
            if (lane == 0u) {
                msStoreBox32(meshletBoxes32, m, lo, hi);
                sgLo = f3_min(sgLo, lo);
                sgHi = f3_max(sgHi, hi);
            }
        }
    }

    if (lane == 0u) {
        sLoX[sgId] = sgLo.x; sLoY[sgId] = sgLo.y; sLoZ[sgId] = sgLo.z;
        sHiX[sgId] = sgHi.x; sHiY[sgId] = sgHi.y; sHiZ[sgId] = sgHi.z;
    }
    __syncthreads();

    if (lid == 0u) {
        float3 outLo = make_float3(sLoX[0], sLoY[0], sLoZ[0]);
        float3 outHi = make_float3(sHiX[0], sHiY[0], sHiZ[0]);
        #pragma unroll
        for (uint32_t i = 1u; i < 8u; ++i) {
            outLo = f3_min(outLo, make_float3(sLoX[i], sLoY[i], sLoZ[i]));
            outHi = f3_max(outHi, make_float3(sHiX[i], sHiY[i], sHiZ[i]));
        }
        msStoreBox32(superBoxes, blk, outLo, outHi);
    }
}

// ============================================================================
// VT Discovery & Reuse Helpers
// ============================================================================
template <bool kCompactV>
__device__ __forceinline__ void msTestVtFaceDisc(
    uint32_t rv, float3 myP,
    const void* __restrict__ reordVertAdj8,
    uint32_t slot, uint32_t maxSlot, uint32_t faceCount,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    MsTop4& top
) {
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    const uint4 fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return;
    const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
    if (rv == ra || rv == rb || rv == rc) return;
    const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
    const float td2 = msTriDistSqBounded(
        make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
        make_float3(pc4.x, pc4.y, pc4.z), myP, top.worst
    );
    if (td2 < top.worst) {
        if (td2 >= MS_CREASE_R2 && msIsLocalFaceLazy<kCompactV>(reordVertAdj8, rv, ra, rb, rc)) return;
        msTop4Insert(top, slot, td2);
    }
}

template <bool kCompactV>
__device__ __forceinline__ void msTestMeshletVt(
    uint32_t m, Half3 mLoH, Half3 mHiH,
    bool active, uint32_t myRv, float3 myP, Half3 myLoH, Half3 myHiH,
    const MeshletVertLocalMask& myLoc, __half creaseH,
    const MeshletTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    const void* __restrict__ reordVertAdj8,
    MsTop4& top, __half& worstD2H
) {
    const __half pg2 = msHalfGapSq3(mLoH.x, mLoH.y, mLoH.z, mHiH.x, mHiH.y, mHiH.z, myLoH, myHiH);
    const bool laneHit = active && __hle(pg2, worstD2H);
    if (!__any_sync(0xFFFFFFFFu, laneHit)) return;

    const uint32_t tbBase = m * 8u, fBaseSlot = m * MS_MAX_FACES;
    uint32_t passMask = 0u;
    const bool isLoc0 = (m == myLoc.m0), isLoc1 = (m == myLoc.m1);
    const bool anyLoc = __any_sync(0xFFFFFFFFu, laneHit && (isLoc0 || isLoc1));
    if (laneHit) {
        if (anyLoc) {
            uint32_t creaseMask = 0u;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                __half2 d01, d23;
                msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH, d01, d23);
                const uint32_t shift = g << 2u;
                passMask   |= (msMask4(d01, d23, worstD2H) << shift);
                creaseMask |= (msMask4(d01, d23, creaseH)  << shift);
            }
            if (isLoc0)      { passMask &= ~myLoc.inc0; passMask &= ~(myLoc.ring0 & ~creaseMask); }
            else if (isLoc1) { passMask &= ~myLoc.inc1; passMask &= ~(myLoc.ring1 & ~creaseMask); }
        } else {
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                __half2 d01, d23;
                msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH, d01, d23);
                passMask |= (msMask4(d01, d23, worstD2H) << (g << 2u));
            }
        }
        if ((top.b0 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b0 & 31u));
        if ((top.b1 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b1 & 31u));
        if ((top.b2 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b2 & 31u));
        if ((top.b3 ^ fBaseSlot) < MS_MAX_FACES) passMask &= ~(1u << (top.b3 & 31u));
    }
    if (!__any_sync(0xFFFFFFFFu, passMask != 0u)) return;

    while (passMask != 0u) {
        const uint32_t fi = static_cast<uint32_t>(__ffs(static_cast<int>(passMask)) - 1);
        passMask &= (passMask - 1u);
        const uint32_t slot = fBaseSlot + fi;
        const uint4 fv = __ldg(meshletFaceReordVerts + slot);
        const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
        if (myRv == ra || myRv == rb || myRv == rc) continue;
        const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
        const float td2 = msTriDistSqBounded(
            make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
            make_float3(pc4.x, pc4.y, pc4.z), myP, top.worst
        );
        if (td2 < top.worst) {
            if (td2 >= MS_CREASE_R2 && msIsLocalFaceLazy<kCompactV>(reordVertAdj8, myRv, ra, rb, rc)) continue;
            msTop4Insert(top, slot, td2);
            worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
        }
    }
}

template <bool kCompactV>
__device__ __forceinline__ void msFlushCandList(
    const uint32_t* sCand, uint32_t head, uint32_t tail,
    bool active, uint32_t myRv, float3 myP, Half3 myLoH, Half3 myHiH,
    const MeshletVertLocalMask& myLoc, __half creaseH,
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    const void* __restrict__ reordVertAdj8,
    MsTop4& top, __half& worstD2H
) {
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t lo = (pass == 0u) ? 0u : tail;
        const uint32_t hi = (pass == 0u) ? head : MS_CAND_CAP;
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t m = sCand[i], blk = m >> 5u, sl = m & 31u;
            const Half3 mLoH = { meshletBoxes32[blk].minX[sl], meshletBoxes32[blk].minY[sl], meshletBoxes32[blk].minZ[sl] };
            const Half3 mHiH = { meshletBoxes32[blk].maxX[sl], meshletBoxes32[blk].maxY[sl], meshletBoxes32[blk].maxZ[sl] };
            msTestMeshletVt<kCompactV>(m, mLoH, mHiH, active, myRv, myP, myLoH, myHiH, myLoc, creaseH,
                                       triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
        }
    }
}

template <bool kCompactV>
__device__ __forceinline__ void msTagLocalSlot(
    uint32_t& b, float d, uint32_t rv, uint32_t maxSlot,
    const void* __restrict__ reordVertAdj8,
    const uint4* __restrict__ meshletFaceReordVerts
) {
    if (b < maxSlot && d < MS_CREASE_R2) {
        const uint4 fv = __ldg(meshletFaceReordVerts + b);
        if (msIsLocalFaceLazy<kCompactV>(reordVertAdj8, rv, fv.x, fv.y, fv.z)) b |= MS_LOCAL_BIT;
    }
}

__device__ __forceinline__ void msEmitVtTop4(
    bool doEmit, uint32_t origV, uint32_t maxSlot, uint32_t faceCount, uint32_t maxVtPairs,
    const MsTop4& top, const uint4* __restrict__ meshletFaceReordVerts,
    uint32_t* __restrict__ pairCounts, uint32_t* __restrict__ vtPairV, uint32_t* __restrict__ vtPairF
) {
    uint32_t e0 = MS_INVALID_ID, e1 = MS_INVALID_ID, e2 = MS_INVALID_ID, e3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        const uint4 ids = make_uint4(
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
        );
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t id = msLane4(ids, k);
            const uint32_t f = (id < maxSlot) ? __ldg(&meshletFaceReordVerts[id].w) : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt == 0u) e0 = f; else if (cnt == 1u) e1 = f; else if (cnt == 2u) e2 = f; else e3 = f;
                ++cnt;
            }
        }
    }
    msEmitWarpPairs(cnt, origV, e0, origV, e1, origV, e2, origV, e3, maxVtPairs, pairCounts + 0, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 3: Cooperative SuperBox32 + Slab32 + FP16 TriBox4 Discovery VT
// ============================================================================
template <bool kCompactV>
__global__ __launch_bounds__(64, 14)
void ms_query_vt_kernel(
    MeshletCudaParams u,
    const float4* __restrict__ pos4,
    const uint2* __restrict__ clusterSpan,
    const uint32_t* __restrict__ reordToOrigV,
    const void* __restrict__ reordVertAdj8,
    const uint4* __restrict__ vtTop4In,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    const MeshletTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const MeshletVertLocalMask* __restrict__ vertLocalMask,
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletSlab32* __restrict__ meshletSlabs32,
    const MeshletBox32* __restrict__ superBoxes,
    uint4* __restrict__ vtTop4Out,
    float4* __restrict__ prevPos4,
    const uint4* __restrict__ faceAdj4,
    uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t sgId = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (tgId == 0u && sgId == 0u && lane == 0u) doDiscFlag[4] = 0u;

    const uint32_t cIdx = tgId * MS_SG_PER_TG + sgId;
    if (cIdx >= u.queryClusterCount) return;

    __shared__ uint32_t sWork[MS_SG_PER_TG][MS_CAND_CAP];

    const uint2 span = __ldg(clusterSpan + cIdx);
    const bool active = (lane < span.y) && (span.x + lane < u.vertexCount);
    const uint32_t myRv = active ? (span.x + lane) : min(span.x, u.vertexCount - 1u);
    const float4 p4 = __ldg(pos4 + myRv);
    const float3 myP = make_float3(p4.x, p4.y, p4.z);
    const uint32_t origV = active ? __ldg(reordToOrigV + myRv) : MS_INVALID_ID;
    const MeshletVertLocalMask myLoc = active
        ? vertLocalMask[myRv]
        : MeshletVertLocalMask{ MS_INVALID_ID, MS_INVALID_ID, 0u, 0u, 0u, 0u };

    if (active) prevPos4[myRv] = make_float4(myP.x, myP.y, myP.z, 0.0f);

    const float r2 = u.queryRadiusSq;
    MsTop4 top = msTop4Empty(r2);
    const uint32_t maxSlot = u.meshletCount * MS_MAX_FACES;

    uint32_t prevX = MS_INVALID_ID;
    if (u.stepIdx != 0u) {
        if (active) {
            const uint4 prev = __ldg(vtTop4In + myRv);
            prevX = prev.x & MS_ID_MASK;
            if (prevX < maxSlot) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t sk = msLane4(prev, k);
                    if (sk == MS_INVALID_ID) continue;
                    msTestVtFaceDisc<kCompactV>(myRv, myP, reordVertAdj8, sk & MS_ID_MASK, maxSlot,
                                                u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
        }
        const uint32_t nbr1 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 1);
        const uint32_t nbr4 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 4);
        if (active && top.worst > 0.25f * r2) {
            msTestVtFaceDisc<kCompactV>(myRv, myP, reordVertAdj8, nbr1, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
            msTestVtFaceDisc<kCompactV>(myRv, myP, reordVertAdj8, nbr4, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        }
        if (active) {
            msTop4PromoteTop2(top);
            const uint32_t s0 = top.b0, s1 = top.b1;
            #pragma unroll
            for (uint32_t si = 0u; si < 2u; ++si) {
                const uint32_t sd = (si == 0u) ? s0 : s1;
                if (sd < maxSlot) {
                    const uint4 nbr = __ldg(faceAdj4 + sd);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        const uint32_t nf = msLane4(nbr, k);
                        if (nf == MS_INVALID_ID) break;
                        msTestVtFaceDisc<kCompactV>(myRv, myP, reordVertAdj8, nf, maxSlot,
                                                    u.faceCount, meshletFaceReordVerts, pos4, top);
                    }
                }
            }
        }
    }

    __half worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
    const __half creaseH = __float2half_ru(MS_CREASE_R2 * 1.005f + 1.0e-6f);
    const Half3 myLoH = msRoundDownHalf3(myP), myHiH = msRoundUpHalf3(myP);
    const Half3 cLoH = msRoundDownHalf3(warpMinF3(myP)), cHiH = msRoundUpHalf3(warpMaxF3(myP));
    __half maxClusterW2H = __float2half_ru(warpMaxF(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
    const uint32_t laneLtMask = (1u << lane) - 1u;

    uint32_t head = 0u, tail = MS_CAND_CAP;
    const uint32_t numBox32 = (u.meshletCount + 31u) >> 5u;
    const uint32_t numSuper = (numBox32 + 31u) >> 5u;

    for (uint32_t sb = 0u; sb < numSuper; ++sb) {
        const uint32_t boxIdx = (sb << 5u) + lane;
        bool sbHit = false;
        if (boxIdx < numBox32) {
            const __half d2s = msHalfGapSq3(
                superBoxes[sb].minX[lane], superBoxes[sb].minY[lane], superBoxes[sb].minZ[lane],
                superBoxes[sb].maxX[lane], superBoxes[sb].maxY[lane], superBoxes[sb].maxZ[lane],
                cLoH, cHiH
            );
            sbHit = __hle(d2s, maxClusterW2H);
        }
        uint32_t sbMask = __ballot_sync(0xFFFFFFFFu, sbHit);

        while (sbMask != 0u) {
            const uint32_t blk = (sb << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(sbMask)) - 1);
            sbMask &= (sbMask - 1u);
            const uint32_t m = (blk << 5u) + lane;

            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                const __half d2m = msHalfGapSq3(
                    meshletBoxes32[blk].minX[lane], meshletBoxes32[blk].minY[lane], meshletBoxes32[blk].minZ[lane],
                    meshletBoxes32[blk].maxX[lane], meshletBoxes32[blk].maxY[lane], meshletBoxes32[blk].maxZ[lane],
                    cLoH, cHiH
                );
                if (__hle(d2m, maxClusterW2H)) {
                    bool slabOk = true;
                    if (meshletSlabs32[blk].pad[lane] != 0) {
                        const float3 cLoF = make_float3(__half2float(cLoH.x), __half2float(cLoH.y), __half2float(cLoH.z));
                        const float3 cHiF = make_float3(__half2float(cHiH.x), __half2float(cHiH.y), __half2float(cHiH.z));
                        slabOk = msSlabBoxHitSq(meshletSlabs32, blk, lane,
                                                f3_mul(f3_add(cLoF, cHiF), 0.5f),
                                                f3_mul(f3_sub(cHiF, cLoF), 0.5f),
                                                __half2float(maxClusterW2H));
                    }
                    const bool isZero = __heq(d2m, __float2half(0.0f));
                    hitZero = slabOk && isZero;
                    hitFar  = slabOk && !isZero;
                }
            }
            const uint32_t maskZ = __ballot_sync(0xFFFFFFFFu, hitZero);
            const uint32_t maskF = __ballot_sync(0xFFFFFFFFu, hitFar);
            const uint32_t nZ = __popc(maskZ);
            const uint32_t nF = __popc(maskF);
            if (nZ + nF > 0u) {
                if (head + nZ + (MS_CAND_CAP - tail) + nF > MS_CAND_CAP) {
                    __syncwarp();
                    msFlushCandList<kCompactV>(sWork[sgId], head, tail, active, myRv, myP, myLoH, myHiH, myLoc, creaseH,
                                               meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
                    head = 0u; tail = MS_CAND_CAP;
                    maxClusterW2H = __float2half_ru(warpMaxF(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                if (nZ > 0u) {
                    const uint32_t offZ = __popc(maskZ & laneLtMask);
                    if (hitZero) sWork[sgId][head + offZ] = m;
                    head += nZ;
                }
                if (nF > 0u) {
                    const uint32_t offF = __popc(maskF & laneLtMask);
                    if (hitFar) sWork[sgId][tail - 1u - offF] = m;
                    tail -= nF;
                }
            }
        }
    }
    if (head > 0u || tail < MS_CAND_CAP) {
        __syncwarp();
        msFlushCandList<kCompactV>(sWork[sgId], head, tail, active, myRv, myP, myLoH, myHiH, myLoc, creaseH,
                                   meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
    }

    if (active) {
        if (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2) {
            msTagLocalSlot<kCompactV>(top.b0, top.d0, myRv, maxSlot, reordVertAdj8, meshletFaceReordVerts);
            msTagLocalSlot<kCompactV>(top.b1, top.d1, myRv, maxSlot, reordVertAdj8, meshletFaceReordVerts);
            msTagLocalSlot<kCompactV>(top.b2, top.d2, myRv, maxSlot, reordVertAdj8, meshletFaceReordVerts);
            msTagLocalSlot<kCompactV>(top.b3, top.d3, myRv, maxSlot, reordVertAdj8, meshletFaceReordVerts);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv] = msTop4Pack(top);
    }
    msEmitVtTop4(active, origV, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 4: Adjacent 4-Lane Cooperative Temporal Reuse VT (clean steps)
// ============================================================================
template <bool kCompactV>
__device__ __forceinline__ bool msEvalVtCandReuse(
    uint32_t rv, float3 myP, const void* __restrict__ reordVertAdj8,
    uint32_t slot, uint32_t maxSlot, uint32_t faceCount,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    MsSortedTop4& top
) {
    if (slot >= maxSlot || top.containsRaw(slot)) return false;
    const uint4 fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return false;
    const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
    if (rv == ra || rv == rb || rv == rc) return false;
    const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
    const float3 pa = make_float3(pa4.x, pa4.y, pa4.z);
    const float3 pb = make_float3(pb4.x, pb4.y, pb4.z);
    const float3 pc = make_float3(pc4.x, pc4.y, pc4.z);
    const float3 fLo = f3_min(pa, f3_min(pb, pc));
    const float3 fHi = f3_max(pa, f3_max(pb, pc));
    const float3 gap = f3_max(f3_max(f3_sub(myP, fHi), f3_sub(fLo, myP)), make_float3(0.0f, 0.0f, 0.0f));
    if (f3_dot(gap, gap) >= top.d3) return false;
    const float td2 = msTriDistSqBounded(pa, pb, pc, myP, top.d3);
    if (td2 < top.d3) {
        const bool isLoc = msIsLocalFaceLazy<kCompactV>(reordVertAdj8, rv, ra, rb, rc);
        if (isLoc && td2 >= MS_CREASE_R2) return false;
        return top.insert(slot | (isLoc ? MS_LOCAL_BIT : 0u), td2);
    }
    return false;
}

template <bool kCompactV>
__global__ __launch_bounds__(128, 8)
void ms_reuse_vt_kernel(
    MeshletCudaParams u,
    const float4* __restrict__ pos4,
    const uint32_t* __restrict__ reordToOrigV,
    const void* __restrict__ reordVertAdj8,
    const uint32_t* __restrict__ vtTop4InFlat,
    uint32_t* __restrict__ vtTop4OutFlat,
    const uint4* __restrict__ meshletFaceReordVerts,
    const uint32_t* __restrict__ faceAdj4Flat,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] != 0u) return;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t v = tid >> 2u;
    const bool inBounds = (v < u.vertexCount);
    const uint32_t maxSlot = u.meshletCount * MS_MAX_FACES;

    const uint32_t myOwnRaw = inBounds ? __ldg(vtTop4InFlat + v * 4u + sub) : MS_INVALID_ID;
    const uint32_t own0Raw = __shfl_sync(0xFFFFFFFFu, myOwnRaw, quadShift);
    const uint32_t own0Id = (own0Raw != MS_INVALID_ID) ? (own0Raw & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 4);
    const uint32_t simdN4 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 16);

    bool hasSeed = inBounds && ((own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN4 < maxSlot));
    uint32_t nbA = MS_INVALID_ID, nbB = MS_INVALID_ID;
    if (inBounds) {
        nbA = msLoadVertAdjAt<kCompactV>(reordVertAdj8, v, sub);
        if (sub < 2u) nbB = msLoadVertAdjAt<kCompactV>(reordVertAdj8, v, 4u + sub);
    }
    bool nbrHit = false;
    if (inBounds && !hasSeed) {
        if (nbA < u.vertexCount && (__ldg(vtTop4InFlat + nbA * 4u) & MS_ID_MASK) < maxSlot) nbrHit = true;
        if (!nbrHit && nbB < u.vertexCount && (__ldg(vtTop4InFlat + nbB * 4u) & MS_ID_MASK) < maxSlot) nbrHit = true;
    }
    if (msQuadBallot(nbrHit, quadShift) != 0u) hasSeed = true;

    const bool active = inBounds && hasSeed;
    if (inBounds && !active) {
        vtTop4OutFlat[v * 4u + sub] = MS_INVALID_ID;
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float r2 = u.queryRadiusSq;
    MsSortedTop4 top;
    top.init(r2);

    float3 myP = make_float3(0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 p4 = __ldg(pos4 + v);
        myP = make_float3(p4.x, p4.y, p4.z);
    }

    // 1) Own previous Top-4 in 1 parallel step
    bool dirty = false;
    if (active && myOwnRaw != MS_INVALID_ID) {
        const uint32_t slot = myOwnRaw & MS_ID_MASK;
        if (slot < maxSlot) {
            const uint4 fv = __ldg(meshletFaceReordVerts + slot);
            if (fv.w < u.faceCount) {
                const float4 pa4 = __ldg(pos4 + fv.x), pb4 = __ldg(pos4 + fv.y), pc4 = __ldg(pos4 + fv.z);
                const float td2 = msTriDistSqBounded(
                    make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
                    make_float3(pc4.x, pc4.y, pc4.z), myP, top.d3
                );
                if (td2 < top.d3) {
                    const bool isLoc = ((myOwnRaw & MS_LOCAL_BIT) != 0u);
                    if (!isLoc || td2 < MS_CREASE_R2) {
                        dirty = top.insert(isLoc ? (slot | MS_LOCAL_BIT) : slot, td2);
                    }
                }
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 2) Spatial warp-shuffle + 6 1-ring topological neighbors in 2 parallel steps
    dirty = false;
    if (active) {
        const uint32_t sA = (nbA < u.vertexCount) ? (__ldg(vtTop4InFlat + nbA * 4u) & MS_ID_MASK) : MS_INVALID_ID;
        dirty |= msEvalVtCandReuse<kCompactV>(v, myP, reordVertAdj8, sA, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        uint32_t sB = MS_INVALID_ID;
        if (sub < 2u) {
            if (nbB < u.vertexCount) sB = __ldg(vtTop4InFlat + nbB * 4u) & MS_ID_MASK;
        } else {
            sB = (sub == 2u) ? simdN1 : simdN4;
        }
        if (sB != sA) {
            dirty |= msEvalVtCandReuse<kCompactV>(v, myP, reordVertAdj8, sB, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 3) 1-ring edge-adjacent face expansion around all 4 surviving seeds in 4 parallel steps
    const uint32_t s0 = (top.id0 != MS_INVALID_ID) ? (top.id0 & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t s1 = (top.id1 != MS_INVALID_ID) ? (top.id1 & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t s2 = (top.id2 != MS_INVALID_ID) ? (top.id2 & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t s3 = (top.id3 != MS_INVALID_ID) ? (top.id3 & MS_ID_MASK) : MS_INVALID_ID;
    dirty = false;
    if (active) {
        if (s0 < maxSlot) dirty |= msEvalVtCandReuse<kCompactV>(v, myP, reordVertAdj8, __ldg(faceAdj4Flat + s0 * 4u + sub), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        if (s1 < maxSlot) dirty |= msEvalVtCandReuse<kCompactV>(v, myP, reordVertAdj8, __ldg(faceAdj4Flat + s1 * 4u + sub), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        if (s2 < maxSlot) dirty |= msEvalVtCandReuse<kCompactV>(v, myP, reordVertAdj8, __ldg(faceAdj4Flat + s2 * 4u + sub), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        if (s3 < maxSlot) dirty |= msEvalVtCandReuse<kCompactV>(v, myP, reordVertAdj8, __ldg(faceAdj4Flat + s3 * 4u + sub), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    uint32_t outF = MS_INVALID_ID;
    uint32_t origV = MS_INVALID_ID;
    if (active) {
        top.promoteDiverseTop2();
        const uint32_t packed = top.slotPacked(sub);
        vtTop4OutFlat[v * 4u + sub] = packed;
        if (packed != MS_INVALID_ID) {
            const uint32_t sl = packed & MS_ID_MASK;
            if (sl < maxSlot) {
                const uint32_t f = __ldg(&meshletFaceReordVerts[sl].w);
                if (f < u.faceCount) {
                    outF = f;
                    origV = __ldg(reordToOrigV + v);
                }
            }
        }
    }
    const uint32_t emitCnt = (outF != MS_INVALID_ID) ? 1u : 0u;
    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 0, dst);
    if (emitCnt != 0u && dst < u.maxVtPairs) {
        vtPairV[dst] = origV;
        vtPairF[dst] = outF;
    }
}

// ============================================================================
// Kernel 5: 1-Warp-Per-Long-Edge Direct Whole-Edge Discovery (Epoch 3)
// Dispatched ONLY when longEdgeCount > 0 (0 blocks on fine scenes).
// Feeds eeLongCand/eeLongCnt into Epoch 4's ms_query_ee -> zero duplicate pairs.
// ============================================================================
__device__ __forceinline__ void msPushLongCand(
    uint32_t* __restrict__ eeLongCand, uint32_t* __restrict__ eeLongCnt, uint32_t reDst, uint32_t cand
) {
    if (eeLongCnt[reDst] >= 4u) return;
    const uint32_t slot = atomicAdd(eeLongCnt + reDst, 1u);
    if (slot < 4u) eeLongCand[reDst * 4u + slot] = cand;
}

__global__ __launch_bounds__(128, 8)
void ms_query_ee_long_kernel(
    MeshletCudaParams u,
    const float4* __restrict__ pos4,
    const uint32_t* __restrict__ longEdgeIds,
    const uint4* __restrict__ reordEdgeInfo,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletReordVerts,
    const uint32_t* __restrict__ meshletFacesLocal,
    const uint4* __restrict__ meshletFaceReordEdges,
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletSlab32* __restrict__ meshletSlabs32,
    const MeshletBox32* __restrict__ superBoxes,
    uint32_t* __restrict__ eeLongCand,
    uint32_t* __restrict__ eeLongCnt,
    const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t sgId = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t longIdx = blockIdx.x * MS_LONG_WARPS_PER_TG + sgId;
    if (longIdx >= u.longEdgeCount) return;

    const uint32_t myRe = __ldg(longEdgeIds + longIdx);
    const uint4 info = __ldg(reordEdgeInfo + myRe);
    const uint32_t u0 = info.x, u1 = info.y, myOrigE = info.z;
    const float4 a04 = __ldg(pos4 + u0), a14 = __ldg(pos4 + u1);
    const float3 a0 = make_float3(a04.x, a04.y, a04.z);
    const float3 a1 = make_float3(a14.x, a14.y, a14.z);
    const float3 d1 = f3_sub(a1, a0);
    const float aLenSq = f3_dot(d1, d1);
    const float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
    const float3 eLo = f3_min(a0, a1), eHi = f3_max(a0, a1);

    const float r2 = u.queryRadiusSq;
    const float rPad = sqrtf(r2) * 1.005f + 1.0e-4f;
    const __half r2H = __float2half_ru(r2 * 1.005f + 1.0e-6f);
    const Half3 eLoH = msRoundDownHalf3(eLo), eHiH = msRoundUpHalf3(eHi);

    MsTop4 top = msTop4Empty(r2);

    __shared__ float    sX[MS_LONG_WARPS_PER_TG][MS_MAX_VERTS];
    __shared__ float    sY[MS_LONG_WARPS_PER_TG][MS_MAX_VERTS];
    __shared__ float    sZ[MS_LONG_WARPS_PER_TG][MS_MAX_VERTS];
    __shared__ uint32_t sRv[MS_LONG_WARPS_PER_TG][MS_MAX_VERTS];

    const uint32_t numBox32 = (u.meshletCount + 31u) >> 5u;
    const uint32_t numSuper = (numBox32 + 31u) >> 5u;
    for (uint32_t sb = 0u; sb < numSuper; ++sb) {
        const uint32_t boxIdx = (sb << 5u) + lane;
        bool sbHit = false;
        if (boxIdx < numBox32) {
            const __half d2s = msHalfGapSq3(
                superBoxes[sb].minX[lane], superBoxes[sb].minY[lane], superBoxes[sb].minZ[lane],
                superBoxes[sb].maxX[lane], superBoxes[sb].maxY[lane], superBoxes[sb].maxZ[lane],
                eLoH, eHiH
            );
            sbHit = __hle(d2s, r2H);
        }
        uint32_t sbMask = __ballot_sync(0xFFFFFFFFu, sbHit);

        while (sbMask != 0u) {
            const uint32_t blk = (sb << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(sbMask)) - 1);
            sbMask &= (sbMask - 1u);
            const uint32_t m = (blk << 5u) + lane;

            bool hit = false;
            if (m < u.meshletCount) {
                const Half3 mLoH = { meshletBoxes32[blk].minX[lane], meshletBoxes32[blk].minY[lane], meshletBoxes32[blk].minZ[lane] };
                const Half3 mHiH = { meshletBoxes32[blk].maxX[lane], meshletBoxes32[blk].maxY[lane], meshletBoxes32[blk].maxZ[lane] };
                const __half d2m = msHalfGapSq3(mLoH.x, mLoH.y, mLoH.z, mHiH.x, mHiH.y, mHiH.z, eLoH, eHiH);
                hit = __hle(d2m, r2H);
                if (hit) hit = msSlabSegHitSq(meshletSlabs32, blk, lane, a0, a1, r2);
                if (hit) hit = msSegExpandedBoxHit(a0, d1, mLoH, mHiH, rPad);
            }
            uint32_t hm = __ballot_sync(0xFFFFFFFFu, hit);
            while (hm != 0u) {
                const uint32_t sl = static_cast<uint32_t>(__ffs(static_cast<int>(hm)) - 1);
                hm &= (hm - 1u);
                const uint32_t cm = (blk << 5u) + sl;
                const uint32_t vBase = cm * MS_MAX_VERTS;
                const uint32_t rvLoad = __ldg(meshletReordVerts + vBase + lane);
                const float4 pLoad = __ldg(pos4 + rvLoad);
                sRv[sgId][lane] = rvLoad;
                sX[sgId][lane] = pLoad.x; sY[sgId][lane] = pLoad.y; sZ[sgId][lane] = pLoad.z;
                __syncwarp();

                const uint32_t fCnt = __ldg(meshletFaceCount + cm);
                if (lane < fCnt) {
                    const uint32_t slot = cm * MS_MAX_FACES + lane;
                    const uint32_t fp = __ldg(meshletFacesLocal + slot);
                    const uint32_t uniqMask = fp >> 24u;
                    if (uniqMask != 0u) {
                        const uint32_t l0 = fp & 31u, l1 = (fp >> 8u) & 31u, l2 = (fp >> 16u) & 31u;
                        const uint4 fe = __ldg(meshletFaceReordEdges + slot);
                        #pragma unroll 1
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            if ((uniqMask & (1u << k)) == 0u) continue;
                            const uint32_t reB = (k == 0u) ? fe.x : ((k == 1u) ? fe.y : fe.z);
                            if (reB == MS_INVALID_ID || reB == myRe) continue;
                            const uint32_t la = (k == 0u) ? l0 : ((k == 1u) ? l1 : l2);
                            const uint32_t lb = (k == 0u) ? l1 : ((k == 1u) ? l2 : l0);
                            const uint32_t ra = sRv[sgId][la], rb = sRv[sgId][lb];
                            if (ra == u0 || ra == u1 || rb == u0 || rb == u1) continue;
                            const float3 b0 = make_float3(sX[sgId][la], sY[sgId][la], sZ[sgId][la]);
                            const float3 b1 = make_float3(sX[sgId][lb], sY[sgId][lb], sZ[sgId][lb]);
                            const float3 eGap = f3_max(f3_max(f3_sub(eLo, f3_max(b0, b1)), f3_sub(f3_min(b0, b1), eHi)),
                                                       make_float3(0.0f, 0.0f, 0.0f));
                            const float gap2 = f3_dot(eGap, eGap);
                            if (gap2 >= r2) continue;
                            const uint32_t origB = __ldg(&reordEdgeInfo[reB].z);
                            if (myOrigE < origB) {
                                if (gap2 >= top.worst || msTop4Contains(top, reB)) continue;
                                const float d2 = msEdgeEdgeDistSqFast(a0, d1, aLenSq, invA, b0, f3_sub(b1, b0));
                                if (d2 < top.worst) msTop4Insert(top, reB, d2);
                            } else if (origB < myOrigE) {
                                if (eeLongCnt[reB] >= 4u) continue;
                                const float d2 = msEdgeEdgeDistSqFast(a0, d1, aLenSq, invA, b0, f3_sub(b1, b0));
                                if (d2 < r2) msPushLongCand(eeLongCand, eeLongCnt, reB, myRe);
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    // Exact 32-lane warp Top-4 merge into eeLongCand[myRe]
    if (__any_sync(0xFFFFFFFFu, top.b0 != MS_INVALID_ID || top.b1 != MS_INVALID_ID ||
                                top.b2 != MS_INVALID_ID || top.b3 != MS_INVALID_ID)) {
        for (uint32_t pick = 0u; pick < 4u; ++pick) {
            float bestD = r2;
            uint32_t bestId = MS_INVALID_ID;
            if (top.b0 != MS_INVALID_ID && top.d0 < bestD) { bestD = top.d0; bestId = top.b0; }
            if (top.b1 != MS_INVALID_ID && top.d1 < bestD) { bestD = top.d1; bestId = top.b1; }
            if (top.b2 != MS_INVALID_ID && top.d2 < bestD) { bestD = top.d2; bestId = top.b2; }
            if (top.b3 != MS_INVALID_ID && top.d3 < bestD) { bestD = top.d3; bestId = top.b3; }
            const float minD = warpMinF(bestD);
            if (minD >= r2) break;
            const uint32_t winMask = __ballot_sync(0xFFFFFFFFu, bestD == minD && bestId != MS_INVALID_ID);
            if (winMask == 0u) break;
            const int winLane = __ffs(static_cast<int>(winMask)) - 1;
            const uint32_t winId = __shfl_sync(0xFFFFFFFFu, bestId, winLane);
            if (lane == 0u) msPushLongCand(eeLongCand, eeLongCnt, myRe, winId);
            if (top.b0 == winId) { top.b0 = MS_INVALID_ID; top.d0 = r2; }
            if (top.b1 == winId) { top.b1 = MS_INVALID_ID; top.d1 = r2; }
            if (top.b2 == winId) { top.b2 = MS_INVALID_ID; top.d2 = r2; }
            if (top.b3 == winId) { top.b3 = MS_INVALID_ID; top.d3 = r2; }
        }
    }
}

// ============================================================================
// Adjacent 4-Lane Cooperative EE Helpers (Reuse + Discovery)
// ============================================================================
struct QueryEdge {
    uint32_t re, origE, u0, u1;
    float3   p0, d1, loP, hiP;
    float    aLenSq, invA;
};

__device__ __forceinline__ QueryEdge msLoadQueryEdge(
    uint32_t re, uint32_t origE, uint32_t u0, uint32_t u1, const float4* __restrict__ pos4
) {
    const float4 p04 = __ldg(pos4 + u0), p14 = __ldg(pos4 + u1);
    const float3 p0 = make_float3(p04.x, p04.y, p04.z);
    const float3 p1 = make_float3(p14.x, p14.y, p14.z);
    const float3 d1 = f3_sub(p1, p0);
    const float aLenSq = f3_dot(d1, d1);
    return { re, origE, u0, u1, p0, d1, f3_min(p0, p1), f3_max(p0, p1),
             aLenSq, (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f };
}

template <bool kCompactV>
__device__ __forceinline__ bool msEvalEeCand(
    const QueryEdge& qe, uint32_t oe, uint32_t edgeCount, uint32_t vertexCount,
    float revGateSq, uint32_t revSlot, bool doRevScatter,
    const uint4* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const void* __restrict__ reordVertAdj8, uint32_t* __restrict__ eeRevOut,
    MsSortedTop4& top
) {
    if (oe >= edgeCount || oe == qe.re || top.containsRaw(oe)) return false;
    const uint4 oInfo = __ldg(reordEdgeInfo + oe);
    const uint32_t origO = oInfo.z, v0 = oInfo.x, v1 = oInfo.y;
    if (v0 >= vertexCount || v1 >= vertexCount) return false;
    if (qe.u0 == v0 || qe.u0 == v1 || qe.u1 == v0 || qe.u1 == v1) return false;

    const bool isHi = (origO > qe.origE);
    if (!isHi && !doRevScatter) return false;

    const float4 q04 = __ldg(pos4 + v0), q14 = __ldg(pos4 + v1);
    const float3 q0 = make_float3(q04.x, q04.y, q04.z);
    const float3 q1 = make_float3(q14.x, q14.y, q14.z);
    const float3 gap = f3_max(f3_max(f3_sub(qe.loP, f3_max(q0, q1)), f3_sub(f3_min(q0, q1), qe.hiP)),
                              make_float3(0.0f, 0.0f, 0.0f));
    const float gap2 = f3_dot(gap, gap);
    if (!isHi) {
        if (gap2 < revGateSq) {
            eeRevOut[oe * 4u + (revSlot & 3u)] = qe.re;
        }
        return false;
    }
    if (gap2 >= top.d3) return false;

    const float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
    if (dist2 >= top.d3) return false;

    const bool isLoc = msVertAdjContainsPair<kCompactV>(reordVertAdj8, qe.u0, v0, v1)
                    || msVertAdjContainsPair<kCompactV>(reordVertAdj8, qe.u1, v0, v1);
    if (isLoc && dist2 >= MS_CREASE_R2) return false;
    return top.insert(oe | (isLoc ? MS_LOCAL_BIT : 0u), dist2);
}

__device__ __forceinline__ uint32_t msPickSecondNonLocal(uint4 rawVt, uint32_t maxSlot) {
    if (rawVt.y != MS_INVALID_ID && (rawVt.y & MS_LOCAL_BIT) == 0u && (rawVt.y & MS_ID_MASK) < maxSlot) return rawVt.y & MS_ID_MASK;
    if (rawVt.z != MS_INVALID_ID && (rawVt.z & MS_LOCAL_BIT) == 0u && (rawVt.z & MS_ID_MASK) < maxSlot) return rawVt.z & MS_ID_MASK;
    if (rawVt.w != MS_INVALID_ID && (rawVt.w & MS_LOCAL_BIT) == 0u && (rawVt.w & MS_ID_MASK) < maxSlot) return rawVt.w & MS_ID_MASK;
    return (rawVt.y != MS_INVALID_ID) ? (rawVt.y & MS_ID_MASK) : MS_INVALID_ID;
}

template <bool kCompactE, bool kCompactV>
__device__ __forceinline__ void msExpandQuadWings(
    bool active, bool fourWings, uint32_t sub, uint32_t stepIdx,
    const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    float revGateSq, uint32_t revSlot, float r2,
    const void* __restrict__ reordEdgeAdj8, const uint4* __restrict__ reordEdgeInfo,
    const float4* __restrict__ pos4, const void* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ eeRevOut, MsSortedTop4& top
) {
    uint32_t p0 = MS_INVALID_ID, p1 = MS_INVALID_ID, p2 = MS_INVALID_ID, p3 = MS_INVALID_ID;
    if (active) {
        if (!fourWings) {
            const uint32_t rot = stepIdx % 3u;
            const uint4 rawPids = make_uint4(top.id0, top.id1, top.id2, top.id3);
            const uint4 pids = make_uint4(
                (top.id0 != MS_INVALID_ID) ? (top.id0 & MS_ID_MASK) : MS_INVALID_ID,
                (top.id1 != MS_INVALID_ID) ? (top.id1 & MS_ID_MASK) : MS_INVALID_ID,
                (top.id2 != MS_INVALID_ID) ? (top.id2 & MS_ID_MASK) : MS_INVALID_ID,
                (top.id3 != MS_INVALID_ID) ? (top.id3 & MS_ID_MASK) : MS_INVALID_ID
            );
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t rk = msLane4(rawPids, k);
                if (rk != MS_INVALID_ID && (rk & MS_LOCAL_BIT) == 0u) {
                    const uint32_t id = rk & MS_ID_MASK;
                    if (id < edgeCount) {
                        if (p0 == MS_INVALID_ID) p0 = id;
                        else if (p1 == MS_INVALID_ID || ((k + rot) & 1u) == 0u) p1 = id;
                    }
                }
            }
            if (p0 == MS_INVALID_ID) p0 = pids.x;
            if (p1 == MS_INVALID_ID || p1 == p0) {
                uint32_t alt = msLane4(pids, 1u + rot);
                if (alt >= edgeCount || alt == p0) alt = pids.y;
                p1 = alt;
            }
            if (p1 == p0) p1 = MS_INVALID_ID;
        } else {
            p0 = (top.id0 != MS_INVALID_ID) ? (top.id0 & MS_ID_MASK) : MS_INVALID_ID;
            p1 = (top.id1 != MS_INVALID_ID) ? (top.id1 & MS_ID_MASK) : MS_INVALID_ID;
            p2 = (top.id2 != MS_INVALID_ID) ? (top.id2 & MS_ID_MASK) : MS_INVALID_ID;
            p3 = (top.id3 != MS_INVALID_ID) ? (top.id3 & MS_ID_MASK) : MS_INVALID_ID;
        }
    }

    const uint32_t hiBase = 4u + ((stepIdx & 1u) << 1u);
    bool dirty = false;
    if (active) {
        if (p0 < edgeCount) {
            dirty |= msEvalEeCand<kCompactV>(qe, msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, p0, sub),
                                             edgeCount, vertexCount, revGateSq, revSlot + sub, true,
                                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        if (p1 < edgeCount) {
            dirty |= msEvalEeCand<kCompactV>(qe, msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, p1, sub),
                                             edgeCount, vertexCount, revGateSq, revSlot + 1u + sub, true,
                                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        // Pack p0's 2 rotating hi-slots (sub 0,1) + p1's 2 rotating hi-slots (sub 2,3) into 1 full 4-lane step
        const uint32_t pidA = (sub < 2u) ? p0 : p1;
        if (pidA < edgeCount) {
            const uint32_t ne = msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, pidA, hiBase + (sub & 1u));
            dirty |= msEvalEeCand<kCompactV>(qe, ne, edgeCount, vertexCount, revGateSq,
                                             revSlot + 2u + (sub & 1u) + (sub >> 1u), true,
                                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        if (fourWings) {
            if (p2 < edgeCount) {
                dirty |= msEvalEeCand<kCompactV>(qe, msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, p2, sub),
                                                 edgeCount, vertexCount, revGateSq, revSlot + 2u + sub, true,
                                                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
            if (p3 < edgeCount) {
                dirty |= msEvalEeCand<kCompactV>(qe, msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, p3, sub),
                                                 edgeCount, vertexCount, revGateSq, revSlot + 3u + sub, true,
                                                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
            const uint32_t pidB = (sub < 2u) ? p2 : p3;
            if (pidB < edgeCount) {
                const uint32_t ne = msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, pidB, hiBase + (sub & 1u));
                dirty |= msEvalEeCand<kCompactV>(qe, ne, edgeCount, vertexCount, revGateSq,
                                                 revSlot + (sub & 1u) + (sub >> 1u), true,
                                                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);
}

// ============================================================================
// Kernel 6: Adjacent 4-Lane Cooperative Bilateral Reuse EE (clean steps)
// ============================================================================
template <bool kCompactE, bool kCompactV>
__global__ __launch_bounds__(128, 8)
void ms_reuse_ee_kernel(
    MeshletCudaParams u,
    const float4* __restrict__ pos4,
    const uint4* __restrict__ reordEdgeInfo,
    const uint4* __restrict__ vtTop4Slot,
    const uint4* __restrict__ meshletFaceReordEdges4,
    const void* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint32_t* __restrict__ eeTop4InFlat,
    uint32_t* __restrict__ eeTop4OutFlat,
    uint32_t* __restrict__ eeRevInFlat,
    const void* __restrict__ reordEdgeAdj8,
    uint32_t* __restrict__ doDiscFlag,
    uint32_t* __restrict__ eeRevOut
) {
    if (doDiscFlag[u.flagSlot] != 0u) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0u) doDiscFlag[2u + (u.flagSlot ^ 1u)] = 1u;
    const uint32_t readRev = doDiscFlag[2u + u.flagSlot];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t re = tid >> 2u;
    const bool inBounds = (re < u.edgeCount);

    const uint32_t myOwnRaw = inBounds ? __ldg(eeTop4InFlat + re * 4u + sub) : MS_INVALID_ID;
    const uint32_t own0Raw = __shfl_sync(0xFFFFFFFFu, myOwnRaw, quadShift);
    const uint32_t own0 = (own0Raw != MS_INVALID_ID) ? (own0Raw & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0, 4);

    uint32_t u0 = MS_INVALID_ID, u1 = MS_INVALID_ID, origE = 0u, isLong = 0u;
    bool validEdge = false;
    if (inBounds) {
        const uint4 eInfo = __ldg(reordEdgeInfo + re);
        u0 = eInfo.x; u1 = eInfo.y; origE = eInfo.z; isLong = eInfo.w;
        validEdge = (u0 < u.vertexCount && u1 < u.vertexCount);
    }

    uint32_t myRev = MS_INVALID_ID;
    if (validEdge && readRev != 0u) {
        myRev = eeRevInFlat[re * 4u + sub];
    }
    const bool hasRev = msQuadBallot(myRev != MS_INVALID_ID, quadShift) != 0u;
    if (validEdge && hasRev) {
        eeRevInFlat[re * 4u + sub] = MS_INVALID_ID;
    }

    const uint32_t maxSlot = u.meshletCount * MS_MAX_FACES;
    uint32_t vt0x = MS_INVALID_ID, vt1x = MS_INVALID_ID;
    if (validEdge) {
        vt0x = __ldg(&vtTop4Slot[u0].x) & MS_ID_MASK;
        vt1x = __ldg(&vtTop4Slot[u1].x) & MS_ID_MASK;
    }

    const bool active = validEdge && !(own0Raw == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount &&
                                       vt0x >= maxSlot && vt1x >= maxSlot);
    if (inBounds && !active) {
        eeTop4OutFlat[re * 4u + sub] = MS_INVALID_ID;
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float r2 = u.queryRadiusSq;
    const float revGateSq = r2 * MS_EE_REVGATE_SCALE_SQ;
    const uint32_t revSlot = ((re * 2654435761u) + u.stepIdx) & 3u;
    MsSortedTop4 top;
    top.init(r2);

    QueryEdge qe{};
    if (active) {
        qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
    }

    // 1) Own previous Top-4 (4-lane parallel)
    bool dirty = false;
    if (active && myOwnRaw != MS_INVALID_ID) {
        const uint32_t oe = myOwnRaw & MS_ID_MASK;
        if (oe < u.edgeCount && oe != re) {
            const float thresh = ((myOwnRaw & MS_LOCAL_BIT) != 0u) ? fminf(top.d3, MS_CREASE_R2) : top.d3;
            const uint4 oInfo = __ldg(reordEdgeInfo + oe);
            if (oInfo.x < u.vertexCount && oInfo.y < u.vertexCount) {
                const float4 q04 = __ldg(pos4 + oInfo.x), q14 = __ldg(pos4 + oInfo.y);
                const float3 q0 = make_float3(q04.x, q04.y, q04.z);
                const float3 q1 = make_float3(q14.x, q14.y, q14.z);
                const float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
                if (dist2 < thresh) dirty = top.insert(myOwnRaw, dist2);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 2) Reverse mailbox (4-lane parallel)
    dirty = false;
    if (active && hasRev && myRev != MS_INVALID_ID) {
        dirty = msEvalEeCand<kCompactV>(qe, myRev, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                        reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 3) Current-step top-2 non-local VT faces per endpoint (1 face/lane x 3 edges = 3 parallel steps)
    dirty = false;
    if (active) {
        uint32_t fSlot = MS_INVALID_ID;
        if (sub == 0u) {
            fSlot = vt0x;
        } else if (sub == 1u) {
            if (vt0x < maxSlot) {
                const uint32_t y0 = msPickSecondNonLocal(__ldg(vtTop4Slot + u0), maxSlot);
                if (y0 < maxSlot && y0 != vt0x) fSlot = y0;
            }
        } else if (sub == 2u) {
            if (vt1x < maxSlot && vt1x != vt0x) fSlot = vt1x;
        } else {
            if (vt1x < maxSlot) {
                const uint32_t y1 = msPickSecondNonLocal(__ldg(vtTop4Slot + u1), maxSlot);
                if (y1 < maxSlot && y1 != vt1x && y1 != vt0x) fSlot = y1;
            }
        }
        if (fSlot < maxSlot) {
            const uint4 fe = __ldg(meshletFaceReordEdges4 + fSlot);
            const uint32_t rs = revSlot + ((sub >> 1u) + (sub & 1u));
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                dirty |= msEvalEeCand<kCompactV>(qe, msLane4(fe, k), u.edgeCount, u.vertexCount,
                                                 revGateSq, rs + k, true,
                                                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 4) Topological self-neighbor propagation: 4 primary + 1 rotating extra x 2 slots (3 parallel steps)
    dirty = false;
    if (active) {
        const uint32_t secSlot = 1u + (u.stepIdx % 3u);
        const bool isSec = (sub & 1u) != 0u;
        const uint32_t nbrPair = sub >> 1u;
        // Round 0: adj[0], adj[1] (with rev scatter on primary slot)
        {
            const uint32_t ne = msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, re, nbrPair);
            if (ne < u.edgeCount) {
                const uint32_t s0 = __ldg(eeTop4InFlat + ne * 4u);
                if (s0 != MS_INVALID_ID) {
                    uint32_t cand = s0 & MS_ID_MASK;
                    bool scat = true;
                    if (isSec) {
                        uint32_t rs = __ldg(eeTop4InFlat + ne * 4u + secSlot);
                        if (rs == MS_INVALID_ID) rs = __ldg(eeTop4InFlat + ne * 4u + 1u);
                        cand = (rs != MS_INVALID_ID) ? (rs & MS_ID_MASK) : MS_INVALID_ID;
                        scat = false;
                    }
                    dirty |= msEvalEeCand<kCompactV>(qe, cand, u.edgeCount, u.vertexCount,
                                                     revGateSq, revSlot + nbrPair, scat,
                                                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                }
            }
        }
        // Round 1: adj[2], adj[3]
        {
            const uint32_t ne = msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, re, 2u + nbrPair);
            if (ne < u.edgeCount) {
                const uint32_t s0 = __ldg(eeTop4InFlat + ne * 4u);
                if (s0 != MS_INVALID_ID) {
                    uint32_t cand = s0 & MS_ID_MASK;
                    if (isSec) {
                        uint32_t rs = __ldg(eeTop4InFlat + ne * 4u + secSlot);
                        if (rs == MS_INVALID_ID) rs = __ldg(eeTop4InFlat + ne * 4u + 1u);
                        cand = (rs != MS_INVALID_ID) ? (rs & MS_ID_MASK) : MS_INVALID_ID;
                    }
                    dirty |= msEvalEeCand<kCompactV>(qe, cand, u.edgeCount, u.vertexCount,
                                                     0.0f, 0u, false,
                                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
            }
        }
        // Round 2: rotating adj[4 + (stepIdx & 1)] on lanes 0,1 + simdN1 on lane 2
        if (sub < 2u) {
            const uint32_t ne = msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, re, 4u + (u.stepIdx & 1u));
            if (ne < u.edgeCount) {
                const uint32_t s0 = __ldg(eeTop4InFlat + ne * 4u);
                if (s0 != MS_INVALID_ID) {
                    uint32_t cand = s0 & MS_ID_MASK;
                    if (isSec) {
                        uint32_t rs = __ldg(eeTop4InFlat + ne * 4u + secSlot);
                        if (rs == MS_INVALID_ID) rs = __ldg(eeTop4InFlat + ne * 4u + 1u);
                        cand = (rs != MS_INVALID_ID) ? (rs & MS_ID_MASK) : MS_INVALID_ID;
                    }
                    dirty |= msEvalEeCand<kCompactV>(qe, cand, u.edgeCount, u.vertexCount,
                                                     0.0f, 0u, false,
                                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
            }
        } else if (sub == 2u && simdN1 < u.edgeCount) {
            dirty |= msEvalEeCand<kCompactV>(qe, simdN1, u.edgeCount, u.vertexCount,
                                             0.0f, 0u, false,
                                             reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 5) Wing expansion gated by isLong || top.d0 < 0.72 * r2
    const bool doWings = active && (isLong != 0u || top.d0 < 0.72f * r2);
    if (__any_sync(0xFFFFFFFFu, doWings)) {
        msExpandQuadWings<kCompactE, kCompactV>(
            doWings, isLong != 0u, sub, u.stepIdx, qe, u.edgeCount, u.vertexCount,
            revGateSq, revSlot, r2, reordEdgeAdj8, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top
        );
    }

    uint32_t outB = MS_INVALID_ID;
    if (active) {
        top.promoteDiverseTop2();
        const uint32_t packed = top.slotPacked(sub);
        eeTop4OutFlat[re * 4u + sub] = packed;
        if (packed != MS_INVALID_ID) {
            const uint32_t o = __ldg(&reordEdgeInfo[packed & MS_ID_MASK].z);
            if (o > origE) outB = o;
        }
    }
    const uint32_t emitCnt = (outB != MS_INVALID_ID) ? 1u : 0u;
    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 1, dst);
    if (emitCnt != 0u && dst < u.maxEePairs) {
        eePair0[dst] = origE;
        eePair1[dst] = outB;
    }
}

// ============================================================================
// Kernel 7: Adjacent 4-Lane Cooperative Discovery EE (Epoch 4)
// ============================================================================
template <bool kCompactE, bool kCompactV>
__global__ __launch_bounds__(128, 8)
void ms_query_ee_kernel(
    MeshletCudaParams u,
    const float4* __restrict__ pos4,
    const uint4* __restrict__ reordEdgeInfo,
    const uint32_t* __restrict__ vtTop4SlotFlat,
    const uint4* __restrict__ meshletFaceReordEdges4,
    const void* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint32_t* __restrict__ eeTop4InFlat,
    uint32_t* __restrict__ eeTop4OutFlat,
    uint32_t* __restrict__ eeRevInFlat,
    uint32_t* __restrict__ eeRevOut,
    const void* __restrict__ reordEdgeAdj8,
    const uint32_t* __restrict__ reordEdgeHop4Flat,
    const uint32_t* __restrict__ eeLongCand,
    uint32_t* __restrict__ eeLongCnt,
    uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0u) doDiscFlag[2u + (u.flagSlot ^ 1u)] = 1u;
    const uint32_t readRev = doDiscFlag[2u + u.flagSlot];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t re = tid >> 2u;
    const bool inBounds = (re < u.edgeCount);

    uint32_t u0 = MS_INVALID_ID, u1 = MS_INVALID_ID, origE = 0u, isLong = 0u;
    uint32_t longCnt = 0u;
    bool validEdge = false;
    if (inBounds) {
        const uint4 eInfo = __ldg(reordEdgeInfo + re);
        u0 = eInfo.x; u1 = eInfo.y; origE = eInfo.z; isLong = eInfo.w;
        if (u.longEdgeCount > 0u) {
            longCnt = min(4u, eeLongCnt[re]);
            if (longCnt > 0u && sub == 0u) eeLongCnt[re] = 0u;
        }
        validEdge = (u0 < u.vertexCount && u1 < u.vertexCount);
    }

    const uint32_t maxSlot = u.meshletCount * MS_MAX_FACES;
    uint32_t myVt0 = MS_INVALID_ID, myVt1 = MS_INVALID_ID, myOwnRaw = MS_INVALID_ID, myRev = MS_INVALID_ID;
    if (validEdge) {
        myVt0 = __ldg(vtTop4SlotFlat + u0 * 4u + sub) & MS_ID_MASK;
        myVt1 = __ldg(vtTop4SlotFlat + u1 * 4u + sub) & MS_ID_MASK;
        myOwnRaw = __ldg(eeTop4InFlat + re * 4u + sub);
        if (readRev != 0u) myRev = eeRevInFlat[re * 4u + sub];
    }
    const bool hasRev = msQuadBallot(myRev != MS_INVALID_ID, quadShift) != 0u;
    if (validEdge && hasRev) {
        eeRevInFlat[re * 4u + sub] = MS_INVALID_ID;
    }

    const uint32_t vt0x = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift);
    const uint32_t vt1x = __shfl_sync(0xFFFFFFFFu, myVt1, quadShift);
    const uint32_t own0Raw = __shfl_sync(0xFFFFFFFFu, myOwnRaw, quadShift);

    const bool active = validEdge && !(longCnt == 0u && vt0x >= maxSlot && vt1x >= maxSlot &&
                                       own0Raw == MS_INVALID_ID && !hasRev);
    if (inBounds && !active) {
        eeTop4OutFlat[re * 4u + sub] = MS_INVALID_ID;
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float r2 = u.queryRadiusSq;
    const float revGateSq = r2 * MS_EE_REVGATE_SCALE_SQ;
    const uint32_t revSlot = ((re * 2654435761u) + u.stepIdx) & 3u;
    MsSortedTop4 top;
    top.init(r2);

    QueryEdge qe{};
    if (active) {
        qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
    }

    // 1) Long-edge candidates + own + rev (up to 3 parallel steps)
    bool dirty = false;
    if (active && sub < longCnt) {
        dirty |= msEvalEeCand<kCompactV>(qe, eeLongCand[re * 4u + sub], u.edgeCount, u.vertexCount,
                                         0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
    }
    if (active && myOwnRaw != MS_INVALID_ID) {
        const uint32_t oe = myOwnRaw & MS_ID_MASK;
        if (oe < u.edgeCount && oe != re && !top.containsRaw(oe)) {
            const float thresh = ((myOwnRaw & MS_LOCAL_BIT) != 0u) ? fminf(top.d3, MS_CREASE_R2) : top.d3;
            const uint4 oInfo = __ldg(reordEdgeInfo + oe);
            if (oInfo.x < u.vertexCount && oInfo.y < u.vertexCount) {
                const float4 q04 = __ldg(pos4 + oInfo.x), q14 = __ldg(pos4 + oInfo.y);
                const float3 q0 = make_float3(q04.x, q04.y, q04.z);
                const float3 q1 = make_float3(q14.x, q14.y, q14.z);
                const float dist2 = msEdgeEdgeDistSqFast(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
                if (dist2 < thresh) dirty |= top.insert(myOwnRaw, dist2);
            }
        }
    }
    if (active && hasRev && myRev != MS_INVALID_ID) {
        dirty |= msEvalEeCand<kCompactV>(qe, myRev, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 2) All 4 VT faces from u0 and u1 (deduped via quad shuffles) with bilateral reverse scatter
    const uint32_t v0_0 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 0u);
    const uint32_t v0_1 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 1u);
    const uint32_t v0_2 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 2u);
    const uint32_t v0_3 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 3u);
    dirty = false;
    if (active) {
        if (myVt0 < maxSlot) {
            const uint4 fe4 = __ldg(meshletFaceReordEdges4 + myVt0);
            const uint32_t rs = revSlot + sub;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                dirty |= msEvalEeCand<kCompactV>(qe, msLane4(fe4, k), u.edgeCount, u.vertexCount,
                                                 revGateSq, rs + k, true,
                                                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
        if (myVt1 < maxSlot && myVt1 != v0_0 && myVt1 != v0_1 && myVt1 != v0_2 && myVt1 != v0_3) {
            const uint4 fe4 = __ldg(meshletFaceReordEdges4 + myVt1);
            const uint32_t rs = revSlot + ((1u + sub) & 3u);
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                dirty |= msEvalEeCand<kCompactV>(qe, msLane4(fe4, k), u.edgeCount, u.vertexCount,
                                                 revGateSq, rs + k, true,
                                                 reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 3) Topological crease/2-ring fallback + warm self-neighbor seeds (up to 3 parallel steps)
    dirty = false;
    if (active) {
        const uint32_t hop = __ldg(reordEdgeHop4Flat + re * 4u + sub);
        if (hop < u.edgeCount) {
            dirty |= msEvalEeCand<kCompactV>(qe, hop, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                             reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
        }
        if (u.stepIdx != 0u) {
            const uint32_t ne = msLoadEdgeAdjAt<kCompactE>(reordEdgeAdj8, re, sub);
            if (ne < u.edgeCount) {
                const uint32_t s0 = __ldg(eeTop4InFlat + ne * 4u);
                if (s0 != MS_INVALID_ID) {
                    dirty |= msEvalEeCand<kCompactV>(qe, s0 & MS_ID_MASK, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    const uint32_t s1 = __ldg(eeTop4InFlat + ne * 4u + 1u);
                    if (s1 != MS_INVALID_ID) {
                        dirty |= msEvalEeCand<kCompactV>(qe, s1 & MS_ID_MASK, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) msMergeQuadTop4(top, r2);

    // 4) Opposite-edge wing expansion (2 or 4 wings x 6 neighbors in 3 or 6 parallel steps)
    const bool fourWings = (isLong != 0u) || (top.id0 != MS_INVALID_ID && top.d3 > 0.25f * r2);
    msExpandQuadWings<kCompactE, kCompactV>(
        active, fourWings, sub, u.stepIdx, qe, u.edgeCount, u.vertexCount,
        revGateSq, revSlot, r2, reordEdgeAdj8, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top
    );

    uint32_t outB = MS_INVALID_ID;
    if (active) {
        top.promoteDiverseTop2();
        const uint32_t packed = top.slotPacked(sub);
        eeTop4OutFlat[re * 4u + sub] = packed;
        if (packed != MS_INVALID_ID) {
            const uint32_t o = __ldg(&reordEdgeInfo[packed & MS_ID_MASK].z);
            if (o > origE) outB = o;
        }
    }
    const uint32_t emitCnt = (outB != MS_INVALID_ID) ? 1u : 0u;
    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 1, dst);
    if (emitCnt != 0u && dst < u.maxEePairs) {
        eePair0[dst] = origE;
        eePair1[dst] = outB;
    }
}

// ============================================================================
// Host Geometry & Meshlet Construction Helpers
// ============================================================================
inline float vec3DistSq(const Vec3f& a, const Vec3f& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

inline float vec3Len(const Vec3f& a) {
    return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

inline float hostSegDistSq(const Vec3f& p1, const Vec3f& q1, const Vec3f& p2, const Vec3f& q2) {
    const Vec3f d1 = { q1.x - p1.x, q1.y - p1.y, q1.z - p1.z };
    const Vec3f d2 = { q2.x - p2.x, q2.y - p2.y, q2.z - p2.z };
    const Vec3f r  = { p1.x - p2.x, p1.y - p2.y, p1.z - p2.z };
    const float a = d1.x * d1.x + d1.y * d1.y + d1.z * d1.z;
    const float e = d2.x * d2.x + d2.y * d2.y + d2.z * d2.z;
    const float invA = (a > 1.0e-12f) ? (1.0f / a) : 0.0f;
    const float invE = (e > 1.0e-12f) ? (1.0f / e) : 0.0f;
    const float f = d2.x * r.x + d2.y * r.y + d2.z * r.z;
    const float c = d1.x * r.x + d1.y * r.y + d1.z * r.z;
    const float b = d1.x * d2.x + d1.y * d2.y + d1.z * d2.z;
    const float denom = a * e - b * b;
    auto clamp01Host = [](float x) { return std::min(1.0f, std::max(0.0f, x)); };
    float s = (denom > 1.0e-12f * a * e) ? clamp01Host((b * f - c * e) / denom) : 0.0f;
    float t = (b * s + f) * invE;
    if (t <= 0.0f)      { t = 0.0f; s = clamp01Host(-c * invA); }
    else if (t >= 1.0f) { t = 1.0f; s = clamp01Host((b - c) * invA); }
    const float dx = (p1.x + d1.x * s) - (p2.x + d2.x * t);
    const float dy = (p1.y + d1.y * s) - (p2.y + d2.y * t);
    const float dz = (p1.z + d1.z * s) - (p2.z + d2.z * t);
    return dx * dx + dy * dy + dz * dz;
}

inline uint32_t msExpandBits(uint32_t v) {
    uint32_t x = v & 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u))  & 0x0300F00Fu;
    x = (x | (x << 4u))  & 0x030C30C3u;
    x = (x | (x << 2u))  & 0x09249249u;
    return x;
}

inline uint32_t msMorton3D(float x, float y, float z) {
    const uint32_t xx = static_cast<uint32_t>(std::min(std::max(x * 1023.0f, 0.0f), 1023.0f));
    const uint32_t yy = static_cast<uint32_t>(std::min(std::max(y * 1023.0f, 0.0f), 1023.0f));
    const uint32_t zz = static_cast<uint32_t>(std::min(std::max(z * 1023.0f, 0.0f), 1023.0f));
    return (msExpandBits(xx) << 2u) | (msExpandBits(yy) << 1u) | msExpandBits(zz);
}

inline int msBvh8Levels(size_t count) {
    size_t cur = std::max<size_t>(1, (count + 7) / 8);
    int lvl = 0;
    while (true) {
        ++lvl;
        if (cur == 1 || lvl >= 8) return lvl;
        cur = (cur + 7) / 8;
    }
}

inline void msPushUnique4(uint4& out, int& cnt, uint32_t val) {
    if (cnt >= 4) return;
    uint32_t arr[4] = { out.x, out.y, out.z, out.w };
    for (int j = 0; j < cnt; ++j) if (arr[j] == val) return;
    arr[cnt++] = val;
    out = make_uint4(arr[0], arr[1], arr[2], arr[3]);
}

template <typename PosFn>
void msAppendClusters(
    std::vector<uint2>& spans,
    size_t baseOffset,
    size_t count,
    size_t maxSize,
    float maxDiag,
    PosFn posAt
) {
    size_t off = 0;
    while (off < count) {
        size_t cnt = 0;
        Vec3f cLo = { std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max() };
        Vec3f cHi = { -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
        while (off + cnt < count && cnt < maxSize) {
            const Vec3f p = posAt(off + cnt);
            const Vec3f nLo = { std::min(cLo.x, p.x), std::min(cLo.y, p.y), std::min(cLo.z, p.z) };
            const Vec3f nHi = { std::max(cHi.x, p.x), std::max(cHi.y, p.y), std::max(cHi.z, p.z) };
            const Vec3f diff = { nHi.x - nLo.x, nHi.y - nLo.y, nHi.z - nLo.z };
            if (maxDiag > 0.0f && cnt >= 4 && vec3Len(diff) > maxDiag) break;
            cLo = nLo; cHi = nHi;
            ++cnt;
        }
        spans.push_back(make_uint2(static_cast<uint32_t>(baseOffset + off), static_cast<uint32_t>(cnt)));
        off += cnt;
    }
}

template <typename T>
T* msUploadDevice(const std::vector<T>& host) {
    const size_t bytes = std::max<size_t>(16, host.size() * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (!host.empty()) {
        if (cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    } else {
        cudaMemset(ptr, 0, bytes);
    }
    return ptr;
}

template <typename T>
T* msAllocZeroDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, bytes) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

} // namespace

struct MeshletKnnCuda::Impl {
    float    builtRadius = 0.0f;
    float    lastRadius  = 0.0f;
    uint32_t vertexCount = 0u;
    uint32_t faceCount   = 0u;
    uint32_t edgeCount   = 0u;
    uint32_t meshletCount = 0u;
    uint32_t queryClusterCount = 0u;
    uint32_t longEdgeCount = 0u;
    bool     compactEdgeAdj = false;
    bool     compactVertAdj = false;
    uint32_t parity  = 0u;
    uint32_t stepIdx = 0u;

    // Static topology & meshlet buffers
    uint32_t*             d_reordToOrigV = nullptr;
    uint32_t*             d_meshletOrigVerts = nullptr;
    uint32_t*             d_meshletReordVerts = nullptr;
    uint32_t*             d_meshletFaceCount = nullptr;
    uint32_t*             d_meshletFacesLocal = nullptr;
    uint4*                d_meshletFaceReordVerts = nullptr;
    uint4*                d_meshletFaceReordEdges = nullptr;
    uint2*                d_clusterSpan = nullptr;
    uint32_t*             d_longEdgeIds = nullptr;
    void*                 d_reordVertAdj8 = nullptr;
    uint4*                d_faceAdj4 = nullptr;
    uint4*                d_reordEdgeInfo = nullptr;
    void*                 d_reordEdgeAdj8 = nullptr;
    uint4*                d_reordEdgeHop4 = nullptr;
    MeshletVertLocalMask* d_vertLocalMask = nullptr;

    // Per-frame & temporal ping-pong buffers
    float4*          d_pos4 = nullptr;
    float4*          d_prevPos4 = nullptr;
    MeshletTriBox4*  d_triBoxes = nullptr;
    MeshletBox32*    d_meshletBoxes32 = nullptr;
    MeshletSlab32*   d_meshletSlabs32 = nullptr;
    MeshletBox32*    d_superBoxes = nullptr;
    uint32_t*        d_doDiscFlag = nullptr;
    uint4*           d_vtTop4A = nullptr;
    uint4*           d_vtTop4B = nullptr;
    uint4*           d_eeTop4A = nullptr;
    uint4*           d_eeTop4B = nullptr;
    uint4*           d_eeRevA  = nullptr;
    uint4*           d_eeRevB  = nullptr;
    uint32_t*        d_eeLongCand = nullptr;
    uint32_t*        d_eeLongCnt  = nullptr;
    size_t           eeLongCntBytes = 16;

    ~Impl() {
        cudaFree(d_reordToOrigV);
        cudaFree(d_meshletOrigVerts);
        cudaFree(d_meshletReordVerts);
        cudaFree(d_meshletFaceCount);
        cudaFree(d_meshletFacesLocal);
        cudaFree(d_meshletFaceReordVerts);
        cudaFree(d_meshletFaceReordEdges);
        cudaFree(d_clusterSpan);
        cudaFree(d_longEdgeIds);
        cudaFree(d_reordVertAdj8);
        cudaFree(d_faceAdj4);
        cudaFree(d_reordEdgeInfo);
        cudaFree(d_reordEdgeAdj8);
        cudaFree(d_reordEdgeHop4);
        cudaFree(d_vertLocalMask);
        cudaFree(d_pos4);
        cudaFree(d_prevPos4);
        cudaFree(d_triBoxes);
        cudaFree(d_meshletBoxes32);
        cudaFree(d_meshletSlabs32);
        cudaFree(d_superBoxes);
        cudaFree(d_doDiscFlag);
        cudaFree(d_vtTop4A);
        cudaFree(d_vtTop4B);
        cudaFree(d_eeTop4A);
        cudaFree(d_eeTop4B);
        cudaFree(d_eeRevA);
        cudaFree(d_eeRevB);
        cudaFree(d_eeLongCand);
        cudaFree(d_eeLongCnt);
    }
};

MeshletKnnCuda::MeshletKnnCuda(const CollisionMesh& mesh, float queryRadius)
    : builtRadius(queryRadius), valid(false), impl(new Impl())
{
    Impl* st = impl;
    st->builtRadius = queryRadius;
    st->lastRadius  = queryRadius;
    if (mesh.vertexCount == 0u || mesh.faceCount == 0u) return;
    const uint32_t v = mesh.vertexCount;
    const uint32_t f = mesh.faceCount;
    const uint32_t e = mesh.edgeCount;
    st->vertexCount = v;
    st->faceCount   = f;
    st->edgeCount   = e;

    const float maxMeshletDiag = MS_MESHLET_DIAG_MULT * queryRadius;
    const float maxClusterDiag = MS_CLUSTER_DIAG_MULT * queryRadius;

    // 1) Rest positions, face centroids/components, and incidence tables
    std::vector<Vec3f> restP(v);
    for (uint32_t i = 0; i < v; ++i) {
        restP[i] = { mesh.restPositions[i * 3 + 0], mesh.restPositions[i * 3 + 1], mesh.restPositions[i * 3 + 2] };
    }
    std::vector<Vec3f> faceCent(f);
    std::vector<uint32_t> faceComp(f, 0u);
    std::vector<uint8_t> faceIsCoarse(f, 0u);
    std::vector<std::vector<int>> vertFaces(v);
    std::vector<std::unordered_set<int>> fullVertRing(v);
    const float coarseEdgeThreshSq = (MS_COARSE_EDGE_MULT * queryRadius) * (MS_COARSE_EDGE_MULT * queryRadius);
    for (uint32_t fi = 0; fi < f; ++fi) {
        const uint32_t a = mesh.faces[fi * 3 + 0];
        const uint32_t b = mesh.faces[fi * 3 + 1];
        const uint32_t c = mesh.faces[fi * 3 + 2];
        const Vec3f& pa = restP[a], &pb = restP[b], &pc = restP[c];
        faceCent[fi] = { (pa.x + pb.x + pc.x) / 3.0f, (pa.y + pb.y + pc.y) / 3.0f, (pa.z + pb.z + pc.z) / 3.0f };
        faceComp[fi] = mesh.compIds[a];
        const float maxE2 = std::max(vec3DistSq(pb, pa), std::max(vec3DistSq(pc, pb), vec3DistSq(pa, pc)));
        faceIsCoarse[fi] = (maxE2 > coarseEdgeThreshSq) ? 1u : 0u;
        vertFaces[a].push_back(static_cast<int>(fi));
        vertFaces[b].push_back(static_cast<int>(fi));
        vertFaces[c].push_back(static_cast<int>(fi));
        fullVertRing[a].insert(static_cast<int>(b)); fullVertRing[a].insert(static_cast<int>(c));
        fullVertRing[b].insert(static_cast<int>(a)); fullVertRing[b].insert(static_cast<int>(c));
        fullVertRing[c].insert(static_cast<int>(a)); fullVertRing[c].insert(static_cast<int>(b));
    }

    // Exact edge-sharing adjacency for BFS meshlet packing
    std::vector<std::vector<int>> faceEdgeNbrs(f);
    std::vector<std::vector<int>> edgeOrigFaces(e);
    for (uint32_t fi = 0; fi < f; ++fi) {
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t fe = mesh.faceEdges[fi * 3 + k];
            if (fe != MS_INVALID_ID && fe < e) edgeOrigFaces[fe].push_back(static_cast<int>(fi));
        }
    }
    for (uint32_t fi = 0; fi < f; ++fi) {
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t fe = mesh.faceEdges[fi * 3 + k];
            if (fe == MS_INVALID_ID || fe >= e) continue;
            for (int nb : edgeOrigFaces[fe]) {
                if (nb == static_cast<int>(fi)) continue;
                auto& list = faceEdgeNbrs[fi];
                if (std::find(list.begin(), list.end(), nb) == list.end()) list.push_back(nb);
            }
        }
    }

    // 2) Component-sorted BVH8 spatial face order for coherent BFS seeds
    const auto seedOrder = CollisionMesh::buildBvh8Order(faceCent, faceComp, msBvh8Levels(f));

    // 3) Compact scale-stratified diameter-capped <=32F / <=32V meshlet growth
    std::vector<uint8_t> faceDone(f, 0u);
    std::vector<int> faceUnassignedDeg(f);
    for (uint32_t fi = 0; fi < f; ++fi) faceUnassignedDeg[fi] = static_cast<int>(faceEdgeNbrs[fi].size());
    std::vector<int> vertMark(v, -1);
    std::vector<int> candMark(f, -1);

    std::vector<std::vector<int>> meshletOrigFaces;
    std::vector<std::vector<int>> meshletVertLists;
    std::vector<uint32_t> meshletCompList;
    std::vector<Vec3f> meshletCentList;

    std::vector<int> cands; cands.reserve(128);
    std::vector<int> nextSeeds; nextSeeds.reserve(64);
    const float invAvgEdge2 = 1.0f / std::max(mesh.avgEdgeLen * mesh.avgEdgeLen, 1.0e-8f);
    size_t seedCursor = 0;
    int curEpoch = 0;

    while (true) {
        int seed = -1, bestDeg = std::numeric_limits<int>::max(), bestSeedIdx = -1;
        for (size_t i = 0; i < nextSeeds.size(); ++i) {
            const int s = nextSeeds[i];
            if (!faceDone[s] && faceUnassignedDeg[s] < bestDeg) {
                bestDeg = faceUnassignedDeg[s];
                seed = s;
                bestSeedIdx = static_cast<int>(i);
            }
        }
        if (bestSeedIdx >= 0) {
            nextSeeds[bestSeedIdx] = nextSeeds.back();
            nextSeeds.pop_back();
        } else {
            while (seedCursor < f) {
                const int cand = static_cast<int>(seedOrder[seedCursor++]);
                if (!faceDone[cand]) { seed = cand; break; }
            }
        }
        if (seed < 0) break;

        ++curEpoch;
        const uint32_t comp = faceComp[seed];
        const uint8_t isCoarseSeed = faceIsCoarse[seed];
        std::vector<int> curFaces; curFaces.reserve(MS_MAX_FACES);
        std::vector<int> curVerts; curVerts.reserve(MS_MAX_VERTS);
        Vec3f curLo = { std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max() };
        Vec3f curHi = { -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
        Vec3f centSum = { 0.0f, 0.0f, 0.0f };
        cands.clear();

        auto addFace = [&](int fi) {
            faceDone[fi] = 1u;
            for (int nf : faceEdgeNbrs[fi]) faceUnassignedDeg[nf] -= 1;
            const int a = static_cast<int>(mesh.faces[fi * 3 + 0]);
            const int b = static_cast<int>(mesh.faces[fi * 3 + 1]);
            const int c = static_cast<int>(mesh.faces[fi * 3 + 2]);
            const Vec3f& pa = restP[a], &pb = restP[b], &pc = restP[c];
            curLo.x = std::min(curLo.x, std::min(pa.x, std::min(pb.x, pc.x)));
            curLo.y = std::min(curLo.y, std::min(pa.y, std::min(pb.y, pc.y)));
            curLo.z = std::min(curLo.z, std::min(pa.z, std::min(pb.z, pc.z)));
            curHi.x = std::max(curHi.x, std::max(pa.x, std::max(pb.x, pc.x)));
            curHi.y = std::max(curHi.y, std::max(pa.y, std::max(pb.y, pc.y)));
            curHi.z = std::max(curHi.z, std::max(pa.z, std::max(pb.z, pc.z)));
            curFaces.push_back(fi);
            centSum.x += faceCent[fi].x; centSum.y += faceCent[fi].y; centSum.z += faceCent[fi].z;
            const int vs[3] = { a, b, c };
            for (int vi : vs) {
                if (vertMark[vi] != curEpoch) {
                    vertMark[vi] = curEpoch;
                    curVerts.push_back(vi);
                }
            }
            for (int nf : faceEdgeNbrs[fi]) {
                if (!faceDone[nf] && candMark[nf] != curEpoch && faceComp[nf] == comp && faceIsCoarse[nf] == isCoarseSeed) {
                    candMark[nf] = curEpoch;
                    cands.push_back(nf);
                }
            }
        };

        auto pickBest = [&](const Vec3f& curCent, float addW, float distW, float degW) -> int {
            int bestIdx = -1;
            float bestScore = std::numeric_limits<float>::max();
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                const int cf = cands[ci];
                if (faceDone[cf] || faceComp[cf] != comp || faceIsCoarse[cf] != isCoarseSeed) continue;
                const int va = static_cast<int>(mesh.faces[cf * 3 + 0]);
                const int vb = static_cast<int>(mesh.faces[cf * 3 + 1]);
                const int vc = static_cast<int>(mesh.faces[cf * 3 + 2]);
                int added = 0;
                if (vertMark[va] != curEpoch) ++added;
                if (vertMark[vb] != curEpoch && vb != va) ++added;
                if (vertMark[vc] != curEpoch && vc != va && vc != vb) ++added;
                if (curVerts.size() + static_cast<size_t>(added) > MS_MAX_VERTS) continue;
                if (isCoarseSeed && maxMeshletDiag > 0.0f) {
                    const Vec3f& pa = restP[va], &pb = restP[vb], &pc = restP[vc];
                    const Vec3f nLo = {
                        std::min(curLo.x, std::min(pa.x, std::min(pb.x, pc.x))),
                        std::min(curLo.y, std::min(pa.y, std::min(pb.y, pc.y))),
                        std::min(curLo.z, std::min(pa.z, std::min(pb.z, pc.z)))
                    };
                    const Vec3f nHi = {
                        std::max(curHi.x, std::max(pa.x, std::max(pb.x, pc.x))),
                        std::max(curHi.y, std::max(pa.y, std::max(pb.y, pc.y))),
                        std::max(curHi.z, std::max(pa.z, std::max(pb.z, pc.z)))
                    };
                    if (vec3Len({ nHi.x - nLo.x, nHi.y - nLo.y, nHi.z - nLo.z }) > maxMeshletDiag) continue;
                }
                const float d2 = vec3DistSq(faceCent[cf], curCent) * invAvgEdge2;
                const float score = static_cast<float>(added) * addW + d2 * distW +
                                    static_cast<float>(faceUnassignedDeg[cf]) * degW;
                if (score < bestScore) { bestScore = score; bestIdx = static_cast<int>(ci); }
            }
            return bestIdx;
        };

        addFace(seed);
        while (curFaces.size() < MS_MAX_FACES) {
            const float invN = 1.0f / static_cast<float>(curFaces.size());
            const Vec3f curCent = { centSum.x * invN, centSum.y * invN, centSum.z * invN };
            int bestIdx = pickBest(curCent, 3.0f, 0.25f, 0.15f);
            if (bestIdx < 0) {
                for (int mv : curVerts) {
                    for (int cf : vertFaces[mv]) {
                        if (!faceDone[cf] && candMark[cf] != curEpoch && faceComp[cf] == comp && faceIsCoarse[cf] == isCoarseSeed) {
                            candMark[cf] = curEpoch;
                            cands.push_back(cf);
                        }
                    }
                }
                bestIdx = pickBest(curCent, 1.5f, 0.35f, 0.0f);
            }
            if (bestIdx < 0) break;
            const int chosen = cands[bestIdx];
            cands[bestIdx] = cands.back();
            cands.pop_back();
            addFace(chosen);
        }
        nextSeeds.clear();
        for (int cf : cands) if (!faceDone[cf]) nextSeeds.push_back(cf);

        const float invN = 1.0f / static_cast<float>(std::max<size_t>(1, curFaces.size()));
        meshletOrigFaces.push_back(std::move(curFaces));
        meshletVertLists.push_back(std::move(curVerts));
        meshletCompList.push_back(comp);
        meshletCentList.push_back({ centSum.x * invN, centSum.y * invN, centSum.z * invN });
    }

    // Order meshlets by component + BVH8 top-down spatial order for tight SuperBox32 coherence
    const size_t rawMCount = meshletOrigFaces.size();
    const std::vector<uint32_t> rawOrder = (rawMCount > 0)
        ? CollisionMesh::buildBvh8Order(meshletCentList, meshletCompList, msBvh8Levels(rawMCount))
        : std::vector<uint32_t>{};
    const uint32_t mCount = std::max<uint32_t>(1u, static_cast<uint32_t>(rawOrder.size()));
    st->meshletCount = mCount;

    // 4) Component-sorted BVH8 spatial vertex reorder + tight query clusters + compact delta-16 vertAdj8
    const std::vector<uint32_t> reordToOrigV = CollisionMesh::buildBvh8Order(restP, mesh.compIds, msBvh8Levels(v));
    std::vector<uint2> clusterSpans;
    size_t compStart = 0;
    while (compStart < v) {
        const uint32_t comp = mesh.compIds[reordToOrigV[compStart]];
        size_t compEnd = compStart + 1;
        while (compEnd < v && mesh.compIds[reordToOrigV[compEnd]] == comp) ++compEnd;
        const size_t baseOff = compStart;
        msAppendClusters(clusterSpans, baseOff, compEnd - compStart, MS_MAX_CLUSTER_VERTS, maxClusterDiag,
                         [&](size_t idx) -> Vec3f { return restP[reordToOrigV[baseOff + idx]]; });
        compStart = compEnd;
    }
    st->queryClusterCount = static_cast<uint32_t>(clusterSpans.size());

    std::vector<uint32_t> origToReordV(std::max<uint32_t>(1u, v), 0u);
    for (uint32_t rv = 0; rv < v; ++rv) origToReordV[reordToOrigV[rv]] = rv;

    std::vector<uint32_t> reordVertAdj8Flat(static_cast<size_t>(std::max<uint32_t>(1u, v)) * 8u, MS_INVALID_ID);
    int maxVertAdjDelta = 0;
    for (uint32_t rv = 0; rv < v; ++rv) {
        const uint32_t ov = reordToOrigV[rv];
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t nb = mesh.vertAdj8[ov * 8u + k];
            if (nb < v) {
                const uint32_t rnb = origToReordV[nb];
                reordVertAdj8Flat[static_cast<size_t>(rv) * 8u + k] = rnb;
                const int d = std::abs(static_cast<int>(rnb) - static_cast<int>(rv));
                if (d > maxVertAdjDelta) maxVertAdjDelta = d;
            }
        }
    }
    const bool useCompactVertAdj = (maxVertAdjDelta <= 32767);
    st->compactVertAdj = useCompactVertAdj;
    std::vector<int16_t> reordVertAdj8Delta16;
    if (useCompactVertAdj) {
        reordVertAdj8Delta16.assign(static_cast<size_t>(std::max<uint32_t>(1u, v)) * 8u, static_cast<int16_t>(-32768));
        for (uint32_t rv = 0; rv < v; ++rv) {
            const size_t base = static_cast<size_t>(rv) * 8u;
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t rnb = reordVertAdj8Flat[base + k];
                if (rnb != MS_INVALID_ID) {
                    reordVertAdj8Delta16[base + k] = static_cast<int16_t>(static_cast<int32_t>(rnb) - static_cast<int32_t>(rv));
                }
            }
        }
    }

    // 5) Reorder edges spatially by endpoint order + identify long edges (> 2.1r)
    std::vector<std::pair<uint64_t, uint32_t>> edgeSortKeys;
    edgeSortKeys.reserve(e);
    for (uint32_t oe = 0; oe < e; ++oe) {
        const uint32_t r0 = origToReordV[mesh.edges[oe * 2 + 0]];
        const uint32_t r1 = origToReordV[mesh.edges[oe * 2 + 1]];
        const uint64_t key = (static_cast<uint64_t>(std::min(r0, r1)) << 32u) | static_cast<uint64_t>(std::max(r0, r1));
        edgeSortKeys.push_back({ key, oe });
    }
    std::sort(edgeSortKeys.begin(), edgeSortKeys.end(),
              [](const std::pair<uint64_t, uint32_t>& a, const std::pair<uint64_t, uint32_t>& b) {
                  return a.first < b.first;
              });

    std::vector<uint4> reordEdgeInfo(std::max<uint32_t>(1u, e),
                                     make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<uint32_t> origToReordE(std::max<uint32_t>(1u, e), 0u);
    std::map<uint32_t, std::vector<uint32_t>> compLong;
    const float longEdgeThreshSq = (MS_LONG_EDGE_MULT * queryRadius) * (MS_LONG_EDGE_MULT * queryRadius);

    for (uint32_t re = 0; re < e; ++re) {
        const uint32_t origE = edgeSortKeys[re].second;
        origToReordE[origE] = re;
        const uint32_t a = mesh.edges[origE * 2 + 0];
        const uint32_t b = mesh.edges[origE * 2 + 1];
        const bool isLong = (vec3DistSq(restP[b], restP[a]) > longEdgeThreshSq);
        reordEdgeInfo[re] = make_uint4(origToReordV[a], origToReordV[b], origE, isLong ? 1u : 0u);
        if (isLong) compLong[mesh.compIds[a]].push_back(re);
    }

    // Order long edges spatially by component + Morton code (1 warp per long edge; 0 on fine scenes)
    std::vector<uint32_t> longEdgeIds;
    for (const auto& kv : compLong) {
        const auto& list = kv.second;
        Vec3f lo = { std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max() };
        Vec3f hi = { -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
        for (uint32_t re : list) {
            const uint32_t ei = reordEdgeInfo[re].z;
            const Vec3f& pa = restP[mesh.edges[ei * 2 + 0]];
            const Vec3f& pb = restP[mesh.edges[ei * 2 + 1]];
            const Vec3f mid = { 0.5f * (pa.x + pb.x), 0.5f * (pa.y + pb.y), 0.5f * (pa.z + pb.z) };
            lo.x = std::min(lo.x, mid.x); lo.y = std::min(lo.y, mid.y); lo.z = std::min(lo.z, mid.z);
            hi.x = std::max(hi.x, mid.x); hi.y = std::max(hi.y, mid.y); hi.z = std::max(hi.z, mid.z);
        }
        const float ex = std::max(hi.x - lo.x, 1.0e-6f);
        const float ey = std::max(hi.y - lo.y, 1.0e-6f);
        const float ez = std::max(hi.z - lo.z, 1.0e-6f);
        std::vector<std::pair<uint32_t, uint32_t>> keys;
        keys.reserve(list.size());
        for (uint32_t re : list) {
            const uint32_t ei = reordEdgeInfo[re].z;
            const Vec3f& pa = restP[mesh.edges[ei * 2 + 0]];
            const Vec3f& pb = restP[mesh.edges[ei * 2 + 1]];
            const float mx = (0.5f * (pa.x + pb.x) - lo.x) / ex;
            const float my = (0.5f * (pa.y + pb.y) - lo.y) / ey;
            const float mz = (0.5f * (pa.z + pb.z) - lo.z) / ez;
            keys.push_back({ msMorton3D(mx, my, mz), re });
        }
        std::sort(keys.begin(), keys.end(),
                  [](const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
                      return a.first < b.first;
                  });
        for (const auto& kr : keys) longEdgeIds.push_back(kr.second);
    }
    st->longEdgeCount = static_cast<uint32_t>(longEdgeIds.size());

    // 6) Pack <=32F / <=32V meshlet arrays (padded to 32V with valid vertex for branchless SRAM staging)
    const size_t vertSlots = static_cast<size_t>(mCount) * MS_MAX_VERTS;
    const size_t faceSlots = static_cast<size_t>(mCount) * MS_MAX_FACES;
    std::vector<uint32_t> meshletOrigVerts(vertSlots, 0u);
    std::vector<uint32_t> meshletReordVerts(vertSlots, 0u);
    std::vector<uint32_t> meshletFaceCount(mCount, 0u);
    std::vector<uint32_t> meshletFacesLocal(faceSlots, 0u);
    std::vector<uint4> meshletFaceReordVerts(faceSlots, make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<uint4> meshletFaceReordEdges(faceSlots, make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<uint32_t> origFToSlot(std::max<uint32_t>(1u, f), MS_INVALID_ID);

    for (size_t m = 0; m < rawOrder.size(); ++m) {
        const uint32_t rawIdx = rawOrder[m];
        const auto& fids = meshletOrigFaces[rawIdx];
        const auto& vList = meshletVertLists[rawIdx];
        const size_t vCount = std::min<size_t>(vList.size(), MS_MAX_VERTS);
        const uint32_t fallbackOrigV = vList.empty() ? 0u : static_cast<uint32_t>(vList[0]);
        const uint32_t fallbackReordV = (fallbackOrigV < v) ? origToReordV[fallbackOrigV] : 0u;

        std::unordered_map<int, uint32_t> localMap;
        localMap.reserve(vCount * 2);
        for (size_t lv = 0; lv < MS_MAX_VERTS; ++lv) {
            if (lv < vCount) {
                const int ov = vList[lv];
                localMap[ov] = static_cast<uint32_t>(lv);
                meshletOrigVerts[m * MS_MAX_VERTS + lv] = static_cast<uint32_t>(ov);
                meshletReordVerts[m * MS_MAX_VERTS + lv] = origToReordV[ov];
            } else {
                meshletOrigVerts[m * MS_MAX_VERTS + lv] = fallbackOrigV;
                meshletReordVerts[m * MS_MAX_VERTS + lv] = fallbackReordV;
            }
        }

        meshletFaceCount[m] = static_cast<uint32_t>(fids.size());
        std::unordered_set<uint32_t> seenMeshletEdges;
        seenMeshletEdges.reserve(fids.size() * 2);
        for (size_t fi = 0; fi < fids.size(); ++fi) {
            const size_t slot = m * MS_MAX_FACES + fi;
            const uint32_t origF = static_cast<uint32_t>(fids[fi]);
            origFToSlot[origF] = static_cast<uint32_t>(slot);
            const int oa = static_cast<int>(mesh.faces[origF * 3 + 0]);
            const int ob = static_cast<int>(mesh.faces[origF * 3 + 1]);
            const int oc = static_cast<int>(mesh.faces[origF * 3 + 2]);
            const uint32_t la = localMap[oa], lb = localMap[ob], lc = localMap[oc];
            meshletFaceReordVerts[slot] = make_uint4(origToReordV[oa], origToReordV[ob], origToReordV[oc], origF);

            const uint32_t e0 = mesh.faceEdges[origF * 3 + 0];
            const uint32_t e1 = mesh.faceEdges[origF * 3 + 1];
            const uint32_t e2 = mesh.faceEdges[origF * 3 + 2];
            const uint32_t re0 = (e0 != MS_INVALID_ID && e0 < e) ? origToReordE[e0] : MS_INVALID_ID;
            const uint32_t re1 = (e1 != MS_INVALID_ID && e1 < e) ? origToReordE[e1] : MS_INVALID_ID;
            const uint32_t re2 = (e2 != MS_INVALID_ID && e2 < e) ? origToReordE[e2] : MS_INVALID_ID;
            uint32_t uniqMask = 0u;
            if (re0 != MS_INVALID_ID && seenMeshletEdges.insert(re0).second) uniqMask |= 1u;
            if (re1 != MS_INVALID_ID && seenMeshletEdges.insert(re1).second) uniqMask |= 2u;
            if (re2 != MS_INVALID_ID && seenMeshletEdges.insert(re2).second) uniqMask |= 4u;
            meshletFacesLocal[slot] = la | (lb << 8u) | (lc << 16u) | (uniqMask << 24u);
            uint32_t maxOrigE = 0u;
            if (e0 != MS_INVALID_ID && e0 < e) maxOrigE = std::max(maxOrigE, e0);
            if (e1 != MS_INVALID_ID && e1 < e) maxOrigE = std::max(maxOrigE, e1);
            if (e2 != MS_INVALID_ID && e2 < e) maxOrigE = std::max(maxOrigE, e2);
            meshletFaceReordEdges[slot] = make_uint4(re0, re1, re2, maxOrigE);
        }
    }

    // Face adjacency (slot-indexed, preserving 3 edge-adjacent + 1 2-hop face)
    std::vector<uint4> faceAdj4(faceSlots, make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    for (uint32_t m = 0; m < mCount; ++m) {
        for (uint32_t fi = 0; fi < meshletFaceCount[m]; ++fi) {
            const size_t slot = static_cast<size_t>(m) * MS_MAX_FACES + fi;
            const uint32_t origF = meshletFaceReordVerts[slot].w;
            uint4 out = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            int cnt = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t nf = mesh.faceAdj4[origF * 4 + k];
                if (nf != MS_INVALID_ID && nf < f) {
                    const uint32_t nSlot = origFToSlot[nf];
                    if (nSlot != MS_INVALID_ID) msPushUnique4(out, cnt, nSlot);
                }
            }
            faceAdj4[slot] = out;
        }
    }

    // Edge adjacency: 8 immediate neighbors (delta-16 when in range)
    std::vector<uint32_t> reordEdgeAdj8(static_cast<size_t>(std::max<uint32_t>(1u, e)) * 8u, MS_INVALID_ID);
    int maxEdgeAdjDelta = 0;
    for (uint32_t re = 0; re < e; ++re) {
        const uint32_t origE = reordEdgeInfo[re].z;
        const size_t base = static_cast<size_t>(re) * 8u;
        int cnt = 0;
        auto push8 = [&](uint32_t val) {
            if (cnt >= 8 || val == re) return;
            for (int j = 0; j < cnt; ++j) if (reordEdgeAdj8[base + j] == val) return;
            reordEdgeAdj8[base + cnt++] = val;
            const int d = std::abs(static_cast<int>(val) - static_cast<int>(re));
            if (d > maxEdgeAdjDelta) maxEdgeAdjDelta = d;
        };
        for (int origF : edgeOrigFaces[origE]) {
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t fe = mesh.faceEdges[origF * 3 + k];
                if (fe != MS_INVALID_ID && fe < e && fe != origE) push8(origToReordE[fe]);
            }
        }
        for (uint32_t k = 0; k < 8 && cnt < 8; ++k) {
            const uint32_t ne = mesh.edgeAdj8[origE * 8 + k];
            if (ne == MS_INVALID_ID || ne >= e) break;
            push8(origToReordE[ne]);
        }
    }

    // Topological crease/2-ring edges (origO > origE) sorted by rest segment distance
    std::vector<std::vector<uint32_t>> origVertEdges(v);
    for (uint32_t oe = 0; oe < e; ++oe) {
        origVertEdges[mesh.edges[oe * 2 + 0]].push_back(oe);
        origVertEdges[mesh.edges[oe * 2 + 1]].push_back(oe);
    }
    std::vector<uint4> reordEdgeHop4(std::max<uint32_t>(1u, e),
                                     make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID));
    std::vector<int32_t> vMark1(v, -1), vMark2(v, -1);
    std::vector<int> ring1, ring2;
    ring1.reserve(20); ring2.reserve(48);
    std::vector<std::pair<float, uint32_t>> hopCands; hopCands.reserve(32);
    std::vector<uint32_t> seenCand; seenCand.reserve(32);
    const float localCreaseThreshSq = 0.0028f * 0.0028f;

    for (uint32_t re = 0; re < e; ++re) {
        const uint32_t origE = reordEdgeInfo[re].z;
        const int32_t stamp = static_cast<int32_t>(re);
        const int a = static_cast<int>(mesh.edges[origE * 2 + 0]);
        const int b = static_cast<int>(mesh.edges[origE * 2 + 1]);
        ring1.clear(); ring2.clear();
        vMark1[a] = stamp; ring1.push_back(a);
        if (b != a) { vMark1[b] = stamp; ring1.push_back(b); }
        const int ends[2] = { a, b };
        for (int u : ends) {
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t nb = mesh.vertAdj8[u * 8 + k];
                if (nb == MS_INVALID_ID) break;
                const int ni = static_cast<int>(nb);
                if (vMark1[ni] != stamp) { vMark1[ni] = stamp; ring1.push_back(ni); }
            }
        }
        for (int r1v : ring1) {
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t r2 = mesh.vertAdj8[r1v * 8 + k];
                if (r2 == MS_INVALID_ID) break;
                const int r2i = static_cast<int>(r2);
                if (vMark1[r2i] != stamp && vMark2[r2i] != stamp) { vMark2[r2i] = stamp; ring2.push_back(r2i); }
            }
        }
        hopCands.clear();
        seenCand.clear();
        const Vec3f& pa0 = restP[a], &pa1 = restP[b];
        for (int r1v : ring1) {
            if (r1v == a || r1v == b) continue;
            for (uint32_t candOrigE : origVertEdges[r1v]) {
                if (candOrigE <= origE) continue;
                const int ea = static_cast<int>(mesh.edges[candOrigE * 2 + 0]);
                const int eb = static_cast<int>(mesh.edges[candOrigE * 2 + 1]);
                if (ea == a || ea == b || eb == a || eb == b) continue;
                const uint32_t cRe = origToReordE[candOrigE];
                if (std::find(seenCand.begin(), seenCand.end(), cRe) != seenCand.end()) continue;
                const float d2 = hostSegDistSq(pa0, pa1, restP[ea], restP[eb]);
                if (d2 < localCreaseThreshSq) {
                    seenCand.push_back(cRe);
                    hopCands.push_back({ d2, cRe });
                }
            }
        }
        for (int r2i : ring2) {
            for (uint32_t candOrigE : origVertEdges[r2i]) {
                if (candOrigE <= origE) continue;
                const int ea = static_cast<int>(mesh.edges[candOrigE * 2 + 0]);
                const int eb = static_cast<int>(mesh.edges[candOrigE * 2 + 1]);
                if (vMark1[ea] == stamp || vMark1[eb] == stamp) continue;
                const uint32_t cRe = origToReordE[candOrigE];
                if (std::find(seenCand.begin(), seenCand.end(), cRe) != seenCand.end()) continue;
                seenCand.push_back(cRe);
                const float d2 = hostSegDistSq(pa0, pa1, restP[ea], restP[eb]);
                hopCands.push_back({ d2, cRe });
            }
        }
        std::sort(hopCands.begin(), hopCands.end(),
                  [](const std::pair<float, uint32_t>& x, const std::pair<float, uint32_t>& y) {
                      return x.first < y.first;
                  });
        uint32_t h[4] = { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID };
        for (size_t k = 0; k < std::min<size_t>(4, hopCands.size()); ++k) h[k] = hopCands[k].second;
        reordEdgeHop4[re] = make_uint4(h[0], h[1], h[2], h[3]);
    }

    const bool useCompactEdgeAdj = (maxEdgeAdjDelta <= 32767);
    st->compactEdgeAdj = useCompactEdgeAdj;
    std::vector<int16_t> reordEdgeAdj8Delta16;
    if (useCompactEdgeAdj) {
        reordEdgeAdj8Delta16.assign(static_cast<size_t>(std::max<uint32_t>(1u, e)) * 8u, static_cast<int16_t>(-32768));
        for (uint32_t re = 0; re < e; ++re) {
            const size_t base = static_cast<size_t>(re) * 8u;
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t ne = reordEdgeAdj8[base + k];
                if (ne != MS_INVALID_ID) {
                    reordEdgeAdj8Delta16[base + k] = static_cast<int16_t>(static_cast<int32_t>(ne) - static_cast<int32_t>(re));
                }
            }
        }
    }

    // 7) Top-2 local meshlets per vertex with exact incident & full-1-ring face bitmasks
    std::vector<MeshletVertLocalMask> vertLocalMask(std::max<uint32_t>(1u, v),
        { MS_INVALID_ID, MS_INVALID_ID, 0u, 0u, 0u, 0u });
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> rvIncidentFaces(v);
    for (uint32_t m = 0; m < mCount; ++m) {
        for (uint32_t fi = 0; fi < meshletFaceCount[m]; ++fi) {
            const uint4 fv = meshletFaceReordVerts[static_cast<size_t>(m) * MS_MAX_FACES + fi];
            const uint32_t bit = 1u << fi;
            rvIncidentFaces[fv.x].push_back({ m, bit });
            if (fv.y != fv.x) rvIncidentFaces[fv.y].push_back({ m, bit });
            if (fv.z != fv.x && fv.z != fv.y) rvIncidentFaces[fv.z].push_back({ m, bit });
        }
    }
    for (uint32_t rv = 0; rv < v; ++rv) {
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> mMap;
        for (const auto& mb : rvIncidentFaces[rv]) mMap[mb.first].first |= mb.second;
        const uint32_t ov = reordToOrigV[rv];
        for (int nbOrig : fullVertRing[ov]) {
            const uint32_t nb = origToReordV[nbOrig];
            for (const auto& mb : rvIncidentFaces[nb]) mMap[mb.first].second |= mb.second;
        }
        std::vector<uint32_t> keys;
        keys.reserve(mMap.size());
        for (const auto& kv : mMap) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        MeshletVertLocalMask res = { MS_INVALID_ID, MS_INVALID_ID, 0u, 0u, 0u, 0u };
        int c0 = 0, c1 = 0;
        for (uint32_t mKey : keys) {
            const uint32_t inc = mMap[mKey].first;
            const uint32_t ring = mMap[mKey].second & ~inc;
            const int cnt = __builtin_popcount(inc | ring);
            if (cnt > c0) {
                res.m1 = res.m0; c1 = c0; res.inc1 = res.inc0; res.ring1 = res.ring0;
                res.m0 = mKey; c0 = cnt; res.inc0 = inc; res.ring0 = ring;
            } else if (cnt > c1) {
                res.m1 = mKey; c1 = cnt; res.inc1 = inc; res.ring1 = ring;
            }
        }
        vertLocalMask[rv] = res;
    }

    // 8) Upload static buffers & allocate dynamic/temporal buffers
    st->d_reordToOrigV          = msUploadDevice(reordToOrigV);
    st->d_meshletOrigVerts      = msUploadDevice(meshletOrigVerts);
    st->d_meshletReordVerts     = msUploadDevice(meshletReordVerts);
    st->d_meshletFaceCount      = msUploadDevice(meshletFaceCount);
    st->d_meshletFacesLocal     = msUploadDevice(meshletFacesLocal);
    st->d_meshletFaceReordVerts = msUploadDevice(meshletFaceReordVerts);
    st->d_meshletFaceReordEdges = msUploadDevice(meshletFaceReordEdges);
    st->d_clusterSpan           = msUploadDevice(clusterSpans);
    st->d_longEdgeIds           = msUploadDevice(longEdgeIds);
    st->d_reordVertAdj8         = useCompactVertAdj
        ? static_cast<void*>(msUploadDevice(reordVertAdj8Delta16))
        : static_cast<void*>(msUploadDevice(reordVertAdj8Flat));
    st->d_faceAdj4              = msUploadDevice(faceAdj4);
    st->d_reordEdgeInfo         = msUploadDevice(reordEdgeInfo);
    st->d_reordEdgeAdj8         = useCompactEdgeAdj
        ? static_cast<void*>(msUploadDevice(reordEdgeAdj8Delta16))
        : static_cast<void*>(msUploadDevice(reordEdgeAdj8));
    st->d_reordEdgeHop4         = msUploadDevice(reordEdgeHop4);
    st->d_vertLocalMask         = msUploadDevice(vertLocalMask);

    const uint32_t numBox32   = std::max<uint32_t>(1u, (mCount + 31u) / 32u);
    const uint32_t numSuper32 = std::max<uint32_t>(1u, (numBox32 + 31u) / 32u);
    const bool hasLong = !longEdgeIds.empty();

    st->d_pos4           = msAllocZeroDevice<float4>(std::max<uint32_t>(1u, v));
    st->d_prevPos4       = msAllocZeroDevice<float4>(std::max<uint32_t>(1u, v));
    st->d_triBoxes       = msAllocZeroDevice<MeshletTriBox4>(static_cast<size_t>(mCount) * 8u);
    st->d_meshletBoxes32 = msAllocZeroDevice<MeshletBox32>(numBox32);
    st->d_meshletSlabs32 = msAllocZeroDevice<MeshletSlab32>(numBox32);
    st->d_superBoxes     = msAllocZeroDevice<MeshletBox32>(numSuper32);
    st->d_doDiscFlag     = msAllocZeroDevice<uint32_t>(8);
    st->d_vtTop4A        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, v));
    st->d_vtTop4B        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, v));
    st->d_eeTop4A        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    st->d_eeTop4B        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    st->d_eeRevA         = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    st->d_eeRevB         = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    st->d_eeLongCand     = msAllocZeroDevice<uint32_t>(hasLong ? static_cast<size_t>(std::max<uint32_t>(1u, e)) * 4u : 4u);
    const size_t longCntElems = hasLong ? static_cast<size_t>(std::max<uint32_t>(1u, e)) : 4u;
    st->eeLongCntBytes   = std::max<size_t>(16, longCntElems * sizeof(uint32_t));
    st->d_eeLongCnt      = msAllocZeroDevice<uint32_t>(longCntElems);

    if (!st->d_reordToOrigV || !st->d_meshletOrigVerts || !st->d_meshletReordVerts ||
        !st->d_meshletFaceCount || !st->d_meshletFacesLocal || !st->d_meshletFaceReordVerts ||
        !st->d_meshletFaceReordEdges || !st->d_clusterSpan || !st->d_longEdgeIds ||
        !st->d_reordVertAdj8 || !st->d_faceAdj4 || !st->d_reordEdgeInfo ||
        !st->d_reordEdgeAdj8 || !st->d_reordEdgeHop4 || !st->d_vertLocalMask ||
        !st->d_pos4 || !st->d_prevPos4 || !st->d_triBoxes ||
        !st->d_meshletBoxes32 || !st->d_meshletSlabs32 || !st->d_superBoxes ||
        !st->d_doDiscFlag || !st->d_vtTop4A || !st->d_vtTop4B || !st->d_eeTop4A ||
        !st->d_eeTop4B || !st->d_eeRevA || !st->d_eeRevB || !st->d_eeLongCand || !st->d_eeLongCnt) {
        return;
    }

    valid = true;
    reset(nullptr);
}

MeshletKnnCuda::~MeshletKnnCuda() {
    delete impl;
}

void MeshletKnnCuda::reset(cudaStream_t stream) {
    if (!valid || !impl) return;
    Impl* st = impl;
    const size_t vtBytes = static_cast<size_t>(std::max<uint32_t>(1u, st->vertexCount)) * sizeof(uint4);
    const size_t eeBytes = static_cast<size_t>(std::max<uint32_t>(1u, st->edgeCount)) * sizeof(uint4);
    cudaMemsetAsync(st->d_vtTop4A, 0xFF, vtBytes, stream);
    cudaMemsetAsync(st->d_vtTop4B, 0xFF, vtBytes, stream);
    cudaMemsetAsync(st->d_eeTop4A, 0xFF, eeBytes, stream);
    cudaMemsetAsync(st->d_eeTop4B, 0xFF, eeBytes, stream);
    cudaMemsetAsync(st->d_eeRevA,  0xFF, eeBytes, stream);
    cudaMemsetAsync(st->d_eeRevB,  0xFF, eeBytes, stream);
    cudaMemsetAsync(st->d_eeLongCnt, 0, st->eeLongCntBytes, stream);
    cudaMemsetAsync(st->d_doDiscFlag, 0, 8u * sizeof(uint32_t), stream);
    st->parity  = 0u;
    st->stepIdx = 0u;
}

namespace {

template <bool kCompactE, bool kCompactV>
void msLaunchSpecialized(
    const MeshletCudaParams& u,
    uint32_t curStep,
    uint32_t vtBlocks,
    uint32_t reuseVtBlocks,
    uint32_t eeBlocks,
    const float4* d_pos4,
    const uint2* d_clusterSpan,
    const uint32_t* d_reordToOrigV,
    const void* d_reordVertAdj8,
    const uint4* vtIn,
    uint4* vtOut,
    const MeshletTriBox4* d_triBoxes,
    const uint4* d_meshletFaceReordVerts,
    const MeshletVertLocalMask* d_vertLocalMask,
    const MeshletBox32* d_meshletBoxes32,
    const MeshletSlab32* d_meshletSlabs32,
    const MeshletBox32* d_superBoxes,
    float4* d_prevPos4,
    const uint4* d_faceAdj4,
    const uint4* d_reordEdgeInfo,
    const uint4* d_meshletFaceReordEdges,
    const uint4* eeIn,
    uint4* eeOut,
    uint4* eeRevIn,
    uint32_t* eeRevOut,
    const void* d_reordEdgeAdj8,
    const uint4* d_reordEdgeHop4,
    const uint32_t* d_eeLongCand,
    uint32_t* d_eeLongCnt,
    uint32_t* d_doDiscFlag,
    uint32_t* d_counters,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    cudaStream_t stream
) {
    const uint32_t* vtInFlat     = reinterpret_cast<const uint32_t*>(vtIn);
    uint32_t*       vtOutFlat    = reinterpret_cast<uint32_t*>(vtOut);
    const uint32_t* faceAdjFlat  = reinterpret_cast<const uint32_t*>(d_faceAdj4);
    const uint32_t* eeInFlat     = reinterpret_cast<const uint32_t*>(eeIn);
    uint32_t*       eeOutFlat    = reinterpret_cast<uint32_t*>(eeOut);
    uint32_t*       eeRevInFlat  = reinterpret_cast<uint32_t*>(eeRevIn);
    const uint32_t* hop4Flat     = reinterpret_cast<const uint32_t*>(d_reordEdgeHop4);

    ms_query_vt_kernel<kCompactV><<<vtBlocks, MS_SG_PER_TG * 32, 0, stream>>>(
        u, d_pos4, d_clusterSpan, d_reordToOrigV, d_reordVertAdj8,
        vtIn, d_counters, d_vtV, d_vtF, d_triBoxes,
        d_meshletFaceReordVerts, d_vertLocalMask,
        d_meshletBoxes32, d_meshletSlabs32, d_superBoxes,
        vtOut, d_prevPos4, d_faceAdj4, d_doDiscFlag
    );
    if (curStep != 0u) {
        ms_reuse_vt_kernel<kCompactV><<<reuseVtBlocks, 128, 0, stream>>>(
            u, d_pos4, d_reordToOrigV, d_reordVertAdj8,
            vtInFlat, vtOutFlat, d_meshletFaceReordVerts, faceAdjFlat,
            d_counters, d_vtV, d_vtF, d_doDiscFlag
        );
        ms_reuse_ee_kernel<kCompactE, kCompactV><<<eeBlocks, 128, 0, stream>>>(
            u, d_pos4, d_reordEdgeInfo, vtOut, d_meshletFaceReordEdges,
            d_reordVertAdj8, d_counters, d_ee0, d_ee1,
            eeInFlat, eeOutFlat, eeRevInFlat, d_reordEdgeAdj8, d_doDiscFlag, eeRevOut
        );
    }
    ms_query_ee_kernel<kCompactE, kCompactV><<<eeBlocks, 128, 0, stream>>>(
        u, d_pos4, d_reordEdgeInfo, vtOutFlat, d_meshletFaceReordEdges,
        d_reordVertAdj8, d_counters, d_ee0, d_ee1,
        eeInFlat, eeOutFlat, eeRevInFlat, eeRevOut,
        d_reordEdgeAdj8, hop4Flat, d_eeLongCand, d_eeLongCnt, d_doDiscFlag
    );
}

} // namespace

cudaError_t MeshletKnnCuda::encodeDetect(
    const float* d_pos,
    float queryRadius,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    uint32_t* d_counters,
    uint32_t maxVtPairs,
    uint32_t maxEePairs,
    cudaStream_t stream
) {
    if (!valid || !impl) return cudaErrorInvalidValue;
    Impl* st = impl;
    if (st->stepIdx > 0u && queryRadius != st->lastRadius) {
        reset(stream);
    }
    const uint32_t curStep = st->stepIdx++;
    const bool ping = (st->parity == 0u);
    st->parity ^= 1u;

    const uint4* vtIn     = ping ? st->d_vtTop4A : st->d_vtTop4B;
    uint4*       vtOut    = ping ? st->d_vtTop4B : st->d_vtTop4A;
    const uint4* eeIn     = ping ? st->d_eeTop4A : st->d_eeTop4B;
    uint4*       eeOut    = ping ? st->d_eeTop4B : st->d_eeTop4A;
    uint4*       eeRevIn  = ping ? st->d_eeRevA  : st->d_eeRevB;
    uint32_t*    eeRevOut = reinterpret_cast<uint32_t*>(ping ? st->d_eeRevB : st->d_eeRevA);

    st->lastRadius = queryRadius;
    MeshletCudaParams u{};
    u.vertexCount       = st->vertexCount;
    u.faceCount         = st->faceCount;
    u.edgeCount         = st->edgeCount;
    u.meshletCount      = st->meshletCount;
    u.queryClusterCount = st->queryClusterCount;
    u.longEdgeCount     = st->longEdgeCount;
    u.maxVtPairs        = maxVtPairs;
    u.maxEePairs        = maxEePairs;
    u.queryRadiusSq     = queryRadius * queryRadius;
    u.flagSlot          = curStep & 1u;
    u.stepIdx           = curStep;

    const uint32_t vBlocks       = std::max<uint32_t>(1u, (st->vertexCount + 255u) / 256u);
    const uint32_t leafBlocks    = std::max<uint32_t>(1u, (st->meshletCount + 31u) / 32u);
    const uint32_t vtBlocks      = std::max<uint32_t>(1u, (st->queryClusterCount + MS_SG_PER_TG - 1u) / MS_SG_PER_TG);
    // 4 lanes per query -> 32 queries per 128-thread block
    const uint32_t reuseVtBlocks = std::max<uint32_t>(1u, (st->vertexCount + 31u) / 32u);
    const uint32_t eeBlocks      = std::max<uint32_t>(1u, (st->edgeCount + 31u) / 32u);

    // Epoch 1: Gather reordered positions and evaluate CFL displacement trigger
    ms_gather_pos_cfl_kernel<<<vBlocks, 256, 0, stream>>>(
        u, d_pos, st->d_reordToOrigV, st->d_pos4, st->d_prevPos4, st->d_doDiscFlag, d_counters
    );

    // Epoch 2: Build FP16 TriBoxes + Slabs + SuperBox32 (discovery)
    ms_build_boxes_kernel<<<leafBlocks, 256, 0, stream>>>(
        u, st->d_meshletOrigVerts, d_pos, st->d_superBoxes, st->d_meshletFaceCount,
        st->d_meshletFacesLocal, st->d_triBoxes,
        st->d_meshletBoxes32, st->d_meshletSlabs32, st->d_doDiscFlag
    );

    // Optional 1-warp-per-long-edge direct discovery (0 blocks on fine scenes)
    if (st->longEdgeCount > 0u) {
        const uint32_t longBlocks = std::max<uint32_t>(
            1u, (st->longEdgeCount + MS_LONG_WARPS_PER_TG - 1u) / MS_LONG_WARPS_PER_TG
        );
        ms_query_ee_long_kernel<<<longBlocks, MS_LONG_WARPS_PER_TG * 32, 0, stream>>>(
            u, st->d_pos4, st->d_longEdgeIds, st->d_reordEdgeInfo,
            st->d_meshletFaceCount, st->d_meshletReordVerts, st->d_meshletFacesLocal,
            st->d_meshletFaceReordEdges, st->d_meshletBoxes32, st->d_meshletSlabs32, st->d_superBoxes,
            st->d_eeLongCand, st->d_eeLongCnt, st->d_doDiscFlag
        );
    }

    // Epochs 3-4: Specialized VT & 4-lane cooperative reuse/discovery EE
    if (st->compactEdgeAdj && st->compactVertAdj) {
        msLaunchSpecialized<true, true>(
            u, curStep, vtBlocks, reuseVtBlocks, eeBlocks,
            st->d_pos4, st->d_clusterSpan, st->d_reordToOrigV, st->d_reordVertAdj8,
            vtIn, vtOut, st->d_triBoxes, st->d_meshletFaceReordVerts, st->d_vertLocalMask,
            st->d_meshletBoxes32, st->d_meshletSlabs32, st->d_superBoxes, st->d_prevPos4, st->d_faceAdj4,
            st->d_reordEdgeInfo, st->d_meshletFaceReordEdges, eeIn, eeOut, eeRevIn, eeRevOut,
            st->d_reordEdgeAdj8, st->d_reordEdgeHop4, st->d_eeLongCand, st->d_eeLongCnt, st->d_doDiscFlag,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1, stream
        );
    } else if (st->compactEdgeAdj) {
        msLaunchSpecialized<true, false>(
            u, curStep, vtBlocks, reuseVtBlocks, eeBlocks,
            st->d_pos4, st->d_clusterSpan, st->d_reordToOrigV, st->d_reordVertAdj8,
            vtIn, vtOut, st->d_triBoxes, st->d_meshletFaceReordVerts, st->d_vertLocalMask,
            st->d_meshletBoxes32, st->d_meshletSlabs32, st->d_superBoxes, st->d_prevPos4, st->d_faceAdj4,
            st->d_reordEdgeInfo, st->d_meshletFaceReordEdges, eeIn, eeOut, eeRevIn, eeRevOut,
            st->d_reordEdgeAdj8, st->d_reordEdgeHop4, st->d_eeLongCand, st->d_eeLongCnt, st->d_doDiscFlag,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1, stream
        );
    } else if (st->compactVertAdj) {
        msLaunchSpecialized<false, true>(
            u, curStep, vtBlocks, reuseVtBlocks, eeBlocks,
            st->d_pos4, st->d_clusterSpan, st->d_reordToOrigV, st->d_reordVertAdj8,
            vtIn, vtOut, st->d_triBoxes, st->d_meshletFaceReordVerts, st->d_vertLocalMask,
            st->d_meshletBoxes32, st->d_meshletSlabs32, st->d_superBoxes, st->d_prevPos4, st->d_faceAdj4,
            st->d_reordEdgeInfo, st->d_meshletFaceReordEdges, eeIn, eeOut, eeRevIn, eeRevOut,
            st->d_reordEdgeAdj8, st->d_reordEdgeHop4, st->d_eeLongCand, st->d_eeLongCnt, st->d_doDiscFlag,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1, stream
        );
    } else {
        msLaunchSpecialized<false, false>(
            u, curStep, vtBlocks, reuseVtBlocks, eeBlocks,
            st->d_pos4, st->d_clusterSpan, st->d_reordToOrigV, st->d_reordVertAdj8,
            vtIn, vtOut, st->d_triBoxes, st->d_meshletFaceReordVerts, st->d_vertLocalMask,
            st->d_meshletBoxes32, st->d_meshletSlabs32, st->d_superBoxes, st->d_prevPos4, st->d_faceAdj4,
            st->d_reordEdgeInfo, st->d_meshletFaceReordEdges, eeIn, eeOut, eeRevIn, eeRevOut,
            st->d_reordEdgeAdj8, st->d_reordEdgeHop4, st->d_eeLongCand, st->d_eeLongCnt, st->d_doDiscFlag,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1, stream
        );
    }

    return cudaGetLastError();
}

} // namespace fcd
