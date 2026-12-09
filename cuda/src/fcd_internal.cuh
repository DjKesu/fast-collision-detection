#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace fcd {

static constexpr uint32_t INVALID_ID = 0xffffffffu;
static constexpr uint32_t CAND_STRIDE = 4u;
static constexpr uint32_t CAND_K = 4u;
static constexpr uint32_t HASH_SLOTS_VT = 8u;
static constexpr float LOCAL_CREASE_R2 = 0.0024f * 0.0024f;

struct StCudaParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t detectCount;
    uint32_t edgeProbePhase;
    float queryRadius;
    float invHashCell;      // 1.0f / max(queryRadius * 0.75f + avgEdgeLen * 0.65f, avgEdgeLen)
    uint32_t doHash;        // 0 = off-hash (check doHashFlag), 1 = hash (stride=1), 2 = hash + save prevPos (stride>1)
    uint32_t cflSlot;       // Ping-pong CFL slot (detectCount & 1)
    uint32_t forgetBuild;   // Non-zero when hashStride drops to 0: clear CFL & last-build state
};

// Per-step packed geometry (mirrors StFaceGeo / StEdgeGeo in StKnn.metal). st_pack_insert_hash_kernel
// rewrites both arrays on every detect step, so a candidate evaluation is one contiguous fetch
// (three or two 16-byte rows) instead of an index load followed by scattered position gathers.
// Each row's w lane carries a vertex id, bit-cast and never used as a number.
struct alignas(16) StFaceGeo { float4 a, b, c; };   // corner xyz | corner vertex id
struct alignas(16) StEdgeGeo { float4 p0, p1; };    // endpoint xyz | endpoint vertex id
static_assert(sizeof(StFaceGeo) == 48 && sizeof(StEdgeGeo) == 32, "ST-kNN geometry record layout");

struct alignas(16) BvhBounds {
    float loX, loY, loZ, _pad0;
    float hiX, hiY, hiZ, _pad1;
};
static_assert(sizeof(BvhBounds) == 32, "BvhBounds must be 32 bytes");

struct alignas(16) Bvh8Node {
    __half2 minX[4];
    __half2 minY[4];
    __half2 minZ[4];
    __half2 maxX[4];
    __half2 maxY[4];
    __half2 maxZ[4];
};
static_assert(sizeof(Bvh8Node) == 96, "Bvh8Node must be 96 bytes");

struct Bvh8CudaParams {
    uint32_t vertexCount;
    uint32_t primCount;
    uint32_t numLevels;
    uint32_t maxPairs;
    float queryRadius;
    float queryRadiusSq;
    float predictScale;
    uint32_t levelOffset[8];
    uint32_t levelCount[8];
};

struct Bvh8UpperParams {
    uint32_t startLevel;
    uint32_t faceInCount;
    uint32_t edgeInCount;
    uint32_t faceTgCount;
};

// ---------- Device vector helpers ----------
__device__ __forceinline__ float3 f3_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 f3_mul(float3 a, float s)  { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3 f3_fma(float3 a, float s, float3 b) {
    return make_float3(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z));
}
__device__ __forceinline__ float3 f3_min(float3 a, float3 b) { return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__device__ __forceinline__ float3 f3_max(float3 a, float3 b) { return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
__device__ __forceinline__ float  f3_dot(float3 a, float3 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z)); }
__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float3 readV3(const float* __restrict__ arr, uint32_t idx) {
    const uint32_t o = idx * 3u;
    return make_float3(__ldg(arr + o), __ldg(arr + o + 1u), __ldg(arr + o + 2u));
}
__device__ __forceinline__ void writeV3(float* __restrict__ arr, uint32_t idx, float3 p) {
    const uint32_t o = idx * 3u;
    arr[o] = p.x;
    arr[o + 1u] = p.y;
    arr[o + 2u] = p.z;
}
__device__ __forceinline__ float clamp01(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}

// Coincident corners reduce a face to one segment (or a point).
__device__ __forceinline__ bool collapsedTriDistSq(float3 a, float3 b, float3 c, float3 p, float& distSq) {
    const bool abCollapsed = a.x == b.x && a.y == b.y && a.z == b.z;
    const bool acCollapsed = a.x == c.x && a.y == c.y && a.z == c.z;
    const bool bcCollapsed = b.x == c.x && b.y == c.y && b.z == c.z;
    if (!abCollapsed && !acCollapsed && !bcCollapsed) return false;

    const float3 edge = f3_sub(abCollapsed ? c : b, a);
    const float3 ap = f3_sub(p, a);
    const float lenSq = f3_dot(edge, edge);
    const float t = lenSq > 0.0f ? clamp01(f3_dot(ap, edge) / lenSq) : 0.0f;
    const float3 diff = f3_fma(edge, -t, ap);
    distSq = f3_dot(diff, diff);
    return true;
}

// Warp-level prefix-sum compaction (requires full 32-lane warp arrival; blockDim.x must be a multiple of 32).
__device__ __forceinline__ void warpReserveSlots(
    uint32_t count,
    uint32_t* __restrict__ globalCounter,
    uint32_t& outBaseSlot
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t incl = count;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, offset);
        if (lane >= static_cast<uint32_t>(offset)) incl += n;
    }
    const uint32_t warpTotal = __shfl_sync(0xFFFFFFFFu, incl, 31);
    const uint32_t excl = incl - count;
    uint32_t warpBase = 0u;
    if (warpTotal > 0u) {
        if (lane == 0u) {
            warpBase = atomicAdd(globalCounter, warpTotal);
        }
        warpBase = __shfl_sync(0xFFFFFFFFu, warpBase, 0);
    }
    outBaseSlot = warpBase + excl;
}

// ---------- Kernel launchers ----------
cudaError_t launchStKnn(
    const StCudaParams& params,
    bool cflCheck,
    bool remap,
    bool compactTopo,
    const float* d_pos,
    float* d_stPos,
    const uint32_t* d_vertPerm,
    const uint32_t* d_facePerm,
    const uint32_t* d_edgePerm,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const void* d_vertGraph8,
    const void* d_vertAdj8,
    const void* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const void* d_edgeAdj8,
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
);

cudaError_t launchBvh8(
    const Bvh8CudaParams& faceU,
    const Bvh8CudaParams& edgeU,
    int bvhTopK,
    const float* d_pos,
    const float4* d_prevPos4,
    float4* d_pos4,
    float4* d_predPos4,
    uint32_t* d_fastFlag,
    const uint32_t* d_vertOrder,
    const uint4* d_faceVertsOrdered,
    const uint4* d_edgeVertsOrdered,
    const uint4* d_edgeChildMaxIDs,
    const uint4* d_vertAdj8,
    Bvh8Node* d_faceNodes,
    Bvh8Node* d_edgeNodes,
    BvhBounds* d_faceScratchA,
    BvhBounds* d_faceScratchB,
    BvhBounds* d_edgeScratchA,
    BvhBounds* d_edgeScratchB,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    uint32_t* d_prevVt,
    uint32_t* d_prevEe,
    cudaStream_t stream
);

struct GridHashCudaParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t numBlocks;
    float    invCellF;
    float    invCellE;
    float    queryRadiusSq;
    uint32_t pad0;
};

cudaError_t launchGridHash(
    const GridHashCudaParams& u,
    const float* d_pos,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint4* d_vertAdj8,
    uint32_t* d_faceHash,
    uint32_t* d_edgeHash,
    uint32_t* d_faceCounts,
    uint32_t* d_edgeCounts,
    uint32_t* d_faceOffsets,
    uint32_t* d_edgeOffsets,
    uint32_t* d_faceCursor,
    uint32_t* d_edgeCursor,
    uint32_t* d_faceBlockSums,
    uint32_t* d_edgeBlockSums,
    uint32_t* d_faceSorted,
    uint32_t* d_edgeSorted,
    uint32_t* d_counters,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    cudaStream_t stream
);

} // namespace fcd
