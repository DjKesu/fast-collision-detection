#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "collision_mesh.hpp"
#include "fcd_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define FCD_API
#else
#define FCD_API __attribute__((visibility("default")))
#endif

namespace fcd {

static inline bool cudaOk(cudaError_t err) {
    return err == cudaSuccess;
}

template <typename T>
static T* allocDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* uploadDevice(const std::vector<T>& data) {
    T* ptr = allocDevice<T>(data.size());
    if (!ptr) return nullptr;
    if (!data.empty()) {
        if (cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    }
    return ptr;
}

template <typename T>
static T* allocZeroDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, bytes) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

static void buildBvh8Layout(
    uint32_t count,
    uint32_t vertexCount,
    uint32_t maxPairs,
    float queryRadius,
    Bvh8CudaParams& outParams,
    uint32_t& outTotalNodes
) {
    std::memset(&outParams, 0, sizeof(outParams));
    uint32_t total = 0u;
    uint32_t cur = std::max<uint32_t>(1u, (count + 7u) / 8u);
    uint32_t lvl = 0u;
    while (true) {
        outParams.levelOffset[lvl] = total;
        outParams.levelCount[lvl] = cur;
        total += cur;
        ++lvl;
        if (cur == 1u || lvl >= 8u) break;
        cur = (cur + 7u) / 8u;
    }
    outParams.vertexCount = vertexCount;
    outParams.primCount = count;
    outParams.numLevels = lvl;
    outParams.maxPairs = maxPairs;
    outParams.queryRadius = queryRadius;
    outParams.queryRadiusSq = queryRadius * queryRadius;
    outTotalNodes = total;
}

class FastCollisionCudaEngine {
public:
    CollisionMesh mesh;
    FcdConfig config{};
    int bvhTopK = 4;
    uint32_t maxVtPairs = 0;
    uint32_t maxEePairs = 0;
    uint32_t hashBuckets = 16384;
    uint32_t stepCounter = 0;
    uint32_t bvhDetectCount = 0;
    uint32_t lastBvhDetectStep = 0;

    // Static topology buffers
    uint32_t* d_faces = nullptr;
    uint32_t* d_edges = nullptr;
    uint32_t* d_vertGraph8 = nullptr;
    uint4*    d_vertAdj8 = nullptr;
    uint32_t* d_faceAdj4 = nullptr;
    uint32_t* d_faceEdges = nullptr;
    uint32_t* d_edgeAdj8 = nullptr;
    uint32_t* d_vertFace2 = nullptr;

    // ST-kNN state buffers
    uint32_t* d_faceHashCount = nullptr;
    uint32_t* d_faceHashSlots = nullptr;
    StFaceGeo* d_stFaceGeo = nullptr;
    StEdgeGeo* d_stEdgeGeo = nullptr;
    uint32_t* d_vtCandA = nullptr;
    uint32_t* d_vtCandB = nullptr;
    uint32_t* d_eeCandA = nullptr;
    uint32_t* d_eeCandB = nullptr;
    uint32_t* d_vtRevA = nullptr;
    uint32_t* d_vtRevB = nullptr;
    uint32_t* d_eeRevA = nullptr;
    uint32_t* d_eeRevB = nullptr;
    float4*   d_stPrevPos4 = nullptr;
    // [0..1] ping-pong CFL refresh flags (indexed by cflSlot), [2] last build step, [3] last build 1/cell bits.
    uint32_t* d_stDoHashFlag = nullptr;
    bool      stHashStateMayBeSet = false;
    bool      stRemap = false;               // True when ST-kNN buffers are physically Morton-reindexed
    bool      stCompactTopo = false;         // True when ST-kNN adjacency/graph tables use int16_t signed deltas
    float*    d_stPos = nullptr;             // Non-null only when stRemap == true (Morton-gathered positions)
    uint32_t* d_stVertPerm = nullptr;        // Non-null only when stRemap == true (mortonV -> externalV)
    uint32_t* d_stFacePerm = nullptr;        // Non-null only when stRemap == true (mortonF -> externalF)
    uint32_t* d_stEdgePerm = nullptr;        // Non-null only when stRemap == true (mortonE -> externalE)
    // ST-kNN topology pointers (alias static mesh buffers when not remapped/compressed; freed only if distinct).
    uint32_t* d_stFaces = nullptr;
    uint32_t* d_stEdges = nullptr;
    uint32_t* d_stFaceEdges = nullptr;
    uint32_t* d_stVertFace2 = nullptr;
    void*     d_stVertAdj8 = nullptr;
    void*     d_stVertGraph8 = nullptr;
    void*     d_stFaceAdj4 = nullptr;
    void*     d_stEdgeAdj8 = nullptr;

    // BVH8 state buffers
    Bvh8CudaParams bvh8FaceU{};
    Bvh8CudaParams bvh8EdgeU{};
    uint4*    d_bvh8FaceVerts = nullptr;
    uint4*    d_bvh8EdgeVerts = nullptr;
    uint4*    d_bvh8EdgeChildMaxIDs = nullptr;
    uint32_t* d_bvh8VertOrder = nullptr;
    Bvh8Node* d_bvh8FaceNodes = nullptr;
    Bvh8Node* d_bvh8EdgeNodes = nullptr;
    float4*   d_bvh8Pos4A = nullptr;
    float4*   d_bvh8Pos4B = nullptr;
    float4*   d_bvh8PredPos4 = nullptr;
    uint32_t* d_bvh8FastFlag = nullptr;
    uint32_t* d_bvh8PrevVt = nullptr;
    uint32_t* d_bvh8PrevEe = nullptr;
    BvhBounds* d_bvh8FaceScratchA = nullptr;
    BvhBounds* d_bvh8FaceScratchB = nullptr;
    BvhBounds* d_bvh8EdgeScratchA = nullptr;
    BvhBounds* d_bvh8EdgeScratchB = nullptr;

    // GridHash state buffers
    uint32_t  gridBuckets = 16384;
    uint32_t* d_gridFaceHash = nullptr;
    uint32_t* d_gridEdgeHash = nullptr;
    uint32_t* d_gridFaceCount = nullptr;
    uint32_t* d_gridEdgeCount = nullptr;
    uint32_t* d_gridFaceOffset = nullptr;
    uint32_t* d_gridEdgeOffset = nullptr;
    uint32_t* d_gridFaceCursor = nullptr;
    uint32_t* d_gridEdgeCursor = nullptr;
    uint32_t* d_gridFaceBlockSums = nullptr;
    uint32_t* d_gridEdgeBlockSums = nullptr;
    uint32_t* d_gridFaceSorted = nullptr;
    uint32_t* d_gridEdgeSorted = nullptr;

    // Standalone synchronous buffers + stream + events
    float*    d_standalonePos = nullptr;
    float*    h_pinnedPos = nullptr;
    uint32_t* d_standaloneVtV = nullptr;
    uint32_t* d_standaloneVtF = nullptr;
    uint32_t* d_standaloneEe0 = nullptr;
    uint32_t* d_standaloneEe1 = nullptr;
    uint32_t* d_standaloneCounters = nullptr;
    uint32_t* h_pinnedCounters = nullptr;

    cudaStream_t stream = nullptr;
    cudaEvent_t evStart = nullptr;
    cudaEvent_t evStop = nullptr;
    bool valid = false;

    FastCollisionCudaEngine(
        const float* restPos,
        uint32_t vCount,
        const uint32_t* facesPtr,
        uint32_t fCount,
        const FcdConfig& cfg
    ) : mesh(restPos, vCount, facesPtr, fCount), config(cfg) {
        if (config.query_radius <= 0.0f) config.query_radius = 0.0075f;
        if (config.bvh_stride == 0u) config.bvh_stride = 1u;

        bvhTopK = std::min(16, std::max(4, static_cast<int>(4u * config.bvh_stride)));
        const uint32_t v = mesh.vertexCount;
        const uint32_t f = mesh.faceCount;
        const uint32_t e = mesh.edgeCount;
        // st-knn emits up to 4 pairs per query, bvh8 up to bvhTopK (>= 4). Size for the
        // larger regardless of the starting backend so fcd_set_backend can't overflow.
        const uint32_t pairsPerQuery = static_cast<uint32_t>(bvhTopK);
        maxVtPairs = config.max_vt_pairs > 0u ? config.max_vt_pairs : std::max<uint32_t>(64u, v * pairsPerQuery);
        maxEePairs = config.max_ee_pairs > 0u ? config.max_ee_pairs : std::max<uint32_t>(64u, e * pairsPerQuery);

        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) return;
        if (cudaStreamCreate(&stream) != cudaSuccess) return;
        if (cudaEventCreate(&evStart) != cudaSuccess) return;
        if (cudaEventCreate(&evStop) != cudaSuccess) return;

        // Upload static mesh topology
        d_faces      = uploadDevice(mesh.faces);
        d_edges      = uploadDevice(mesh.edges);
        d_vertGraph8 = uploadDevice(mesh.vertGraph8);
        d_faceAdj4   = uploadDevice(mesh.faceAdj4);
        d_faceEdges  = uploadDevice(mesh.faceEdges);
        d_edgeAdj8   = uploadDevice(mesh.edgeAdj8);
        d_vertFace2  = uploadDevice(mesh.vertFace2);

        std::vector<uint4> vertAdj4(static_cast<size_t>(v) * 2);
        for (uint32_t i = 0; i < v; ++i) {
            const size_t base = static_cast<size_t>(i) * 8;
            vertAdj4[static_cast<size_t>(i) * 2 + 0] = make_uint4(
                mesh.vertAdj8[base + 0], mesh.vertAdj8[base + 1],
                mesh.vertAdj8[base + 2], mesh.vertAdj8[base + 3]);
            vertAdj4[static_cast<size_t>(i) * 2 + 1] = make_uint4(
                mesh.vertAdj8[base + 4], mesh.vertAdj8[base + 5],
                mesh.vertAdj8[base + 6], mesh.vertAdj8[base + 7]);
        }
        d_vertAdj8 = uploadDevice(vertAdj4);

        // ST-kNN buffers (face-only spatial hash: keep 16K floor for wide-face filing and cap at 64K to keep the table L2-resident)
        uint32_t hb = 16384u;
        while (hb < std::max(f, e) && hb < 65536u) hb <<= 1u;
        hashBuckets = hb;

        d_faceHashCount = allocZeroDevice<uint32_t>(hb);
        d_faceHashSlots = allocZeroDevice<uint32_t>(static_cast<size_t>(hb) * 8u);
        // Per-step packed geometry: 48 bytes per face, 32 per edge (StFaceGeo / StEdgeGeo). Every
        // ST-kNN step rewrites all of it before reading, so it is left uninitialised.
        d_stFaceGeo     = allocDevice<StFaceGeo>(std::max<uint32_t>(1u, f));
        d_stEdgeGeo     = allocDevice<StEdgeGeo>(std::max<uint32_t>(1u, e));
        d_vtCandA       = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(v) * 4u));
        d_vtCandB       = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(v) * 4u));
        d_eeCandA       = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(e) * 4u));
        d_eeCandB       = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(e) * 4u));
        d_vtRevA        = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(v) * 4u));
        d_vtRevB        = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(v) * 4u));
        d_eeRevA        = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(e) * 4u));
        d_eeRevB        = allocDevice<uint32_t>(std::max<size_t>(1, static_cast<size_t>(e) * 4u));
        d_stPrevPos4    = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        // [0..1] ping-pong CFL refresh flags (indexed by cflSlot), [2] last build step, [3] last build 1/cell bits.
        d_stDoHashFlag  = allocZeroDevice<uint32_t>(4);

        // Adaptive 30-bit Morton re-indexing for spatially incoherent (ID-shuffled / unstructured)
        // single-scale meshes. Coherent meshes reuse input arrays directly with zero overhead;
        // heterogeneous multi-scale meshes (a non-trivial fraction of edges > 2.5x avgEdgeLen)
        // also skip remapping so long-edge faces remain distributed across warps rather than clustering.
        const float longEdgeThresh = mesh.avgEdgeLen * 2.5f;
        const float longEdgeThreshSq = longEdgeThresh * longEdgeThresh;
        const auto& rp = mesh.restPositions;
        double edgeSpanSum = 0.0;
        uint32_t longEdgeCount = 0u;
        for (uint32_t i = 0; i < e; ++i) {
            const uint32_t a = mesh.edges[i * 2u];
            const uint32_t b = mesh.edges[i * 2u + 1u];
            edgeSpanSum += static_cast<double>(std::llabs(static_cast<int64_t>(a) - static_cast<int64_t>(b)));
            const float dx = rp[a * 3u] - rp[b * 3u];
            const float dy = rp[a * 3u + 1u] - rp[b * 3u + 1u];
            const float dz = rp[a * 3u + 2u] - rp[b * 3u + 2u];
            if (dx * dx + dy * dy + dz * dz > longEdgeThreshSq) {
                ++longEdgeCount;
            }
        }
        const double avgEdgeSpan = (e > 0u) ? (edgeSpanSum / static_cast<double>(e)) : 0.0;
        const bool multiScale = (e > 0u) && (static_cast<uint64_t>(longEdgeCount) * 100ull >= static_cast<uint64_t>(e));
        const bool incoherent = (v >= 1024u) && !multiScale && (avgEdgeSpan > 4.0 * std::sqrt(static_cast<double>(v)));
        stRemap = incoherent;

        std::vector<uint32_t> remappedVertAdj8;
        std::vector<uint32_t> remappedVertGraph8;
        std::vector<uint32_t> remappedFaceAdj4;
        std::vector<uint32_t> remappedEdgeAdj8;
        const std::vector<uint32_t>* workVertAdj8   = &mesh.vertAdj8;
        const std::vector<uint32_t>* workVertGraph8 = &mesh.vertGraph8;
        const std::vector<uint32_t>* workFaceAdj4   = &mesh.faceAdj4;
        const std::vector<uint32_t>* workEdgeAdj8   = &mesh.edgeAdj8;

        if (incoherent) {
            auto expandBits = [](uint32_t x0) -> uint32_t {
                uint32_t x = x0 & 0x3FFu;
                x = (x | (x << 16u)) & 0x030000FFu;
                x = (x | (x << 8u))  & 0x0300F00Fu;
                x = (x | (x << 4u))  & 0x030C30C3u;
                x = (x | (x << 2u))  & 0x09249249u;
                return x;
            };
            auto morton3D = [&](float x, float y, float z) -> uint32_t {
                const uint32_t ix = static_cast<uint32_t>(std::min(std::max(x * 1023.0f, 0.0f), 1023.0f));
                const uint32_t iy = static_cast<uint32_t>(std::min(std::max(y * 1023.0f, 0.0f), 1023.0f));
                const uint32_t iz = static_cast<uint32_t>(std::min(std::max(z * 1023.0f, 0.0f), 1023.0f));
                return (expandBits(ix) << 2u) | (expandBits(iy) << 1u) | expandBits(iz);
            };
            float minX = std::numeric_limits<float>::max(), minY = minX, minZ = minX;
            float maxX = -std::numeric_limits<float>::max(), maxY = maxX, maxZ = maxX;
            for (uint32_t i = 0; i < v; ++i) {
                const float x = rp[i * 3u], y = rp[i * 3u + 1u], z = rp[i * 3u + 2u];
                if (x < minX) minX = x; if (x > maxX) maxX = x;
                if (y < minY) minY = y; if (y > maxY) maxY = y;
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
            }
            const float invX = 1.0f / std::max(maxX - minX, 1.0e-6f);
            const float invY = 1.0f / std::max(maxY - minY, 1.0e-6f);
            const float invZ = 1.0f / std::max(maxZ - minZ, 1.0e-6f);

            // Sort by (componentId, mortonCode) so disconnected components stay contiguous in memory.
            std::vector<std::pair<uint64_t, uint32_t>> vKeys(v);
            for (uint32_t i = 0; i < v; ++i) {
                const uint32_t code = morton3D((rp[i * 3u] - minX) * invX, (rp[i * 3u + 1u] - minY) * invY, (rp[i * 3u + 2u] - minZ) * invZ);
                vKeys[i] = { (static_cast<uint64_t>(mesh.compIds[i]) << 32u) | code, i };
            }
            std::stable_sort(vKeys.begin(), vKeys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<uint32_t> vPerm(v), vInv(v);
            for (uint32_t newId = 0; newId < v; ++newId) {
                vPerm[newId] = vKeys[newId].second;
                vInv[vPerm[newId]] = newId;
            }

            std::vector<std::pair<uint64_t, uint32_t>> fKeys(f);
            for (uint32_t i = 0; i < f; ++i) {
                const uint32_t a = mesh.faces[i * 3u], b = mesh.faces[i * 3u + 1u], c = mesh.faces[i * 3u + 2u];
                const float cx = (rp[a * 3u] + rp[b * 3u] + rp[c * 3u]) * (1.0f / 3.0f);
                const float cy = (rp[a * 3u + 1u] + rp[b * 3u + 1u] + rp[c * 3u + 1u]) * (1.0f / 3.0f);
                const float cz = (rp[a * 3u + 2u] + rp[b * 3u + 2u] + rp[c * 3u + 2u]) * (1.0f / 3.0f);
                const uint32_t code = morton3D((cx - minX) * invX, (cy - minY) * invY, (cz - minZ) * invZ);
                fKeys[i] = { (static_cast<uint64_t>(mesh.compIds[a]) << 32u) | code, i };
            }
            std::stable_sort(fKeys.begin(), fKeys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<uint32_t> fPerm(f), fInv(f);
            for (uint32_t newId = 0; newId < f; ++newId) {
                fPerm[newId] = fKeys[newId].second;
                fInv[fPerm[newId]] = newId;
            }

            std::vector<std::pair<uint64_t, uint32_t>> eKeys(e);
            for (uint32_t i = 0; i < e; ++i) {
                const uint32_t a = mesh.edges[i * 2u], b = mesh.edges[i * 2u + 1u];
                const float mx = 0.5f * (rp[a * 3u] + rp[b * 3u]);
                const float my = 0.5f * (rp[a * 3u + 1u] + rp[b * 3u + 1u]);
                const float mz = 0.5f * (rp[a * 3u + 2u] + rp[b * 3u + 2u]);
                const uint32_t code = morton3D((mx - minX) * invX, (my - minY) * invY, (mz - minZ) * invZ);
                eKeys[i] = { (static_cast<uint64_t>(mesh.compIds[a]) << 32u) | code, i };
            }
            std::stable_sort(eKeys.begin(), eKeys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<uint32_t> ePerm(e), eInv(e);
            for (uint32_t newId = 0; newId < e; ++newId) {
                ePerm[newId] = eKeys[newId].second;
                eInv[ePerm[newId]] = newId;
            }

            auto remapTable = [](const std::vector<uint32_t>& src, const std::vector<uint32_t>& perm,
                                 const std::vector<uint32_t>& valInv, size_t stride) -> std::vector<uint32_t> {
                const size_t n = perm.size();
                std::vector<uint32_t> dst(n * stride, INVALID_ID);
                for (size_t newI = 0; newI < n; ++newI) {
                    const size_t sBase = static_cast<size_t>(perm[newI]) * stride;
                    const size_t dBase = newI * stride;
                    for (size_t k = 0; k < stride; ++k) {
                        const uint32_t val = src[sBase + k];
                        if (val != INVALID_ID) dst[dBase + k] = valInv[val];
                    }
                }
                return dst;
            };

            const auto mFaces     = remapTable(mesh.faces,      fPerm, vInv, 3);
            const auto mEdges     = remapTable(mesh.edges,      ePerm, vInv, 2);
            const auto mFaceEdges = remapTable(mesh.faceEdges,  fPerm, eInv, 3);
            const auto mVertFace2 = remapTable(mesh.vertFace2,  vPerm, fInv, 2);
            remappedVertAdj8      = remapTable(mesh.vertAdj8,   vPerm, vInv, 8);
            remappedVertGraph8    = remapTable(mesh.vertGraph8, vPerm, vInv, 8);
            remappedFaceAdj4      = remapTable(mesh.faceAdj4,   fPerm, fInv, 4);
            remappedEdgeAdj8      = remapTable(mesh.edgeAdj8,   ePerm, eInv, 8);
            workVertAdj8          = &remappedVertAdj8;
            workVertGraph8        = &remappedVertGraph8;
            workFaceAdj4          = &remappedFaceAdj4;
            workEdgeAdj8          = &remappedEdgeAdj8;

            d_stPos       = allocZeroDevice<float>(std::max<size_t>(1, static_cast<size_t>(v) * 3u));
            d_stVertPerm  = uploadDevice(vPerm);
            d_stFacePerm  = uploadDevice(fPerm);
            d_stEdgePerm  = uploadDevice(ePerm);
            d_stFaces     = uploadDevice(mFaces);
            d_stEdges     = uploadDevice(mEdges);
            d_stFaceEdges = uploadDevice(mFaceEdges);
            d_stVertFace2 = uploadDevice(mVertFace2);
        } else {
            d_stFaces     = d_faces;
            d_stEdges     = d_edges;
            d_stFaceEdges = d_faceEdges;
            d_stVertFace2 = d_vertFace2;
        }

        // Compact 16-bit delta-encoded topology tables: halves vertAdj8, vertGraph8, faceAdj4, and
        // edgeAdj8 memory footprint with bit-exact decoding (INT16_MIN sentinel for INVALID_ID);
        // automatic 32-bit fallback if any delta exceeds +-32,767.
        auto tryPackDelta16 = [](const std::vector<uint32_t>& src, uint32_t count, size_t stride,
                                 std::vector<int16_t>& dst) -> bool {
            dst.assign(std::max<size_t>(1, static_cast<size_t>(count) * stride), static_cast<int16_t>(-32768));
            for (uint32_t i = 0; i < count; ++i) {
                const size_t base = static_cast<size_t>(i) * stride;
                for (size_t k = 0; k < stride; ++k) {
                    const uint32_t val = src[base + k];
                    if (val == INVALID_ID) continue;
                    const int64_t diff = static_cast<int64_t>(val) - static_cast<int64_t>(i);
                    if (diff < -32767 || diff > 32767) return false;
                    dst[base + k] = static_cast<int16_t>(diff);
                }
            }
            return true;
        };
        std::vector<int16_t> va16, vg16, fa16, ea16;
        if (tryPackDelta16(*workVertAdj8, v, 8, va16) &&
            tryPackDelta16(*workVertGraph8, v, 8, vg16) &&
            tryPackDelta16(*workFaceAdj4, f, 4, fa16) &&
            tryPackDelta16(*workEdgeAdj8, e, 8, ea16)) {
            stCompactTopo  = true;
            d_stVertAdj8   = uploadDevice(va16);
            d_stVertGraph8 = uploadDevice(vg16);
            d_stFaceAdj4   = uploadDevice(fa16);
            d_stEdgeAdj8   = uploadDevice(ea16);
        } else {
            stCompactTopo  = false;
            d_stVertAdj8   = incoherent ? static_cast<void*>(uploadDevice(*workVertAdj8))   : static_cast<void*>(d_vertAdj8);
            d_stVertGraph8 = incoherent ? static_cast<void*>(uploadDevice(*workVertGraph8)) : static_cast<void*>(d_vertGraph8);
            d_stFaceAdj4   = incoherent ? static_cast<void*>(uploadDevice(*workFaceAdj4))   : static_cast<void*>(d_faceAdj4);
            d_stEdgeAdj8   = incoherent ? static_cast<void*>(uploadDevice(*workEdgeAdj8))   : static_cast<void*>(d_edgeAdj8);
        }

        // BVH8 layout + component-aware spatial-median ordering
        uint32_t fTotalNodes = 1u, eTotalNodes = 1u;
        buildBvh8Layout(f, v, maxVtPairs, config.query_radius, bvh8FaceU, fTotalNodes);
        buildBvh8Layout(e, v, maxEePairs, config.query_radius, bvh8EdgeU, eTotalNodes);

        std::vector<Vec3f> vertCentroids(v);
        for (uint32_t i = 0; i < v; ++i) {
            vertCentroids[i] = { mesh.restPositions[i * 3 + 0], mesh.restPositions[i * 3 + 1], mesh.restPositions[i * 3 + 2] };
        }
        std::vector<Vec3f> faceCentroids(f);
        std::vector<uint32_t> faceComps(f);
        for (uint32_t i = 0; i < f; ++i) {
            const uint32_t a = mesh.faces[i * 3 + 0], b = mesh.faces[i * 3 + 1], c = mesh.faces[i * 3 + 2];
            faceCentroids[i] = {
                (vertCentroids[a].x + vertCentroids[b].x + vertCentroids[c].x) * (1.0f / 3.0f),
                (vertCentroids[a].y + vertCentroids[b].y + vertCentroids[c].y) * (1.0f / 3.0f),
                (vertCentroids[a].z + vertCentroids[b].z + vertCentroids[c].z) * (1.0f / 3.0f)
            };
            faceComps[i] = mesh.compIds[a];
        }
        std::vector<Vec3f> edgeCentroids(e);
        std::vector<uint32_t> edgeComps(e);
        for (uint32_t i = 0; i < e; ++i) {
            const uint32_t a = mesh.edges[i * 2 + 0], b = mesh.edges[i * 2 + 1];
            edgeCentroids[i] = {
                (vertCentroids[a].x + vertCentroids[b].x) * 0.5f,
                (vertCentroids[a].y + vertCentroids[b].y) * 0.5f,
                (vertCentroids[a].z + vertCentroids[b].z) * 0.5f
            };
            edgeComps[i] = mesh.compIds[a];
        }

        const auto faceOrder = CollisionMesh::buildBvh8Order(faceCentroids, faceComps, static_cast<int>(bvh8FaceU.numLevels));
        std::vector<uint4> faceVerts(f);
        for (uint32_t k = 0; k < f; ++k) {
            const uint32_t fid = faceOrder[k];
            faceVerts[k] = make_uint4(mesh.faces[fid * 3 + 0], mesh.faces[fid * 3 + 1], mesh.faces[fid * 3 + 2], fid);
        }
        const auto edgeOrder = CollisionMesh::buildBvh8Order(edgeCentroids, edgeComps, static_cast<int>(bvh8EdgeU.numLevels));
        // Append two uint4s per leaf storing the 8 original edge IDs (0-padded; 0 can never own > origE).
        const uint32_t idVectors = 2u * bvh8EdgeU.levelCount[0];
        std::vector<uint4> edgeVerts(static_cast<size_t>(e) + idVectors, make_uint4(0u, 0u, 0u, 0u));
        std::vector<uint32_t> slotForEdge(e);
        for (uint32_t k = 0; k < e; ++k) {
            const uint32_t eid = edgeOrder[k];
            slotForEdge[eid] = k;
            edgeVerts[k] = make_uint4(mesh.edges[eid * 2 + 0], mesh.edges[eid * 2 + 1], eid, 0u);
            uint4& idVec = edgeVerts[static_cast<size_t>(e) + (k >> 2u)];
            switch (k & 3u) {
                case 0u: idVec.x = eid; break;
                case 1u: idVec.y = eid; break;
                case 2u: idVec.z = eid; break;
                default: idVec.w = eid; break;
            }
        }
        // Earliest BVH slot containing a higher mesh edge ID (same layout as Metal).
        uint32_t firstCandidate = e;
        for (auto it = slotForEdge.rbegin(); it != slotForEdge.rend(); ++it) {
            const uint32_t slot = *it;
            edgeVerts[slot].w = firstCandidate;
            firstCandidate = std::min(firstCandidate, slot);
        }
        // Per-internal-node max original edge ID for each of its 8 children (PR #41 parity with Metal).
        std::vector<uint32_t> childMaxFlat;
        {
            std::vector<uint32_t> curMax(edgeOrder.begin(), edgeOrder.end());
            for (uint32_t lvl = 1u; lvl < bvh8EdgeU.numLevels; ++lvl) {
                std::vector<uint32_t> nextMax(bvh8EdgeU.levelCount[lvl - 1u], 0u);
                for (size_t slot = 0; slot < curMax.size(); ++slot) {
                    const size_t parent = slot >> 3u;
                    if (curMax[slot] > nextMax[parent]) nextMax[parent] = curMax[slot];
                }
                childMaxFlat.insert(childMaxFlat.end(), nextMax.begin(), nextMax.end());
                const size_t pad = static_cast<size_t>(8u) * bvh8EdgeU.levelCount[lvl] - nextMax.size();
                childMaxFlat.insert(childMaxFlat.end(), pad, 0u);
                curMax.swap(nextMax);
            }
        }
        const size_t childMaxVecs = std::max<size_t>(1u, (childMaxFlat.size() + 3u) / 4u);
        std::vector<uint4> edgeChildMaxIDs(childMaxVecs, make_uint4(0u, 0u, 0u, 0u));
        for (size_t i = 0; i < childMaxFlat.size(); ++i) {
            uint4& v4 = edgeChildMaxIDs[i >> 2u];
            switch (i & 3u) {
                case 0u: v4.x = childMaxFlat[i]; break;
                case 1u: v4.y = childMaxFlat[i]; break;
                case 2u: v4.z = childMaxFlat[i]; break;
                default: v4.w = childMaxFlat[i]; break;
            }
        }
        const int vOrderLevels = std::max(1, static_cast<int>(std::ceil(std::log(static_cast<double>(std::max<uint32_t>(1u, (v + 7u) / 8u))) / std::log(8.0))) + 1);
        const auto vertOrder = CollisionMesh::buildBvh8Order(vertCentroids, mesh.compIds, vOrderLevels);

        d_bvh8FaceVerts = uploadDevice(faceVerts);
        d_bvh8EdgeVerts = uploadDevice(edgeVerts);
        d_bvh8EdgeChildMaxIDs = uploadDevice(edgeChildMaxIDs);
        d_bvh8VertOrder = uploadDevice(vertOrder);
        d_bvh8FaceNodes = allocZeroDevice<Bvh8Node>(std::max<uint32_t>(1u, fTotalNodes));
        d_bvh8EdgeNodes = allocZeroDevice<Bvh8Node>(std::max<uint32_t>(1u, eTotalNodes));
        d_bvh8Pos4A     = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8Pos4B     = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8PredPos4  = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8FastFlag  = allocZeroDevice<uint32_t>(1);
        d_bvh8PrevVt    = allocZeroDevice<uint32_t>(std::max<size_t>(1u, static_cast<size_t>(v) * bvhTopK));
        d_bvh8PrevEe    = allocZeroDevice<uint32_t>(std::max<size_t>(1u, static_cast<size_t>(e) * bvhTopK));

        const uint32_t fScratchA = std::max<uint32_t>(1u, (f + 511u) / 512u);
        const uint32_t fScratchB = std::max<uint32_t>(1u, (fScratchA + 511u) / 512u);
        const uint32_t eScratchA = std::max<uint32_t>(1u, (e + 511u) / 512u);
        const uint32_t eScratchB = std::max<uint32_t>(1u, (eScratchA + 511u) / 512u);
        d_bvh8FaceScratchA = allocZeroDevice<BvhBounds>(fScratchA);
        d_bvh8FaceScratchB = allocZeroDevice<BvhBounds>(fScratchB);
        d_bvh8EdgeScratchA = allocZeroDevice<BvhBounds>(eScratchA);
        d_bvh8EdgeScratchB = allocZeroDevice<BvhBounds>(eScratchB);

        // GridHash buffers (exact counting-sort spatial hash)
        gridBuckets = (std::max(f, e) <= 16384u) ? 16384u : 65536u;
        const uint32_t gridBlocks = gridBuckets / 256u;
        d_gridFaceHash      = allocZeroDevice<uint32_t>(std::max<size_t>(1, f));
        d_gridEdgeHash      = allocZeroDevice<uint32_t>(std::max<size_t>(1, e));
        d_gridFaceCount     = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeCount     = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceOffset    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeOffset    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceCursor    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeCursor    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceBlockSums = allocZeroDevice<uint32_t>(std::max<size_t>(1, gridBlocks));
        d_gridEdgeBlockSums = allocZeroDevice<uint32_t>(std::max<size_t>(1, gridBlocks));
        d_gridFaceSorted    = allocZeroDevice<uint32_t>(std::max<size_t>(1, f));
        d_gridEdgeSorted    = allocZeroDevice<uint32_t>(std::max<size_t>(1, e));

        // Standalone buffers
        d_standalonePos      = uploadDevice(mesh.restPositions);
        cudaHostAlloc(&h_pinnedPos, std::max<size_t>(16, static_cast<size_t>(v) * 3u * sizeof(float)), cudaHostAllocDefault);
        d_standaloneVtV      = allocZeroDevice<uint32_t>(maxVtPairs);
        d_standaloneVtF      = allocZeroDevice<uint32_t>(maxVtPairs);
        d_standaloneEe0      = allocZeroDevice<uint32_t>(maxEePairs);
        d_standaloneEe1      = allocZeroDevice<uint32_t>(maxEePairs);
        d_standaloneCounters = allocZeroDevice<uint32_t>(16);
        cudaHostAlloc(&h_pinnedCounters, 16 * sizeof(uint32_t), cudaHostAllocDefault);

        if (!d_faces || !d_edges || !d_vertGraph8 || !d_vertAdj8 || !d_faceAdj4 ||
            !d_faceEdges || !d_edgeAdj8 || !d_vertFace2 || !d_faceHashCount || !d_faceHashSlots ||
            !d_stFaceGeo || !d_stEdgeGeo ||
            !d_vtCandA || !d_vtCandB || !d_eeCandA || !d_eeCandB ||
            !d_vtRevA || !d_vtRevB || !d_eeRevA || !d_eeRevB ||
            !d_stPrevPos4 || !d_stDoHashFlag ||
            !d_stFaces || !d_stEdges || !d_stFaceEdges || !d_stVertFace2 ||
            !d_stVertAdj8 || !d_stVertGraph8 || !d_stFaceAdj4 || !d_stEdgeAdj8 ||
            (stRemap && (!d_stPos || !d_stVertPerm || !d_stFacePerm || !d_stEdgePerm)) ||
            !d_bvh8FaceVerts || !d_bvh8EdgeVerts || !d_bvh8VertOrder ||
            !d_bvh8FaceNodes || !d_bvh8EdgeNodes ||
            !d_bvh8Pos4A || !d_bvh8Pos4B || !d_bvh8PredPos4 || !d_bvh8FastFlag ||
            !d_bvh8PrevVt || !d_bvh8PrevEe ||
            !d_bvh8FaceScratchA || !d_bvh8FaceScratchB ||
            !d_bvh8EdgeScratchA || !d_bvh8EdgeScratchB ||
            !d_gridFaceHash || !d_gridEdgeHash ||
            !d_gridFaceCount || !d_gridEdgeCount ||
            !d_gridFaceOffset || !d_gridEdgeOffset ||
            !d_gridFaceCursor || !d_gridEdgeCursor ||
            !d_gridFaceBlockSums || !d_gridEdgeBlockSums ||
            !d_gridFaceSorted || !d_gridEdgeSorted ||
            !d_standalonePos || !h_pinnedPos || !d_standaloneVtV || !d_standaloneVtF ||
            !d_standaloneEe0 || !d_standaloneEe1 || !d_standaloneCounters ||
            !h_pinnedCounters) {
            return;
        }

        reset();
        valid = true;
    }

    ~FastCollisionCudaEngine() {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(d_faces);
        cudaFree(d_edges);
        cudaFree(d_vertGraph8);
        cudaFree(d_vertAdj8);
        cudaFree(d_faceAdj4);
        cudaFree(d_faceEdges);
        cudaFree(d_edgeAdj8);
        cudaFree(d_vertFace2);
        cudaFree(d_faceHashCount);
        cudaFree(d_faceHashSlots);
        cudaFree(d_stFaceGeo);
        cudaFree(d_stEdgeGeo);
        cudaFree(d_vtCandA);
        cudaFree(d_vtCandB);
        cudaFree(d_eeCandA);
        cudaFree(d_eeCandB);
        cudaFree(d_vtRevA);
        cudaFree(d_vtRevB);
        cudaFree(d_eeRevA);
        cudaFree(d_eeRevB);
        cudaFree(d_stPrevPos4);
        cudaFree(d_stDoHashFlag);
        cudaFree(d_stPos);
        cudaFree(d_stVertPerm);
        cudaFree(d_stFacePerm);
        cudaFree(d_stEdgePerm);
        if (d_stFaces && d_stFaces != d_faces) cudaFree(d_stFaces);
        if (d_stEdges && d_stEdges != d_edges) cudaFree(d_stEdges);
        if (d_stFaceEdges && d_stFaceEdges != d_faceEdges) cudaFree(d_stFaceEdges);
        if (d_stVertFace2 && d_stVertFace2 != d_vertFace2) cudaFree(d_stVertFace2);
        if (d_stVertAdj8 && d_stVertAdj8 != static_cast<void*>(d_vertAdj8)) cudaFree(d_stVertAdj8);
        if (d_stVertGraph8 && d_stVertGraph8 != static_cast<void*>(d_vertGraph8)) cudaFree(d_stVertGraph8);
        if (d_stFaceAdj4 && d_stFaceAdj4 != static_cast<void*>(d_faceAdj4)) cudaFree(d_stFaceAdj4);
        if (d_stEdgeAdj8 && d_stEdgeAdj8 != static_cast<void*>(d_edgeAdj8)) cudaFree(d_stEdgeAdj8);
        cudaFree(d_bvh8FaceVerts);
        cudaFree(d_bvh8EdgeVerts);
        cudaFree(d_bvh8EdgeChildMaxIDs);
        cudaFree(d_bvh8VertOrder);
        cudaFree(d_bvh8FaceNodes);
        cudaFree(d_bvh8EdgeNodes);
        cudaFree(d_bvh8Pos4A);
        cudaFree(d_bvh8Pos4B);
        cudaFree(d_bvh8PredPos4);
        cudaFree(d_bvh8FastFlag);
        cudaFree(d_bvh8PrevVt);
        cudaFree(d_bvh8PrevEe);
        cudaFree(d_bvh8FaceScratchA);
        cudaFree(d_bvh8FaceScratchB);
        cudaFree(d_bvh8EdgeScratchA);
        cudaFree(d_bvh8EdgeScratchB);
        cudaFree(d_gridFaceHash);
        cudaFree(d_gridEdgeHash);
        cudaFree(d_gridFaceCount);
        cudaFree(d_gridEdgeCount);
        cudaFree(d_gridFaceOffset);
        cudaFree(d_gridEdgeOffset);
        cudaFree(d_gridFaceCursor);
        cudaFree(d_gridEdgeCursor);
        cudaFree(d_gridFaceBlockSums);
        cudaFree(d_gridEdgeBlockSums);
        cudaFree(d_gridFaceSorted);
        cudaFree(d_gridEdgeSorted);
        cudaFree(d_standalonePos);
        cudaFree(d_standaloneVtV);
        cudaFree(d_standaloneVtF);
        cudaFree(d_standaloneEe0);
        cudaFree(d_standaloneEe1);
        cudaFree(d_standaloneCounters);
        if (h_pinnedPos) cudaFreeHost(h_pinnedPos);
        if (h_pinnedCounters) cudaFreeHost(h_pinnedCounters);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
        if (stream) cudaStreamDestroy(stream);
    }

    void reset() {
        const size_t vtBytes = std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount) * 4u) * sizeof(uint32_t);
        const size_t eeBytes = std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount) * 4u) * sizeof(uint32_t);
        cudaMemsetAsync(d_vtCandA, 0xFF, vtBytes, stream);
        cudaMemsetAsync(d_vtCandB, 0xFF, vtBytes, stream);
        cudaMemsetAsync(d_eeCandA, 0xFF, eeBytes, stream);
        cudaMemsetAsync(d_eeCandB, 0xFF, eeBytes, stream);
        cudaMemsetAsync(d_vtRevA, 0xFF, vtBytes, stream);
        cudaMemsetAsync(d_vtRevB, 0xFF, vtBytes, stream);
        cudaMemsetAsync(d_eeRevA, 0xFF, eeBytes, stream);
        cudaMemsetAsync(d_eeRevB, 0xFF, eeBytes, stream);
        cudaMemsetAsync(d_standaloneCounters, 0, 2 * sizeof(uint32_t), stream);
        cudaMemsetAsync(d_bvh8FastFlag, 0, sizeof(uint32_t), stream);
        cudaMemsetAsync(d_stDoHashFlag, 0, 4 * sizeof(uint32_t), stream);
        stHashStateMayBeSet = false;
        cudaStreamSynchronize(stream);
        h_pinnedCounters[0] = 0u;
        h_pinnedCounters[1] = 0u;
        stepCounter = 0u;
        bvhDetectCount = 0u;
        if (d_bvh8PrevVt && d_bvh8PrevEe) {
            cudaMemsetAsync(d_bvh8PrevVt, 0xFF, static_cast<size_t>(mesh.vertexCount) * bvhTopK * sizeof(uint32_t), stream);
            cudaMemsetAsync(d_bvh8PrevEe, 0xFF, static_cast<size_t>(mesh.edgeCount) * bvhTopK * sizeof(uint32_t), stream);
            cudaStreamSynchronize(stream);
        }
    }

    int32_t encodeDetect(
        const float* d_pos,
        float queryRadius,
        uint32_t* d_vtV,
        uint32_t* d_vtF,
        uint32_t* d_ee0,
        uint32_t* d_ee1,
        uint32_t* d_counters,
        uint32_t overrideMaxVt,
        uint32_t overrideMaxEe,
        cudaStream_t targetStream
    ) {
        const float qR = (queryRadius > 0.0f) ? queryRadius : config.query_radius;
        const uint32_t maxVt = (overrideMaxVt > 0u) ? overrideMaxVt : maxVtPairs;
        const uint32_t maxEe = (overrideMaxEe > 0u) ? overrideMaxEe : maxEePairs;

        if (config.backend == FCD_BACKEND_BVH8) {
            const uint32_t stride = std::max<uint32_t>(1u, config.bvh_stride);
            const uint32_t step = stepCounter;
            const bool doBvh = (step % stride) == 0u;
            ++stepCounter;
            if (!doBvh) return 0;

            // Extrapolate from the previous BVH8 detection only when it ran exactly one stride ago.
            // After a detour through another backend its saved positions are many steps old,
            // so this detection starts cold like the first one.
            if (bvhDetectCount > 0u && step - lastBvhDetectStep != stride) {
                bvhDetectCount = 0u;
            }
            lastBvhDetectStep = step;

            const uint32_t curBvhDetect = bvhDetectCount++;
            const bool bvhPing = (curBvhDetect & 1u) == 0u;
            float4* curPos4 = bvhPing ? d_bvh8Pos4A : d_bvh8Pos4B;
            const float4* prevPos4 = bvhPing ? d_bvh8Pos4B : d_bvh8Pos4A;
            const float predictScale = (stride > 1u && curBvhDetect > 0u)
                ? (0.5f * static_cast<float>(stride - 1u) / static_cast<float>(stride))
                : 0.0f;

            bvh8FaceU.queryRadius = qR;
            bvh8FaceU.queryRadiusSq = qR * qR;
            bvh8FaceU.predictScale = predictScale;
            bvh8FaceU.maxPairs = maxVt;
            bvh8EdgeU.queryRadius = qR;
            bvh8EdgeU.queryRadiusSq = qR * qR;
            bvh8EdgeU.predictScale = predictScale;
            bvh8EdgeU.maxPairs = maxEe;

            const cudaError_t err = launchBvh8(
                bvh8FaceU, bvh8EdgeU, bvhTopK,
                d_pos, prevPos4, curPos4, d_bvh8PredPos4, d_bvh8FastFlag, d_bvh8VertOrder,
                d_bvh8FaceVerts, d_bvh8EdgeVerts, d_bvh8EdgeChildMaxIDs, d_vertAdj8,
                d_bvh8FaceNodes, d_bvh8EdgeNodes,
                d_bvh8FaceScratchA, d_bvh8FaceScratchB,
                d_bvh8EdgeScratchA, d_bvh8EdgeScratchB,
                d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
                d_bvh8PrevVt, d_bvh8PrevEe,
                targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        if (config.backend == FCD_BACKEND_MESHLET_KNN) {
            return -1; // meshlet-knn is currently Metal-only
        }

        if (config.backend == FCD_BACKEND_GRID_HASH) {
            ++stepCounter;
            GridHashCudaParams gridU{};
            gridU.vertexCount   = mesh.vertexCount;
            gridU.faceCount     = mesh.faceCount;
            gridU.edgeCount     = mesh.edgeCount;
            gridU.maxVtPairs    = maxVt;
            gridU.maxEePairs    = maxEe;
            gridU.hashBuckets   = gridBuckets;
            gridU.hashMask      = gridBuckets - 1u;
            gridU.numBlocks     = gridBuckets / 256u;
            const float cellF   = fmaxf(2.0f * qR + 1.6f * mesh.avgEdgeLen, qR * 2.1f);
            const float cellE   = fmaxf(2.0f * qR + 2.0f * mesh.avgEdgeLen, qR * 2.1f);
            gridU.invCellF      = 1.0f / cellF;
            gridU.invCellE      = 1.0f / cellE;
            gridU.queryRadiusSq = qR * qR;
            gridU.pad0          = 0u;

            const cudaError_t err = launchGridHash(
                gridU,
                d_pos, d_faces, d_edges, d_vertAdj8,
                d_gridFaceHash, d_gridEdgeHash,
                d_gridFaceCount, d_gridEdgeCount,
                d_gridFaceOffset, d_gridEdgeOffset,
                d_gridFaceCursor, d_gridEdgeCursor,
                d_gridFaceBlockSums, d_gridEdgeBlockSums,
                d_gridFaceSorted, d_gridEdgeSorted,
                d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
                targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        // ST-kNN backend
        const uint32_t curDetect = stepCounter++;
        const uint32_t doHash = (config.hash_stride == 0u || (curDetect % config.hash_stride) != 0u)
            ? 0u
            : (config.hash_stride > 1u ? 2u : 1u);
        const bool cflCheck = (doHash == 0u) && (config.hash_stride > 1u) && (curDetect > 0u);

        StCudaParams stU{};
        stU.vertexCount    = mesh.vertexCount;
        stU.faceCount      = mesh.faceCount;
        stU.edgeCount      = mesh.edgeCount;
        stU.maxVtPairs     = maxVt;
        stU.maxEePairs     = maxEe;
        stU.hashBuckets    = hashBuckets;
        stU.hashMask       = hashBuckets - 1u;
        stU.detectCount    = curDetect;
        stU.edgeProbePhase = curDetect;
        stU.queryRadius    = qR;
        stU.invHashCell    = 1.0f / fmaxf(qR * 0.75f + mesh.avgEdgeLen * 0.65f, mesh.avgEdgeLen);
        stU.doHash         = doHash;
        stU.cflSlot        = curDetect & 1u;
        stU.forgetBuild    = (doHash == 0u && !cflCheck && stHashStateMayBeSet) ? 1u : 0u;
        if (doHash != 0u || cflCheck) {
            stHashStateMayBeSet = true;
        } else {
            stHashStateMayBeSet = false;
        }

        const bool ping = (curDetect & 1u) == 0u;
        const uint32_t* vtIn     = ping ? d_vtCandA : d_vtCandB;
        uint32_t*       vtOut    = ping ? d_vtCandB : d_vtCandA;
        const uint32_t* eeIn     = ping ? d_eeCandA : d_eeCandB;
        uint32_t*       eeOut    = ping ? d_eeCandB : d_eeCandA;
        uint32_t*       vtRevIn  = ping ? d_vtRevA : d_vtRevB;
        uint32_t*       vtRevOut = ping ? d_vtRevB : d_vtRevA;
        uint32_t*       eeRevIn  = ping ? d_eeRevA : d_eeRevB;
        uint32_t*       eeRevOut = ping ? d_eeRevB : d_eeRevA;

        const cudaError_t err = launchStKnn(
            stU, cflCheck, stRemap, stCompactTopo,
            d_pos, d_stPos, d_stVertPerm, d_stFacePerm, d_stEdgePerm,
            d_stPrevPos4, d_stDoHashFlag,
            d_stFaces, d_stEdges,
            d_stVertGraph8, d_stVertAdj8, d_stFaceAdj4, d_stFaceEdges, d_stEdgeAdj8, d_stVertFace2,
            d_faceHashCount, d_faceHashSlots,
            d_stFaceGeo, d_stEdgeGeo,
            vtIn, vtOut, eeIn, eeOut,
            vtRevIn, vtRevOut, eeRevIn, eeRevOut,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
            targetStream
        );
        return cudaOk(err) ? 1 : -1;
    }

    int32_t detectRaw(
        const float* positionsPtr,
        float queryRadius,
        uint32_t* outVtV,
        uint32_t* outVtF,
        uint32_t* outEe0,
        uint32_t* outEe1,
        FcdDetectStats* outStats
    ) {
        const size_t posBytes = static_cast<size_t>(mesh.vertexCount) * 3u * sizeof(float);
        const bool willSkip = (config.backend == FCD_BACKEND_BVH8)
                           && ((stepCounter % std::max<uint32_t>(1u, config.bvh_stride)) != 0u);

        double gpuMs = 0.0;
        if (!willSkip) {
            std::memcpy(h_pinnedPos, positionsPtr, posBytes);
            if (!cudaOk(cudaMemcpyAsync(d_standalonePos, h_pinnedPos, posBytes, cudaMemcpyHostToDevice, stream))) {
                return -1;
            }
            cudaEventRecord(evStart, stream);
            const int32_t encoded = encodeDetect(
                d_standalonePos, queryRadius,
                d_standaloneVtV, d_standaloneVtF,
                d_standaloneEe0, d_standaloneEe1,
                d_standaloneCounters,
                0u, 0u, stream
            );
            if (encoded < 0) return -1;
            cudaEventRecord(evStop, stream);
            cudaMemcpyAsync(h_pinnedCounters, d_standaloneCounters, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            if (!cudaOk(cudaStreamSynchronize(stream))) return -1;

            float elapsedMs = 0.0f;
            cudaEventElapsedTime(&elapsedMs, evStart, evStop);
            gpuMs = static_cast<double>(elapsedMs);
        } else {
            // Skipped amortized BVH8 step: advance stepCounter, bill 0.0 ms, reuse cached pairs.
            ++stepCounter;
            gpuMs = 0.0;
        }

        const uint32_t vtCnt = std::min(h_pinnedCounters[0], maxVtPairs);
        const uint32_t eeCnt = std::min(h_pinnedCounters[1], maxEePairs);

        if (outVtV && outVtF && vtCnt > 0u) {
            cudaMemcpyAsync(outVtV, d_standaloneVtV, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(outVtF, d_standaloneVtF, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if (outEe0 && outEe1 && eeCnt > 0u) {
            cudaMemcpyAsync(outEe0, d_standaloneEe0, eeCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(outEe1, d_standaloneEe1, eeCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if ((outVtV && outVtF && vtCnt > 0u) || (outEe0 && outEe1 && eeCnt > 0u)) {
            if (!cudaOk(cudaStreamSynchronize(stream))) return -1;
        }

        if (outStats) {
            outStats->vt_count = vtCnt;
            outStats->ee_count = eeCnt;
            outStats->gpu_ms = gpuMs;
        }
        return 0;
    }
};

} // namespace fcd

struct FcdDetector {
    std::unique_ptr<fcd::FastCollisionCudaEngine> engine;
};

extern "C" {

FCD_API void fcd_default_config(FcdBackend backend, float query_radius, FcdConfig* out_config) {
    if (!out_config) return;
    out_config->backend = backend;
    out_config->query_radius = (query_radius > 0.0f) ? query_radius : 0.0075f;
    out_config->max_vt_pairs = 0u;
    out_config->max_ee_pairs = 0u;
    out_config->hash_stride = 2u;
    out_config->bvh_stride = 1u;
}

FCD_API FcdDetector* fcd_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const FcdConfig* config
) {
    if (!rest_positions || !faces || vertex_count == 0u || face_count == 0u) return nullptr;
    // The engine builds its CollisionMesh first; a face index past the vertex arrays would
    // write past vertFace2 and read past restPositions there.
    if (!fcd::CollisionMesh::facesAreInRange(faces, face_count, vertex_count)) return nullptr;
    FcdConfig cfg{};
    if (config) {
        cfg = *config;
    } else {
        fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &cfg);
    }
    auto eng = std::make_unique<fcd::FastCollisionCudaEngine>(rest_positions, vertex_count, faces, face_count, cfg);
    if (!eng->valid) return nullptr;
    auto* det = new FcdDetector{ std::move(eng) };
    return det;
}

FCD_API void fcd_destroy(FcdDetector* det) {
    delete det;
}

FCD_API void fcd_set_backend(FcdDetector* det, FcdBackend backend) {
    if (!det || !det->engine) return;
    det->engine->config.backend = backend;
}

FCD_API void fcd_reset(FcdDetector* det) {
    if (!det || !det->engine) return;
    det->engine->reset();
}

FCD_API void fcd_get_pair_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee) {
    const bool ok = det && det->engine;
    if (out_max_vt) *out_max_vt = ok ? det->engine->maxVtPairs : 0u;
    if (out_max_ee) *out_max_ee = ok ? det->engine->maxEePairs : 0u;
}

FCD_API uint32_t fcd_edge_count(const FcdDetector* det) {
    if (!det || !det->engine) return 0u;
    return det->engine->mesh.edgeCount;
}

FCD_API void fcd_get_edges(const FcdDetector* det, uint32_t* out_edges) {
    if (!det || !det->engine || !out_edges) return;
    const auto& edges = det->engine->mesh.edges;
    if (!edges.empty()) {
        std::memcpy(out_edges, edges.data(), edges.size() * sizeof(uint32_t));
    }
}

FCD_API int32_t fcd_detect(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    FcdDetectStats* out_stats
) {
    if (!det || !det->engine || !positions) return -1;
    return det->engine->detectRaw(positions, query_radius, out_vt_v, out_vt_f, out_ee_0, out_ee_1, out_stats);
}

FCD_API int32_t fcd_cuda_encode_detect(
    FcdDetector* det,
    const float* d_positions,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    uint32_t override_max_ee,
    cudaStream_t stream
) {
    if (!det || !det->engine || !d_positions || !d_vt_v || !d_vt_f || !d_ee_0 || !d_ee_1 || !d_counters) {
        return -1;
    }
    return det->engine->encodeDetect(
        d_positions, query_radius, d_vt_v, d_vt_f, d_ee_0, d_ee_1,
        d_counters, override_max_vt, override_max_ee, stream
    );
}

FCD_API int32_t fcd_cuda_device_name(char* out_name, size_t max_len) {
    if (!out_name || max_len == 0) return -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    std::snprintf(out_name, max_len, "%s", prop.name);
    return 0;
}

FCD_API int32_t fcd_cuda_set_device(int32_t device_id) {
    return (cudaSetDevice(device_id) == cudaSuccess) ? 0 : -1;
}

} // extern "C"
