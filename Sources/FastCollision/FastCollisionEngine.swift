import Foundation
import Metal
import simd
import FastCollisionCore

public enum CollisionBackend: Int32 {
    /// Spatio-Temporal k-NN: Graph-JFA Top-K temporal propagation + lossy rotating hash sampler.
    case stKnn = 0
    /// 8-wide conservative FP16 Newton-style GPU BVH8 (3-dispatch fused refit + query).
    case bvh8 = 1
    /// Counting-sort uniform-grid spatial hash (exact baseline).
    case gridHash = 2
    /// meshlet-knn: exact meshlet-coherent Top-K discovery every few steps (and on fast motion),
    /// cheap Top-K re-verification in between; EE derived from VT, with samples on long edges.
    case meshletKnn = 3
}

public struct CollisionConfig {
    public var backend: CollisionBackend
    public var queryRadius: Float
    public var maxVtPairs: Int
    public var maxEePairs: Int
    /// ST-kNN: rebuild lossy hash table every N steps (2 = alternating hash-free, 1 = every step, 0 = hash-free).
    public var hashStride: Int
    /// BVH8: refit + query every N steps (1 = exact every step, 2 = 2-step amortized).
    public var bvhStride: Int
    /// BVH8: nearest candidates kept per query (0 = auto: 4 * bvhStride, capped at 16).
    /// Amortized steps reuse the last pair list, so it has to hold the contacts that
    /// become nearest before the next detection, not just the current nearest 4.
    /// Resolved when the engine is created: later changes to either field keep that Top-K.
    public var bvhTopK: Int
    /// Meshlet-kNN: false = Tier 3 fast default, true = Tier 2 high-recall (>= 99.5% EE crit).
    public var meshletHighRecall: Bool
    /// ST-kNN: use reduced Tier-3 fast propagation budget (fewer neighbor/frontier probes for max speed).
    public var fastBudget: Bool

    /// Resolved BVH8 top-K (4...16).
    public var resolvedBvhTopK: Int {
        Int(fcd_core_resolve_bvh_top_k(UInt32(max(0, bvhStride)), UInt32(max(0, bvhTopK))))
    }

    public init(
        backend: CollisionBackend = .stKnn,
        queryRadius: Float = 0.0075,
        maxVtPairs: Int = 0,
        maxEePairs: Int = 0,
        hashStride: Int = 2,
        bvhStride: Int = 1,
        bvhTopK: Int = 0,
        meshletHighRecall: Bool = false,
        fastBudget: Bool = false
    ) {
        self.backend = backend
        self.queryRadius = queryRadius
        self.maxVtPairs = maxVtPairs
        self.maxEePairs = maxEePairs
        self.hashStride = hashStride
        self.bvhStride = bvhStride
        self.bvhTopK = bvhTopK
        self.meshletHighRecall = meshletHighRecall
        self.fastBudget = fastBudget
    }
}

public struct CollisionResult {
    public let vtV: [UInt32]
    public let vtF: [UInt32]
    public let ee0: [UInt32]
    public let ee1: [UInt32]
    public let gpuMs: Double
}

private struct GridHashParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var hashBuckets: UInt32 = 0
    var hashMask: UInt32 = 0
    var numBlocks: UInt32 = 0
    var invCellF: Float = 1.0
    var invCellE: Float = 1.0
    var queryRadiusSq: Float = 0.0075 * 0.0075
    var pad0: UInt32 = 0
}

private struct Bvh8CflIndirectParams {
    var bottomTg: UInt32 = 0
    var upper0Tg: UInt32 = 0
    var upper1Tg: UInt32 = 0
    var queryTg: UInt32 = 0
}

/// Pluggable GPU self-collision detection engine supporting `st-knn`, `bvh8`, `grid-hash`, and `meshlet-knn`.
/// Supports zero-copy encoding directly into a caller's `MTLComputeCommandEncoder` (zero overhead)
/// as well as a standalone `detect(positions:)` API for C/Python/tests.
public final class FastCollisionEngine {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let mesh: CollisionMesh
    public var config: CollisionConfig
    /// Output limits for raw pointer copies. Swept GPU calls can use the space in their buffers.
    /// Explicit configuration limits also apply to Swift-owned CollisionResult arrays.
    public let maxVtPairs: Int
    public let maxEePairs: Int
    /// Maximum standalone result sizes, including both poses on a swept frame.
    public let resultVtCapacity: Int
    public let resultEeCapacity: Int

    private let pipelines: CollisionPipelines
    /// BVH8 kernels for a `bvhStride` moved across 1 after init: only the swept refit writes the
    /// extrapolated positions that amortized queries read. Top-K stays the one the buffers hold.
    private lazy var otherSweepPipelines = try! CollisionPipelines.load(
        device: device, topK: pipelines.topK, swept: !pipelines.swept)

    // Static topology buffers
    private let bufFaces: MTLBuffer
    private let bufEdges: MTLBuffer
    private let bufVertGraph8: MTLBuffer
    private let bufVertAdj8: MTLBuffer
    private let bufFaceAdj4: MTLBuffer
    private let bufFaceEdges: MTLBuffer
    private let bufEdgeAdj8: MTLBuffer
    private let bufVertFace2: MTLBuffer

    // Adaptive Morton spatial remapping and 16-bit delta topology buffers for ST-kNN.
    private let stRemap: Bool
    private let stCompactTopo: Bool
    private let bufStPos: MTLBuffer?
    private let bufStVertPerm: MTLBuffer?
    private let bufStFacePerm: MTLBuffer?
    private let bufStEdgePerm: MTLBuffer?
    private let bufStFaces: MTLBuffer
    private let bufStEdges: MTLBuffer
    private let bufStFaceEdges: MTLBuffer
    private let bufStVertFace2: MTLBuffer
    private let bufStVertGraph8: MTLBuffer
    private let bufStVertAdj8: MTLBuffer
    private let bufStFaceAdj4: MTLBuffer
    private let bufStEdgeAdj8: MTLBuffer

    // ST-kNN state buffers
    private let hashBuckets: UInt32
    private let bufFaceHashCount: MTLBuffer
    private let bufFaceHashSlots: MTLBuffer
    /// Per-step packed geometry: 48 bytes per face, 32 per edge (StFaceGeo / StEdgeGeo in StKnn.metal).
    /// Only the GPU touches it and every ST-kNN step rewrites all of it, so the storage is private,
    /// left uninitialised, and allocated when ST-kNN first runs.
    private lazy var stGeoBuffers: (face: MTLBuffer, edge: MTLBuffer) = (
        device.makeBuffer(length: max(1, mesh.faceCount) * 48, options: .storageModePrivate)!,
        device.makeBuffer(length: max(1, mesh.edgeCount) * 32, options: .storageModePrivate)!
    )
    /// `bufStDoHashFlag` may still hold a CFL-triggered refresh, or the record of a hash build,
    /// from an earlier step.
    private var stHashStateMayBeSet = false
    private let bufVtCandA: MTLBuffer
    private let bufVtCandB: MTLBuffer
    private let bufEeCandA: MTLBuffer
    private let bufEeCandB: MTLBuffer
    private let bufVtRevA: MTLBuffer
    private let bufVtRevB: MTLBuffer
    private let bufEeRevA: MTLBuffer
    private let bufEeRevB: MTLBuffer
    private let bufStPrevPos4: MTLBuffer
    private let bufStDoHashFlag: MTLBuffer
    private let bufStIndirectArgs: MTLBuffer
    private let bufStLongEdgeQueue: MTLBuffer
    private var stU = FcdStParams()

    // BVH8 state buffers
    private var bvh8FaceU = FcdBvh8Params()
    private var bvh8EdgeU = FcdBvh8Params()
    private let bvh8FaceTotalNodes: UInt32
    private let bvh8EdgeTotalNodes: UInt32
    private let bufBvh8FastFlag: MTLBuffer
    // One midpoint output range per query, allocated on the first eligible swept step.
    private lazy var bvh8SweptRanges = Self.makeZeroBuf(device, max(1, mesh.vertexCount + mesh.edgeCount) * 8)
    private lazy var bvh8Buffers = Bvh8Buffers(
        device: device, mesh: mesh,
        faceU: bvh8FaceU, edgeU: bvh8EdgeU,
        faceTotalNodes: Int(bvh8FaceTotalNodes), edgeTotalNodes: Int(bvh8EdgeTotalNodes),
        topK: pipelines.topK
    )

    // GridHash state buffers
    private let gridBuckets: UInt32
    private let bufGridFaceHash: MTLBuffer
    private let bufGridEdgeHash: MTLBuffer
    private let bufGridFaceCount: MTLBuffer
    private let bufGridEdgeCount: MTLBuffer
    private let bufGridFaceOffset: MTLBuffer
    private let bufGridEdgeOffset: MTLBuffer
    private let bufGridFaceCursor: MTLBuffer
    private let bufGridEdgeCursor: MTLBuffer
    private let bufGridFaceBlockSums: MTLBuffer
    private let bufGridEdgeBlockSums: MTLBuffer
    private let bufGridFaceSorted: MTLBuffer
    private let bufGridEdgeSorted: MTLBuffer
    private var gridU = GridHashParams()

    // meshlet-knn state (built lazily on first use)
    private var meshletKnn: MeshletKnn?

    // Standalone (CPU/Python/C) scratch buffers
    private let bufStandalonePos: MTLBuffer
    private let bufStandaloneVtV: MTLBuffer
    private let bufStandaloneVtF: MTLBuffer
    private let bufStandaloneEe0: MTLBuffer
    private let bufStandaloneEe1: MTLBuffer
    private let bufStandaloneCounters: MTLBuffer

    public private(set) var stepCounter: UInt32 = 0
    private var stDetectCount: UInt32 = 0
    private var bvhDetectCount: UInt32 = 0
    private var lastBvhDetectStep: UInt32 = 0

    private struct Bvh8Buffers {
        let faceVerts: MTLBuffer
        let edgeVerts: MTLBuffer
        let edgeChildMaxIDs: MTLBuffer
        let vertOrder: MTLBuffer
        let faceNodes: MTLBuffer
        let edgeNodes: MTLBuffer
        let pos4A: MTLBuffer
        let pos4B: MTLBuffer
        let predPos4: MTLBuffer
        let indirectArgs: MTLBuffer
        let faceScratchA: MTLBuffer
        let faceScratchB: MTLBuffer
        let edgeScratchA: MTLBuffer
        let edgeScratchB: MTLBuffer
        // Previous detection's Top-K ordered slots per VT / EE query (warm start), 0xFFFFFFFF = none.
        let prevVt: MTLBuffer
        let prevEe: MTLBuffer

        func resetWarmStart() {
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)
        }

        init(device: MTLDevice, mesh: CollisionMesh,
             faceU: FcdBvh8Params, edgeU: FcdBvh8Params,
             faceTotalNodes: Int, edgeTotalNodes: Int, topK: Int) {
            let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
            prevVt = FastCollisionEngine.makeZeroBuf(device, max(1, v * topK) * 4)
            prevEe = FastCollisionEngine.makeZeroBuf(device, max(1, e * topK) * 4)
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)

            // The edge records are followed by two uint4s per leaf, containing its
            // eight original IDs. Zero padding can never own a pair.
            let idVectors = 2 * Int(edgeU.levelCount.0)
            var edgeUCopy = edgeU
            let childMaxCount = Int(fcd_core_bvh8_edge_child_max_count(&edgeUCopy))
            var faceVerts = [UInt32](repeating: 0, count: f * 4)
            var edgeVerts = [UInt32](repeating: 0, count: (e + idVectors) * 4)
            var vertOrder = [UInt32](repeating: 0, count: v)
            var childMaxIDs = [UInt32](repeating: 0, count: childMaxCount)

            mesh.restPositions.withUnsafeBufferPointer { posBuf in
                mesh.faces.withUnsafeBufferPointer { faceBuf in
                    mesh.edges.withUnsafeBufferPointer { edgeBuf in
                        mesh.compIds.withUnsafeBufferPointer { compBuf in
                            faceVerts.withUnsafeMutableBufferPointer { fvBuf in
                                edgeVerts.withUnsafeMutableBufferPointer { evBuf in
                                    vertOrder.withUnsafeMutableBufferPointer { voBuf in
                                        childMaxIDs.withUnsafeMutableBufferPointer { cmBuf in
                                            fcd_core_build_bvh8_geometry_raw(
                                                posBuf.baseAddress, UInt32(v),
                                                faceBuf.baseAddress, UInt32(f),
                                                edgeBuf.baseAddress, UInt32(e),
                                                compBuf.baseAddress,
                                                faceU.numLevels, edgeU.numLevels,
                                                fvBuf.baseAddress,
                                                evBuf.baseAddress,
                                                voBuf.baseAddress,
                                                evBuf.baseAddress?.advanced(by: e * 4),
                                                cmBuf.baseAddress
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            self.faceVerts    = FastCollisionEngine.makeBuf(device, faceVerts)
            self.edgeVerts    = FastCollisionEngine.makeBuf(device, edgeVerts)
            edgeChildMaxIDs   = FastCollisionEngine.makeBuf(device, childMaxIDs)
            self.vertOrder    = FastCollisionEngine.makeBuf(device, vertOrder)
            // Each node stores 96 bytes of FP16 child bounds. Internal nodes also have
            // 192 bytes of FP32 child bounds in a contiguous array after the compact tree.
            func nodeBuffer(_ total: Int, leafCount: UInt32, storeRelativeBounds: Bool = false) -> MTLBuffer {
                let compactBytes = total * 96
                let wideBytes = (total - Int(leafCount)) * 192
                // Edge queries can select the relative compact tree after the 16-byte frame origin.
                let relativeBytes = storeRelativeBounds ? 16 + compactBytes : 0
                return FastCollisionEngine.makeZeroBuf(device, compactBytes + wideBytes + relativeBytes)
            }
            faceNodes    = nodeBuffer(faceTotalNodes, leafCount: faceU.levelCount.0)
            edgeNodes    = nodeBuffer(edgeTotalNodes, leafCount: edgeU.levelCount.0, storeRelativeBounds: true)
            pos4A        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            pos4B        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            predPos4     = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            indirectArgs = FastCollisionEngine.makeZeroBuf(device, 64)
            var fScratchA: UInt32 = 1, fScratchB: UInt32 = 1
            var eScratchA: UInt32 = 1, eScratchB: UInt32 = 1
            fcd_core_bvh8_scratch_counts(UInt32(f), &fScratchA, &fScratchB)
            fcd_core_bvh8_scratch_counts(UInt32(e), &eScratchA, &eScratchB)
            faceScratchA = FastCollisionEngine.makeZeroBuf(device, Int(fScratchA) * MemoryLayout<FcdBvhBounds>.stride)
            faceScratchB = FastCollisionEngine.makeZeroBuf(device, Int(fScratchB) * MemoryLayout<FcdBvhBounds>.stride)
            edgeScratchA = FastCollisionEngine.makeZeroBuf(device, Int(eScratchA) * MemoryLayout<FcdBvhBounds>.stride)
            edgeScratchB = FastCollisionEngine.makeZeroBuf(device, Int(eScratchB) * MemoryLayout<FcdBvhBounds>.stride)
        }
    }

    private static func makeBuf<T>(_ device: MTLDevice, _ arr: [T]) -> MTLBuffer {
        let len = max(16, arr.count * MemoryLayout<T>.stride)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        if !arr.isEmpty {
            arr.withUnsafeBytes { raw in
                buf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        return buf
    }

    private static func makeZeroBuf(_ device: MTLDevice, _ bytes: Int) -> MTLBuffer {
        let len = max(16, bytes)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        memset(buf.contents(), 0, len)
        return buf
    }

    public init(device: MTLDevice, queue: MTLCommandQueue? = nil, mesh: CollisionMesh, config: CollisionConfig = CollisionConfig()) throws {
        self.device = device
        self.queue = queue ?? device.makeCommandQueue()!
        self.mesh = mesh
        var normalizedConfig = config
        normalizedConfig.queryRadius = fcd_core_resolve_query_radius(config.queryRadius)
        self.config = normalizedConfig

        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        let qR = normalizedConfig.queryRadius
        // Each VT/EE query emits up to K pairs (st-knn: 4, bvh8: resolvedBvhTopK >= 4; grid-hash is exact and stops at the cap).
        // Size for the larger regardless of the starting backend so a later backend
        // switch can't overflow; callers read the result via maxVtPairs / maxEePairs.
        let topK = UInt32(normalizedConfig.resolvedBvhTopK)
        self.maxVtPairs = Int(fcd_core_resolve_max_pairs(UInt32(v), UInt32(max(0, normalizedConfig.maxVtPairs)), topK))
        self.maxEePairs = Int(fcd_core_resolve_max_pairs(UInt32(e), UInt32(max(0, normalizedConfig.maxEePairs)), topK))
        // A fast swept frame can return two disjoint Top-K lists. The engine owns
        // these buffers; raw callers continue to copy at most their published limits.
        let sweptK = normalizedConfig.bvhStride > 1 ? 2 * normalizedConfig.resolvedBvhTopK : 0
        resultVtCapacity = normalizedConfig.maxVtPairs > 0 ? maxVtPairs : max(maxVtPairs, v * sweptK)
        resultEeCapacity = normalizedConfig.maxEePairs > 0 ? maxEePairs : max(maxEePairs, e * sweptK)

        pipelines = try CollisionPipelines.load(device: device, topK: normalizedConfig.resolvedBvhTopK, swept: normalizedConfig.bvhStride > 1)

        // Static mesh buffers
        bufFaces      = Self.makeBuf(device, mesh.faces)
        bufEdges      = Self.makeBuf(device, mesh.edges)
        bufVertGraph8 = Self.makeBuf(device, mesh.vertGraph8)
        bufVertAdj8   = Self.makeBuf(device, mesh.vertAdj8)
        bufFaceAdj4   = Self.makeBuf(device, mesh.faceAdj4)
        bufFaceEdges  = Self.makeBuf(device, mesh.faceEdges)
        bufEdgeAdj8   = Self.makeBuf(device, mesh.edgeAdj8)
        bufVertFace2  = Self.makeBuf(device, mesh.vertFace2)

        // ST-kNN buffers
        let hb = fcd_core_choose_hash_buckets(UInt32(f), UInt32(e))
        self.hashBuckets = hb

        bufFaceHashCount = Self.makeZeroBuf(device, Int(hb) * 4)
        bufFaceHashSlots = Self.makeZeroBuf(device, Int(hb) * 8 * 4)
        bufVtCandA       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufVtCandB       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufEeCandA        = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufEeCandB        = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufVtRevA         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufVtRevB         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufEeRevA         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufEeRevB         = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufStPrevPos4     = Self.makeZeroBuf(device, max(1, v) * 16)
        // [0..1] ping-pong CFL refresh flags, [2] step of last hash build, [3] its 1/cell (bits).
        bufStDoHashFlag   = Self.makeZeroBuf(device, 16)
        // [0..1] ping-pong st_clear_hash indirect args, [2..3] ping-pong st_prop_ee_long indirect args.
        bufStIndirectArgs = Self.makeBuf(device, [
            UInt32(0), 1, 1, 0,
            UInt32(0), 1, 1, 0,
            UInt32(0), 1, 1, 0,
            UInt32(0), 1, 1, 0
        ])
        bufStLongEdgeQueue = device.makeBuffer(length: max(1, e) * 4, options: .storageModePrivate)!

        // Adaptive Morton re-indexing for spatially incoherent (ID-shuffled / unstructured)
        // single-scale meshes. Coherent meshes reuse the input arrays directly; heterogeneous
        // multi-scale meshes also skip remapping so wide faces remain spread across SIMDgroups.
        let longEdgeThresh = mesh.avgEdgeLen * 2.5
        let longEdgeThreshSq = longEdgeThresh * longEdgeThresh
        let rp = mesh.restPositions
        var edgeSpanSum: Double = 0
        var longEdgeCount = 0
        for i in 0..<e {
            let u0 = Int(mesh.edges[i * 2])
            let u1 = Int(mesh.edges[i * 2 + 1])
            edgeSpanSum += Double(abs(u0 - u1))
            let dx = rp[u0 * 3] - rp[u1 * 3]
            let dy = rp[u0 * 3 + 1] - rp[u1 * 3 + 1]
            let dz = rp[u0 * 3 + 2] - rp[u1 * 3 + 2]
            if dx * dx + dy * dy + dz * dz > longEdgeThreshSq {
                longEdgeCount += 1
            }
        }
        let avgEdgeSpan = e > 0 ? edgeSpanSum / Double(e) : 0.0
        let multiScale = e > 0 && longEdgeCount * 100 >= e
        let incoherent = v >= 1024 && !multiScale && avgEdgeSpan > 4.0 * sqrt(Double(v))
        self.stRemap = incoherent

        let workVertAdj8: [UInt32]
        let workVertGraph8: [UInt32]
        let workFaceAdj4: [UInt32]
        let workEdgeAdj8: [UInt32]

        if incoherent {
            @inline(__always)
            func expandBits(_ x0: UInt32) -> UInt32 {
                var x = x0 & 0x3FF
                x = (x | (x << 16)) & 0x030000FF
                x = (x | (x << 8))  & 0x0300F00F
                x = (x | (x << 4))  & 0x030C30C3
                x = (x | (x << 2))  & 0x09249249
                return x
            }
            @inline(__always)
            func morton3D(_ x: Float, _ y: Float, _ z: Float) -> UInt32 {
                let ix = UInt32(min(max(x * 1023.0, 0.0), 1023.0))
                let iy = UInt32(min(max(y * 1023.0, 0.0), 1023.0))
                let iz = UInt32(min(max(z * 1023.0, 0.0), 1023.0))
                return (expandBits(ix) << 2) | (expandBits(iy) << 1) | expandBits(iz)
            }
            var minX = Float.greatestFiniteMagnitude, minY = minX, minZ = minX
            var maxX = -Float.greatestFiniteMagnitude, maxY = maxX, maxZ = maxX
            for i in 0..<v {
                let x = rp[i * 3], y = rp[i * 3 + 1], z = rp[i * 3 + 2]
                if x < minX { minX = x }; if x > maxX { maxX = x }
                if y < minY { minY = y }; if y > maxY { maxY = y }
                if z < minZ { minZ = z }; if z > maxZ { maxZ = z }
            }
            let invX = 1.0 / max(maxX - minX, 1.0e-6)
            let invY = 1.0 / max(maxY - minY, 1.0e-6)
            let invZ = 1.0 / max(maxZ - minZ, 1.0e-6)

            var vKeys = [(UInt64, UInt32)]()
            vKeys.reserveCapacity(v)
            for i in 0..<v {
                let code = morton3D((rp[i * 3] - minX) * invX, (rp[i * 3 + 1] - minY) * invY, (rp[i * 3 + 2] - minZ) * invZ)
                let key = (UInt64(mesh.compIds[i]) << 32) | UInt64(code)
                vKeys.append((key, UInt32(i)))
            }
            vKeys.sort { $0.0 < $1.0 }
            let vPerm = vKeys.map { $0.1 }
            var vInv = [UInt32](repeating: 0, count: v)
            for newId in 0..<v { vInv[Int(vPerm[newId])] = UInt32(newId) }

            var fKeys = [(UInt64, UInt32)]()
            fKeys.reserveCapacity(f)
            for i in 0..<f {
                let a = Int(mesh.faces[i * 3]), b = Int(mesh.faces[i * 3 + 1]), c = Int(mesh.faces[i * 3 + 2])
                let cx = (rp[a * 3] + rp[b * 3] + rp[c * 3]) * (1.0 / 3.0)
                let cy = (rp[a * 3 + 1] + rp[b * 3 + 1] + rp[c * 3 + 1]) * (1.0 / 3.0)
                let cz = (rp[a * 3 + 2] + rp[b * 3 + 2] + rp[c * 3 + 2]) * (1.0 / 3.0)
                let code = morton3D((cx - minX) * invX, (cy - minY) * invY, (cz - minZ) * invZ)
                let key = (UInt64(mesh.compIds[a]) << 32) | UInt64(code)
                fKeys.append((key, UInt32(i)))
            }
            fKeys.sort { $0.0 < $1.0 }
            let fPerm = fKeys.map { $0.1 }
            var fInv = [UInt32](repeating: 0, count: f)
            for newId in 0..<f { fInv[Int(fPerm[newId])] = UInt32(newId) }

            var eKeys = [(UInt64, UInt32)]()
            eKeys.reserveCapacity(e)
            for i in 0..<e {
                let a = Int(mesh.edges[i * 2]), b = Int(mesh.edges[i * 2 + 1])
                let mx = 0.5 * (rp[a * 3] + rp[b * 3])
                let my = 0.5 * (rp[a * 3 + 1] + rp[b * 3 + 1])
                let mz = 0.5 * (rp[a * 3 + 2] + rp[b * 3 + 2])
                let code = morton3D((mx - minX) * invX, (my - minY) * invY, (mz - minZ) * invZ)
                let key = (UInt64(mesh.compIds[a]) << 32) | UInt64(code)
                eKeys.append((key, UInt32(i)))
            }
            eKeys.sort { $0.0 < $1.0 }
            let ePerm = eKeys.map { $0.1 }
            var eInv = [UInt32](repeating: 0, count: e)
            for newId in 0..<e { eInv[Int(ePerm[newId])] = UInt32(newId) }

            func remapTable(_ src: [UInt32], perm: [UInt32], valInv: [UInt32], stride: Int) -> [UInt32] {
                let n = perm.count
                var dst = [UInt32](repeating: UInt32.max, count: n * stride)
                for newI in 0..<n {
                    let oldI = Int(perm[newI])
                    let sBase = oldI * stride
                    let dBase = newI * stride
                    for k in 0..<stride {
                        let val = src[sBase + k]
                        if val != UInt32.max { dst[dBase + k] = valInv[Int(val)] }
                    }
                }
                return dst
            }

            let mFaces     = remapTable(mesh.faces,      perm: fPerm, valInv: vInv, stride: 3)
            let mEdges     = remapTable(mesh.edges,      perm: ePerm, valInv: vInv, stride: 2)
            let mFaceEdges = remapTable(mesh.faceEdges,  perm: fPerm, valInv: eInv, stride: 3)
            let mVertFace2 = remapTable(mesh.vertFace2,  perm: vPerm, valInv: fInv, stride: 2)
            workVertAdj8   = remapTable(mesh.vertAdj8,   perm: vPerm, valInv: vInv, stride: 8)
            workVertGraph8 = remapTable(mesh.vertGraph8, perm: vPerm, valInv: vInv, stride: 8)
            workFaceAdj4   = remapTable(mesh.faceAdj4,   perm: fPerm, valInv: fInv, stride: 4)
            workEdgeAdj8   = remapTable(mesh.edgeAdj8,   perm: ePerm, valInv: eInv, stride: 8)

            bufStPos       = Self.makeZeroBuf(device, max(1, v) * 12)
            bufStVertPerm  = Self.makeBuf(device, vPerm)
            bufStFacePerm  = Self.makeBuf(device, fPerm)
            bufStEdgePerm  = Self.makeBuf(device, ePerm)
            bufStFaces     = Self.makeBuf(device, mFaces)
            bufStEdges     = Self.makeBuf(device, mEdges)
            bufStFaceEdges = Self.makeBuf(device, mFaceEdges)
            bufStVertFace2 = Self.makeBuf(device, mVertFace2)
        } else {
            workVertAdj8   = mesh.vertAdj8
            workVertGraph8 = mesh.vertGraph8
            workFaceAdj4   = mesh.faceAdj4
            workEdgeAdj8   = mesh.edgeAdj8

            bufStPos       = nil
            bufStVertPerm  = nil
            bufStFacePerm  = nil
            bufStEdgePerm  = nil
            bufStFaces     = bufFaces
            bufStEdges     = bufEdges
            bufStFaceEdges = bufFaceEdges
            bufStVertFace2 = bufVertFace2
        }

        // Compact 16-bit delta-encoded topology tables when all neighbor offsets fit in Int16.
        func tryPackDelta16(_ src: [UInt32], count: Int, stride: Int) -> [Int16]? {
            var dst = [Int16](repeating: Int16.min, count: max(1, count * stride))
            for i in 0..<count {
                let base = i * stride
                for k in 0..<stride {
                    let val = src[base + k]
                    if val == UInt32.max { continue }
                    let diff = Int(val) - i
                    if diff < -32767 || diff > 32767 { return nil }
                    dst[base + k] = Int16(diff)
                }
            }
            return dst
        }
        if let va16 = tryPackDelta16(workVertAdj8, count: v, stride: 8),
           let vg16 = tryPackDelta16(workVertGraph8, count: v, stride: 8),
           let fa16 = tryPackDelta16(workFaceAdj4, count: f, stride: 4),
           let ea16 = tryPackDelta16(workEdgeAdj8, count: e, stride: 8) {
            self.stCompactTopo = true
            bufStVertAdj8   = Self.makeBuf(device, va16)
            bufStVertGraph8 = Self.makeBuf(device, vg16)
            bufStFaceAdj4   = Self.makeBuf(device, fa16)
            bufStEdgeAdj8   = Self.makeBuf(device, ea16)
        } else {
            self.stCompactTopo = false
            bufStVertAdj8   = incoherent ? Self.makeBuf(device, workVertAdj8)   : bufVertAdj8
            bufStVertGraph8 = incoherent ? Self.makeBuf(device, workVertGraph8) : bufVertGraph8
            bufStFaceAdj4   = incoherent ? Self.makeBuf(device, workFaceAdj4)   : bufFaceAdj4
            bufStEdgeAdj8   = incoherent ? Self.makeBuf(device, workEdgeAdj8)   : bufEdgeAdj8
        }

        stU.vertexCount = UInt32(v)
        stU.faceCount = UInt32(f)
        stU.edgeCount = UInt32(e)
        stU.maxVtPairs = UInt32(maxVtPairs)
        stU.maxEePairs = UInt32(maxEePairs)
        stU.hashBuckets = hb
        stU.hashMask = hb - 1
        stU.queryRadius = qR
        stU.invHashCell = fcd_core_compute_st_inv_hash_cell(qR, mesh.avgEdgeLen)

        // BVH8 layout (shared C++17 core)
        var fBvh8 = FcdBvh8Params()
        var eBvh8 = FcdBvh8Params()
        var fTotalNodes: UInt32 = 1
        var eTotalNodes: UInt32 = 1
        fcd_core_build_bvh8_layout(UInt32(f), UInt32(v), UInt32(maxVtPairs), qR, &fBvh8, &fTotalNodes)
        fcd_core_build_bvh8_layout(UInt32(e), UInt32(v), UInt32(maxEePairs), qR, &eBvh8, &eTotalNodes)
        self.bvh8FaceU = fBvh8
        self.bvh8EdgeU = eBvh8
        self.bvh8FaceTotalNodes = fTotalNodes
        self.bvh8EdgeTotalNodes = eTotalNodes

        bufBvh8FastFlag = Self.makeZeroBuf(device, 16)

        // GridHash buffers (exact counting-sort spatial hash)
        let gridHB: UInt32 = (max(f, e) <= 16384) ? 16384 : 65536
        self.gridBuckets = gridHB
        let gridBlocks = Int(gridHB) / 256
        bufGridFaceHash      = Self.makeZeroBuf(device, max(1, f) * 4)
        bufGridEdgeHash      = Self.makeZeroBuf(device, max(1, e) * 4)
        bufGridFaceCount     = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridEdgeCount     = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridFaceOffset    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridEdgeOffset    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridFaceCursor    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridEdgeCursor    = Self.makeZeroBuf(device, Int(gridHB) * 4)
        bufGridFaceBlockSums = Self.makeZeroBuf(device, max(1, gridBlocks) * 4)
        bufGridEdgeBlockSums = Self.makeZeroBuf(device, max(1, gridBlocks) * 4)
        bufGridFaceSorted    = Self.makeZeroBuf(device, max(1, f) * 4)
        bufGridEdgeSorted    = Self.makeZeroBuf(device, max(1, e) * 4)

        gridU.vertexCount = UInt32(v)
        gridU.faceCount = UInt32(f)
        gridU.edgeCount = UInt32(e)
        gridU.maxVtPairs = UInt32(maxVtPairs)
        gridU.maxEePairs = UInt32(maxEePairs)
        gridU.hashBuckets = gridHB
        gridU.hashMask = gridHB - 1
        gridU.numBlocks = UInt32(gridBlocks)
        gridU.invCellF = 1.0 / max(2.0 * qR + 1.6 * mesh.avgEdgeLen, qR * 2.1)
        gridU.invCellE = 1.0 / max(2.0 * qR + 2.0 * mesh.avgEdgeLen, qR * 2.1)
        gridU.queryRadiusSq = qR * qR

        // Standalone buffers
        bufStandalonePos      = Self.makeBuf(device, mesh.restPositions)
        bufStandaloneVtV      = Self.makeZeroBuf(device, resultVtCapacity * 4)
        bufStandaloneVtF      = Self.makeZeroBuf(device, resultVtCapacity * 4)
        bufStandaloneEe0      = Self.makeZeroBuf(device, resultEeCapacity * 4)
        bufStandaloneEe1      = Self.makeZeroBuf(device, resultEeCapacity * 4)
        bufStandaloneCounters = Self.makeZeroBuf(device, 64)
        // Keep BVH construction in setup for BVH callers. Other backends can switch later.
        if config.backend == .bvh8 { _ = bvh8Buffers }
        if config.backend == .stKnn { _ = stGeoBuffers }
        if config.backend == .meshletKnn { _ = try ensureMeshletKnn(queryRadius: config.queryRadius) }
    }

    /// Edge samples and cluster extents are sized for the build radius, so a smaller radius rebuilds;
    /// a larger one restarts temporal reuse with a full discovery step.
    private func ensureMeshletKnn(queryRadius: Float) throws -> MeshletKnn {
        let wantHigh = config.meshletHighRecall
        if let existing = meshletKnn, queryRadius >= existing.builtRadius, existing.builtHighRecall == wantHigh {
            if queryRadius != existing.lastRadius { existing.reset() }
            return existing
        }
        let built = try MeshletKnn(device: device, mesh: mesh, queryRadius: queryRadius, highRecall: wantHigh)
        meshletKnn = built
        return built
    }

    /// Reset temporal candidate caches (call on simulation reset / teleport).
    public func reset() {
        let v = mesh.vertexCount
        let e = mesh.edgeCount
        memset(bufVtCandA.contents(), 0xFF, v * 4 * 4)
        memset(bufVtCandB.contents(), 0xFF, v * 4 * 4)
        memset(bufEeCandA.contents(), 0xFF, e * 4 * 4)
        memset(bufEeCandB.contents(), 0xFF, e * 4 * 4)
        memset(bufVtRevA.contents(), 0xFF, v * 4 * 4)
        memset(bufVtRevB.contents(), 0xFF, v * 4 * 4)
        memset(bufEeRevA.contents(), 0xFF, e * 4 * 4)
        memset(bufEeRevB.contents(), 0xFF, e * 4 * 4)
        memset(bufBvh8FastFlag.contents(), 0, 16)
        if config.backend == .bvh8 { bvh8Buffers.resetWarmStart() }
        memset(bufStDoHashFlag.contents(), 0, 16)
        let indPtr = bufStIndirectArgs.contents().assumingMemoryBound(to: UInt32.self)
        for slot in 0..<4 {
            indPtr[slot * 4 + 0] = 0
            indPtr[slot * 4 + 1] = 1
            indPtr[slot * 4 + 2] = 1
            indPtr[slot * 4 + 3] = 0
        }
        stHashStateMayBeSet = false
        meshletKnn?.reset()
        stepCounter = 0
        stDetectCount = 0
        bvhDetectCount = 0
    }

    /// Zero-copy GPU encoding directly into the caller's `MTLComputeCommandEncoder`.
    /// `counters` must hold `atomic_uint[0] = vtCount`, `atomic_uint[1] = eeCount`.
    /// Returns `false` when nothing was encoded (a skipped `bvhStride` step): the pair
    /// buffers and `counters` still hold the previous detection's results.
    @discardableResult
    public func encodeDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        queryRadius: Float? = nil,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs overrideMaxVt: Int? = nil,
        maxEePairs overrideMaxEe: Int? = nil
    ) -> Bool {
        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        let qR = (queryRadius ?? 0) > 0 ? queryRadius! : config.queryRadius
        let swept = config.backend == .bvh8 && config.bvhStride > 1
        // A Metal buffer describes its own capacity. Use spare room for the second
        // pose without increasing writes into a caller's original allocation.
        let vtCapacity = swept ? min(resultVtCapacity, min(vtPairV.length, vtPairF.length) / 4) : maxVtPairs
        let eeCapacity = swept ? min(resultEeCapacity, min(eePair0.length, eePair1.length) / 4) : maxEePairs
        let maxVt = UInt32(overrideMaxVt ?? vtCapacity)
        let maxEe = UInt32(overrideMaxEe ?? eeCapacity)

        if config.backend == .meshletKnn {
            stepCounter &+= 1
            try! ensureMeshletKnn(queryRadius: qR).encodeDetect(
                encoder: enc, positions: bufPos, queryRadius: qR,
                vtPairV: vtPairV, vtPairF: vtPairF, eePair0: eePair0, eePair1: eePair1,
                counters: counters, maxVtPairs: maxVt, maxEePairs: maxEe
            )
            return true
        }

        if config.backend == .bvh8 {
            let stride = max(1, config.bvhStride)
            let step = stepCounter
            // Extrapolate from the previous BVH8 detection only when it ran exactly one stride ago.
            // After a detour through another backend its saved positions are many steps old,
            // so this detection starts cold like the first one.
            if (Int(step) % stride) == 0 && bvhDetectCount > 0 && step &- lastBvhDetectStep != UInt32(stride) {
                bvhDetectCount = 0
            }
            var bvhPingIdx: UInt32 = 0
            var runCflPass: Int32 = 0
            guard fcd_core_prepare_bvh8_step(
                &stepCounter, &bvhDetectCount, UInt32(stride), qR, maxVt, maxEe,
                &bvh8FaceU, &bvh8EdgeU, &bvhPingIdx, &runCflPass
            ) != 0 else {
                return false
            }
            lastBvhDetectStep = step

            let bvh = bvh8Buffers
            let ping = (bvhPingIdx == 0)
            let curPos4 = ping ? bvh.pos4A : bvh.pos4B
            let prevPos4 = ping ? bvh.pos4B : bvh.pos4A
            // The live stride picks the refit variant; it may have changed since init.
            let pipelines = (stride > 1) == self.pipelines.swept ? self.pipelines : otherSweepPipelines

            let fTg = (f + 511) / 512
            let eTg = (e + 511) / 512
            let vTg = (v + 511) / 512
            enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
            enc.setBuffer(bufPos, offset: 0, index: 2)
            enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
            enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
            enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
            enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
            enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
            enc.setBuffer(curPos4, offset: 0, index: 9)
            enc.setBuffer(counters, offset: 0, index: 10)
            enc.setBuffer(prevPos4, offset: 0, index: 11)
            enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
            enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: fTg + eTg + vTg, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            var upperPasses = [(useAAsInput: Bool, params: FcdBvh8UpperParams, tgCount: Int)]()
            var startLvl: UInt32 = 3
            var useAAsInput = true
            var up = FcdBvh8UpperParams()
            var totalUpperTgs: UInt32 = 0
            while fcd_core_bvh8_upper_step(&bvh8FaceU, &bvh8EdgeU, startLvl, &up, &totalUpperTgs) != 0 {
                upperPasses.append((useAAsInput: useAAsInput, params: up, tgCount: Int(totalUpperTgs)))
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBytes(&up, length: MemoryLayout<FcdBvh8UpperParams>.stride, index: 2)
                enc.setBuffer(useAAsInput ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                enc.setBuffer(useAAsInput ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(useAAsInput ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(useAAsInput ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: Int(totalUpperTgs), height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                startLvl += 3
                useAAsInput.toggle()
            }

            let sweptRanges = bvh8FaceU.predictScale > 0 ? bvh8SweptRanges : bufBvh8FastFlag
            let qTgSize = 128
            var vtTgCount = UInt32((v + qTgSize - 1) / qTgSize)
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            enc.setComputePipelineState(pipelines.psoBvh8QueryBoth)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
            enc.setBytes(&vtTgCount, length: 4, index: 2)
            enc.setBuffer(stride > 1 ? bvh.predPos4 : curPos4, offset: 0, index: 3)
            enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
            enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
            enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
            enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(eePair0, offset: 0, index: 12)
            enc.setBuffer(eePair1, offset: 0, index: 13)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
            enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
            enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
            enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
            var warmStart: UInt32 = 1
            enc.setBytes(&warmStart, length: 4, index: 18)
            enc.setBuffer(sweptRanges, offset: 0, index: 19)
            enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
            enc.dispatchThreadgroups(MTLSize(width: Int(vtTgCount) + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))

            if runCflPass != 0 {
                enc.memoryBarrier(scope: .buffers)
                var cflU = Bvh8CflIndirectParams(
                    bottomTg: UInt32(fTg + eTg + vTg),
                    upper0Tg: upperPasses.count > 0 ? UInt32(upperPasses[0].tgCount) : 0,
                    upper1Tg: upperPasses.count > 1 ? UInt32(upperPasses[1].tgCount) : 0,
                    queryTg: vtTgCount + UInt32(eeTgCount)
                )
                enc.setComputePipelineState(pipelines.psoBvh8PrepareCflIndirect)
                enc.setBytes(&cflU, length: MemoryLayout<Bvh8CflIndirectParams>.stride, index: 0)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 1)
                enc.setBuffer(bvh.indirectArgs, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                let fullScale = -2.0 * bvh8FaceU.predictScale
                bvh8FaceU.predictScale = fullScale
                bvh8EdgeU.predictScale = fullScale
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBuffer(bufPos, offset: 0, index: 2)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
                enc.setBuffer(curPos4, offset: 0, index: 9)
                enc.setBuffer(counters, offset: 0, index: 10)
                enc.setBuffer(prevPos4, offset: 0, index: 11)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 13)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 0,
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                for (pIdx, passInfo) in upperPasses.prefix(2).enumerated() {
                    var up = passInfo.params
                    let inA = passInfo.useAAsInput
                    enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                    enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                    enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                    enc.setBytes(&up, length: MemoryLayout<FcdBvh8UpperParams>.stride, index: 2)
                    enc.setBuffer(inA ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                    enc.setBuffer(inA ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                    enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                    enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                    enc.setBuffer(inA ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                    enc.setBuffer(inA ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                    enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: (pIdx + 1) * 16,
                                             threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                }

                enc.setComputePipelineState(pipelines.psoBvh8QueryBoth)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBytes(&vtTgCount, length: 4, index: 2)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 3)
                enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
                enc.setBuffer(counters, offset: 0, index: 9)
                enc.setBuffer(vtPairV, offset: 0, index: 10)
                enc.setBuffer(vtPairF, offset: 0, index: 11)
                enc.setBuffer(eePair0, offset: 0, index: 12)
                enc.setBuffer(eePair1, offset: 0, index: 13)
                enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
                enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
                // The corrective CFL pass searches at the full radius, as in cuda/src/bvh8.cu.
                enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
                enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
                var noWarmStart: UInt32 = 0
                enc.setBytes(&noWarmStart, length: 4, index: 18)
                enc.setBuffer(sweptRanges, offset: 0, index: 19)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 48,
                                         threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            }
            return true
        }

        if config.backend == .gridHash {
            stepCounter &+= 1
            let gridHB = Int(gridBuckets)
            let gridBlocks = Int(gridU.numBlocks)
            gridU.maxVtPairs = maxVt
            gridU.maxEePairs = maxEe
            gridU.invCellF = 1.0 / max(2.0 * qR + 1.6 * mesh.avgEdgeLen, qR * 2.1)
            gridU.invCellE = 1.0 / max(2.0 * qR + 2.0 * mesh.avgEdgeLen, qR * 2.1)
            gridU.queryRadiusSq = qR * qR

            // 1. Clear counts & output counters
            enc.setComputePipelineState(pipelines.psoGridClear)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 2)
            enc.setBuffer(counters, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (gridHB + 255) / 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 2. Hash & count faces + edges
            enc.setComputePipelineState(pipelines.psoGridCountPrims)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufFaces, offset: 0, index: 2)
            enc.setBuffer(bufEdges, offset: 0, index: 3)
            enc.setBuffer(bufGridFaceHash, offset: 0, index: 4)
            enc.setBuffer(bufGridEdgeHash, offset: 0, index: 5)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 6)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (f + e + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 3. Per-block 256-wide prefix scan (faces + edges)
            enc.setComputePipelineState(pipelines.psoGridScanBlocks)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 2)
            enc.setBuffer(bufGridFaceOffset, offset: 0, index: 3)
            enc.setBuffer(bufGridEdgeOffset, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceBlockSums, offset: 0, index: 5)
            enc.setBuffer(bufGridEdgeBlockSums, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: gridBlocks * 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 4. Scan block sums (1 TG per array)
            enc.setComputePipelineState(pipelines.psoGridScanBlockSums)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceBlockSums, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeBlockSums, offset: 0, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 5. Add block sums to offsets & initialize cursors
            enc.setComputePipelineState(pipelines.psoGridAddInitCursor)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceOffset, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeOffset, offset: 0, index: 2)
            enc.setBuffer(bufGridFaceBlockSums, offset: 0, index: 3)
            enc.setBuffer(bufGridEdgeBlockSums, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceCursor, offset: 0, index: 5)
            enc.setBuffer(bufGridEdgeCursor, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: gridBlocks, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 6. Scatter faces & edges into sorted arrays
            enc.setComputePipelineState(pipelines.psoGridScatterPrims)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufGridFaceHash, offset: 0, index: 1)
            enc.setBuffer(bufGridEdgeHash, offset: 0, index: 2)
            enc.setBuffer(bufGridFaceCursor, offset: 0, index: 3)
            enc.setBuffer(bufGridEdgeCursor, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceSorted, offset: 0, index: 5)
            enc.setBuffer(bufGridEdgeSorted, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (f + e + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 7. Fused VT + EE 2x2x2 query & Top-4 SIMD-coalesced emit
            let qTgSize = 128
            let vtTgCount = (v + qTgSize - 1) / qTgSize
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            enc.setComputePipelineState(pipelines.psoGridQueryBoth)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufFaces, offset: 0, index: 2)
            enc.setBuffer(bufEdges, offset: 0, index: 3)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 4)
            enc.setBuffer(bufGridFaceCount, offset: 0, index: 5)
            enc.setBuffer(bufGridFaceOffset, offset: 0, index: 6)
            enc.setBuffer(bufGridFaceSorted, offset: 0, index: 7)
            enc.setBuffer(bufGridEdgeCount, offset: 0, index: 8)
            enc.setBuffer(bufGridEdgeOffset, offset: 0, index: 9)
            enc.setBuffer(bufGridEdgeSorted, offset: 0, index: 10)
            enc.setBuffer(counters, offset: 0, index: 11)
            enc.setBuffer(vtPairV, offset: 0, index: 12)
            enc.setBuffer(vtPairF, offset: 0, index: 13)
            enc.setBuffer(eePair0, offset: 0, index: 14)
            enc.setBuffer(eePair1, offset: 0, index: 15)
            enc.dispatchThreadgroups(MTLSize(width: vtTgCount + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            return true
        }

        // --- ST-kNN (Spatio-Temporal k-NN Graph-JFA + Rotating Lossy Hash Sampler) ---
        stepCounter &+= 1
        var pingIdx: UInt32 = 0
        var cflCheckInt: Int32 = 0
        fcd_core_prepare_st_step(
            &stDetectCount, UInt32(max(0, config.hashStride)),
            UInt32(v), UInt32(f), UInt32(e), hashBuckets,
            qR, mesh.avgEdgeLen, maxVt, maxEe,
            &stU, &pingIdx, &cflCheckInt
        )
        let doHashActive = (stU.doHash & FCD_ST_DO_HASH_MASK) != 0
        if config.fastBudget {
            stU.doHash |= FCD_ST_FLAG_FAST_BUDGET
        }
        let ping = (pingIdx == 0)
        let vtIn     = ping ? bufVtCandA : bufVtCandB
        let vtOut    = ping ? bufVtCandB : bufVtCandA
        let eeIn     = ping ? bufEeCandA : bufEeCandB
        let eeOut    = ping ? bufEeCandB : bufEeCandA
        let vtRevIn  = ping ? bufVtRevA : bufVtRevB
        let vtRevOut = ping ? bufVtRevB : bufVtRevA
        let eeRevIn  = ping ? bufEeRevA : bufEeRevB
        let eeRevOut = ping ? bufEeRevB : bufEeRevA

        let clearThreads = (Int(hashBuckets) + 3) / 4
        let clearPosThreads = stRemap ? max(clearThreads, v) : clearThreads
        let clearPosTg = (clearPosThreads + 255) / 256
        let cflSlot = Int(stU.detectCount & 1)
        let activePos = bufStPos ?? bufPos
        let clearPso = stRemap ? pipelines.psoStClearRemap : pipelines.psoStClear
        let cflPso = stRemap ? pipelines.psoStCflCheckRemap : pipelines.psoStCflCheck

        if doHashActive {
            var forgetBuild: UInt32 = 0
            enc.setComputePipelineState(clearPso)
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
            enc.setBuffer(counters, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.setBuffer(bufStIndirectArgs, offset: 0, index: 4)
            if let stPos = bufStPos, let vertPerm = bufStVertPerm {
                enc.setBuffer(bufPos, offset: 0, index: 5)
                enc.setBuffer(stPos, offset: 0, index: 6)
                enc.setBuffer(vertPerm, offset: 0, index: 7)
            }
            enc.setBytes(&forgetBuild, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: clearPosTg, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            stHashStateMayBeSet = true
        } else if cflCheckInt != 0 {
            enc.setComputePipelineState(cflPso)
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufStPrevPos4, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.setBuffer(counters, offset: 0, index: 4)
            enc.setBuffer(bufStIndirectArgs, offset: 0, index: 5)
            if let stPos = bufStPos, let vertPerm = bufStVertPerm {
                enc.setBuffer(stPos, offset: 0, index: 6)
                enc.setBuffer(vertPerm, offset: 0, index: 7)
            }
            enc.dispatchThreadgroups(MTLSize(width: max(1, (v + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            stHashStateMayBeSet = true

            var forgetBuild: UInt32 = 0
            enc.setComputePipelineState(pipelines.psoStClear)
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
            enc.setBuffer(counters, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.setBuffer(bufStIndirectArgs, offset: 0, index: 4)
            enc.setBytes(&forgetBuild, length: 4, index: 8)
            enc.dispatchThreadgroups(indirectBuffer: bufStIndirectArgs, indirectBufferOffset: cflSlot * 16,
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        } else {
            var forgetBuild: UInt32 = stHashStateMayBeSet ? 1 : 0
            stHashStateMayBeSet = false
            enc.setComputePipelineState(clearPso)
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
            enc.setBuffer(counters, offset: 0, index: 2)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 3)
            enc.setBuffer(bufStIndirectArgs, offset: 0, index: 4)
            if let stPos = bufStPos, let vertPerm = bufStVertPerm {
                enc.setBuffer(bufPos, offset: 0, index: 5)
                enc.setBuffer(stPos, offset: 0, index: 6)
                enc.setBuffer(vertPerm, offset: 0, index: 7)
            }
            enc.setBytes(&forgetBuild, length: 4, index: 8)
            let tgW = stRemap ? max(1, (v + 255) / 256) : 1
            let tpTg = stRemap ? 256 : 32
            enc.dispatchThreadgroups(MTLSize(width: tgW, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: tpTg, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        // Rewrite the per-step geometry records on every step. The same pass files the faces in the
        // hash when this step refreshes it (doHash, or the CFL trigger in bufStDoHashFlag).
        let geo = stGeoBuffers
        enc.setComputePipelineState(pipelines.psoStPackInsert)
        enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
        enc.setBuffer(activePos, offset: 0, index: 1)
        enc.setBuffer(bufStFaces, offset: 0, index: 2)
        enc.setBuffer(bufFaceHashCount, offset: 0, index: 3)
        enc.setBuffer(bufFaceHashSlots, offset: 0, index: 4)
        enc.setBuffer(bufStEdges, offset: 0, index: 5)
        enc.setBuffer(geo.face, offset: 0, index: 6)
        enc.setBuffer(geo.edge, offset: 0, index: 7)
        enc.setBuffer(bufStDoHashFlag, offset: 0, index: 8)
        enc.setBuffer(bufStLongEdgeQueue, offset: 0, index: 9)
        enc.setBuffer(bufStIndirectArgs, offset: 0, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: max(1, (max(f, e) + 255) / 256), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let alwaysHash = doHashActive
        if v > 0 {
            enc.setComputePipelineState(pipelines.psoStVt(doHash: alwaysHash, remap: stRemap, compact: stCompactTopo))
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(activePos, offset: 0, index: 1)
            enc.setBuffer(geo.face, offset: 0, index: 2)
            enc.setBuffer(bufStVertGraph8, offset: 0, index: 3)
            enc.setBuffer(bufStFaceAdj4, offset: 0, index: 4)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 5)
            enc.setBuffer(bufFaceHashSlots, offset: 0, index: 6)
            enc.setBuffer(vtIn, offset: 0, index: 7)
            enc.setBuffer(vtOut, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(bufStPrevPos4, offset: 0, index: 12)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 13)
            enc.setBuffer(bufStVertFace2, offset: 0, index: 14)
            enc.setBuffer(vtRevIn, offset: 0, index: 15)
            enc.setBuffer(vtRevOut, offset: 0, index: 16)
            enc.setBuffer(bufStVertAdj8, offset: 0, index: 17)
            if let vertPerm = bufStVertPerm, let facePerm = bufStFacePerm {
                enc.setBuffer(vertPerm, offset: 0, index: 18)
                enc.setBuffer(facePerm, offset: 0, index: 19)
            }
            enc.dispatchThreadgroups(MTLSize(width: (v + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        if e > 0 {
            enc.setComputePipelineState(pipelines.psoStEeLong(doHash: alwaysHash, remap: stRemap, compact: stCompactTopo))
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(geo.edge, offset: 0, index: 1)
            enc.setBuffer(bufStEdgeAdj8, offset: 0, index: 3)
            enc.setBuffer(vtOut, offset: 0, index: 4)
            enc.setBuffer(bufStFaceEdges, offset: 0, index: 5)
            enc.setBuffer(eeIn, offset: 0, index: 6)
            enc.setBuffer(eeOut, offset: 0, index: 7)
            enc.setBuffer(counters, offset: 0, index: 8)
            enc.setBuffer(eePair0, offset: 0, index: 9)
            enc.setBuffer(eePair1, offset: 0, index: 10)
            enc.setBuffer(bufStVertAdj8, offset: 0, index: 11)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 12)
            enc.setBuffer(bufFaceHashSlots, offset: 0, index: 13)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 14)
            enc.setBuffer(eeRevIn, offset: 0, index: 15)
            enc.setBuffer(eeRevOut, offset: 0, index: 16)
            enc.setBuffer(bufStLongEdgeQueue, offset: 0, index: 17)
            if let edgePerm = bufStEdgePerm {
                enc.setBuffer(edgePerm, offset: 0, index: 18)
            }
            enc.dispatchThreadgroups(indirectBuffer: bufStIndirectArgs, indirectBufferOffset: (2 + cflSlot) * 16,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            enc.setComputePipelineState(pipelines.psoStEe(doHash: alwaysHash, remap: stRemap, compact: stCompactTopo))
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(geo.edge, offset: 0, index: 1)
            enc.setBuffer(bufStEdgeAdj8, offset: 0, index: 3)
            enc.setBuffer(vtOut, offset: 0, index: 4)
            enc.setBuffer(bufStFaceEdges, offset: 0, index: 5)
            enc.setBuffer(eeIn, offset: 0, index: 6)
            enc.setBuffer(eeOut, offset: 0, index: 7)
            enc.setBuffer(counters, offset: 0, index: 8)
            enc.setBuffer(eePair0, offset: 0, index: 9)
            enc.setBuffer(eePair1, offset: 0, index: 10)
            enc.setBuffer(bufStVertAdj8, offset: 0, index: 11)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 12)
            enc.setBuffer(bufFaceHashSlots, offset: 0, index: 13)
            enc.setBuffer(bufStDoHashFlag, offset: 0, index: 14)
            enc.setBuffer(eeRevIn, offset: 0, index: 15)
            enc.setBuffer(eeRevOut, offset: 0, index: 16)
            if let edgePerm = bufStEdgePerm {
                enc.setBuffer(edgePerm, offset: 0, index: 17)
            }
            enc.dispatchThreadgroups(MTLSize(width: (e + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        return true
    }

    private func detectStandalone(positions: UnsafePointer<Float>, queryRadius: Float)
        -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let v = mesh.vertexCount
        bufStandalonePos.contents().copyMemory(from: positions, byteCount: v * 12)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let encoded = encodeDetect(
            encoder: enc,
            positions: bufStandalonePos,
            queryRadius: queryRadius,
            vtPairV: bufStandaloneVtV,
            vtPairF: bufStandaloneVtF,
            eePair0: bufStandaloneEe0,
            eePair1: bufStandaloneEe1,
            counters: bufStandaloneCounters
        )
        enc.endEncoding()

        // A skipped step encodes no work. Don't commit it: an empty command buffer's
        // gpuStartTime is stale (it repeats the previous buffer's), so gpuEnd - gpuStart
        // would bill this step for the previous step's GPU work plus the idle gap.
        var gpuMs = 0.0
        if encoded {
            cmd.commit()
            cmd.waitUntilCompleted()
            gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        }
        let counts = bufStandaloneCounters.contents().assumingMemoryBound(to: UInt32.self)
        let swept = config.backend == .bvh8 && config.bvhStride > 1
        return (min(Int(counts[0]), swept ? resultVtCapacity : maxVtPairs),
                min(Int(counts[1]), swept ? resultEeCapacity : maxEePairs), gpuMs)
    }

    /// Standalone synchronous detect from CPU float pointer (used by C ABI, Python, and benchmarks).
    public func detectRaw(
        positionsPtr: UnsafePointer<Float>,
        queryRadius: Float,
        outVtV: UnsafeMutablePointer<UInt32>?,
        outVtF: UnsafeMutablePointer<UInt32>?,
        outEe0: UnsafeMutablePointer<UInt32>?,
        outEe1: UnsafeMutablePointer<UInt32>?,
        vtOutputCapacity: Int? = nil,
        eeOutputCapacity: Int? = nil
    ) -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let result = detectStandalone(positions: positionsPtr, queryRadius: queryRadius)
        let vtCnt = min(result.vtCount, max(0, vtOutputCapacity ?? maxVtPairs))
        let eeCnt = min(result.eeCount, max(0, eeOutputCapacity ?? maxEePairs))
        if let dstV = outVtV, let dstF = outVtF, vtCnt > 0 {
            dstV.update(from: bufStandaloneVtV.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
            dstF.update(from: bufStandaloneVtF.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
        }
        if let dst0 = outEe0, let dst1 = outEe1, eeCnt > 0 {
            dst0.update(from: bufStandaloneEe0.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
            dst1.update(from: bufStandaloneEe1.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
        }
        return (vtCnt, eeCnt, result.gpuMs)
    }

    /// Returns the union of both predicted poses on fast swept frames. Explicit
    /// maxVtPairs and maxEePairs still bound their respective result arrays.
    public func detect(positions: [Float], queryRadius: Float? = nil) -> CollisionResult {
        let qR = queryRadius ?? config.queryRadius
        let res = positions.withUnsafeBufferPointer {
            detectStandalone(positions: $0.baseAddress!, queryRadius: qR)
        }
        func copyIDs(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
            let ids = buffer.contents().assumingMemoryBound(to: UInt32.self)
            return Array(UnsafeBufferPointer(start: ids, count: count))
        }
        return CollisionResult(
            vtV: copyIDs(bufStandaloneVtV, count: res.vtCount),
            vtF: copyIDs(bufStandaloneVtF, count: res.vtCount),
            ee0: copyIDs(bufStandaloneEe0, count: res.eeCount),
            ee1: copyIDs(bufStandaloneEe1, count: res.eeCount),
            gpuMs: res.gpuMs
        )
    }
}
