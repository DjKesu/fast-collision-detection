import Foundation
import Metal
import simd

public enum CollisionBackend: Int32 {
    /// Spatio-Temporal k-NN: Graph-JFA Top-K temporal propagation + lossy rotating hash sampler.
    case stKnn = 0
    /// 8-wide conservative FP16 Newton-style GPU BVH8 (3-dispatch fused refit + query).
    case bvh8 = 1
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

    public init(
        backend: CollisionBackend = .stKnn,
        queryRadius: Float = 0.0075,
        maxVtPairs: Int = 0,
        maxEePairs: Int = 0,
        hashStride: Int = 2,
        bvhStride: Int = 1
    ) {
        self.backend = backend
        self.queryRadius = queryRadius
        self.maxVtPairs = maxVtPairs
        self.maxEePairs = maxEePairs
        self.hashStride = hashStride
        self.bvhStride = bvhStride
    }
}

public struct CollisionResult {
    public let vtV: [UInt32]
    public let vtF: [UInt32]
    public let ee0: [UInt32]
    public let ee1: [UInt32]
    public let gpuMs: Double
}

/// Uniform parameters for `StKnn.metal` (48 bytes, 16-byte aligned; must match `StMetalParams`).
private struct StKnnParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var hashBuckets: UInt32 = 0
    var hashMask: UInt32 = 0
    var faceRotOffset: UInt32 = 0   // precomputed (detectCount * 4099) % faceCount
    var doHash: UInt32 = 1          // 1 = rebuild & probe rotating hash, 0 = hash-free ST-Prop
    var queryRadiusSq: Float = 0.0075 * 0.0075
    var invCellSize: Float = 1.0 / (0.0075 * 1.72)
    var _pad0: UInt32 = 0
}

private struct Bvh8Params {
    var vertexCount: UInt32 = 0
    var primCount: UInt32 = 0
    var numLevels: UInt32 = 0
    var maxPairs: UInt32 = 0
    var queryRadius: Float = 0.0075
    var queryRadiusSq: Float = 0.0075 * 0.0075
    var levelOffset: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0, 0, 0, 0, 0)
    var levelCount:  (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0, 0, 0, 0, 0)
}

private struct Bvh8UpperParams {
    var startLevel: UInt32 = 3
    var faceInCount: UInt32 = 0
    var edgeInCount: UInt32 = 0
    var faceTgCount: UInt32 = 0
}

/// Pluggable GPU self-collision detection engine supporting both `st-knn` and `bvh8`.
/// Supports zero-copy encoding directly into a caller's `MTLComputeCommandEncoder` (zero overhead)
/// as well as a standalone `detect(positions:)` API for C/Python/tests.
public final class FastCollisionEngine {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let mesh: CollisionMesh
    public var config: CollisionConfig
    public let maxVtPairs: Int
    public let maxEePairs: Int

    // Pipelines
    private let psoStClear: MTLComputePipelineState
    private let psoStInsert: MTLComputePipelineState
    private let psoStVt: MTLComputePipelineState
    private let psoStEe: MTLComputePipelineState

    private let psoBvh8RefitBothBottom: MTLComputePipelineState
    private let psoBvh8RefitBothUpper: MTLComputePipelineState
    private let psoBvh8QueryBoth: MTLComputePipelineState

    // Static topology buffers
    private let bufFaces4: MTLBuffer      // uint4(v0, v1, v2, compId)
    private let bufEdges: MTLBuffer       // uint2(u0, u1) — kept 8B/edge for L2 residency
    private let bufVertComp: MTLBuffer    // uint[V] connected component IDs
    private let bufVertAdj8: MTLBuffer    // uint4[V*2] pure 1-ring vertex adjacency
    private let bufFaceAdj4: MTLBuffer    // uint4[F] 3 edge-adjacent faces + 1 2-hop face
    private let bufFaceEdges4: MTLBuffer  // uint4(e0, e1, e2, maxEdgeId) for canonical face cull
    private let bufEdgeAdj8: MTLBuffer    // uint4[E*2]: 6 balanced 1-ring + 2 canonical 2-ring seeds

    // ST-kNN state buffers
    private let hashBuckets: UInt32
    private let bufFaceHashCount: MTLBuffer
    private let bufFaceHashMask: MTLBuffer  // 1 bit/bucket (2–8 KB, L1-resident empty-cell filter)
    private let bufFaceHashSlots: MTLBuffer // 4B face IDs x 8 slots (kept compact for L2 residency)
    private let bufVtCandA: MTLBuffer
    private let bufVtCandB: MTLBuffer
    private let bufEeCandA: MTLBuffer
    private let bufEeCandB: MTLBuffer
    private var stU = StKnnParams()

    // BVH8 & shared packed-position buffers
    private var bvh8FaceU = Bvh8Params()
    private var bvh8EdgeU = Bvh8Params()
    private let bvh8FaceLevelCounts: [UInt32]
    private let bvh8EdgeLevelCounts: [UInt32]
    private let bufBvh8FaceVerts: MTLBuffer
    private let bufBvh8EdgeVerts: MTLBuffer
    private let bufBvh8VertOrder: MTLBuffer
    private let bufBvh8FaceNodes: MTLBuffer
    private let bufBvh8EdgeNodes: MTLBuffer
    private let bufPos4: MTLBuffer        // Shared float4[V]: ST-kNN packs compId in .w, BVH8 writes 0.0f
    private let bufBvh8FaceScratchA: MTLBuffer
    private let bufBvh8FaceScratchB: MTLBuffer
    private let bufBvh8EdgeScratchA: MTLBuffer
    private let bufBvh8EdgeScratchB: MTLBuffer

    // Standalone (CPU/Python/C) scratch buffers
    private let bufStandalonePos: MTLBuffer
    private let bufStandaloneVtV: MTLBuffer
    private let bufStandaloneVtF: MTLBuffer
    private let bufStandaloneEe0: MTLBuffer
    private let bufStandaloneEe1: MTLBuffer
    private let bufStandaloneCounters: MTLBuffer

    public private(set) var stepCounter: UInt32 = 0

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
        self.config = config

        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        self.maxVtPairs = config.maxVtPairs > 0 ? config.maxVtPairs : max(64, v * 4)
        self.maxEePairs = config.maxEePairs > 0 ? config.maxEePairs : max(64, e * 4)

        // Load bundled Metal shaders
        guard let stUrl = Bundle.module.url(forResource: "StKnn", withExtension: "metal"),
              let bvhUrl = Bundle.module.url(forResource: "Bvh8", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing bundled Metal shaders"])
        }
        let stSrc = try String(contentsOf: stUrl, encoding: .utf8)
        let bvhSrc = try String(contentsOf: bvhUrl, encoding: .utf8)

        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }

        let stLib = try device.makeLibrary(source: stSrc, options: opts)
        let bvhLib = try device.makeLibrary(source: bvhSrc, options: opts)

        psoStClear  = try device.makeComputePipelineState(function: stLib.makeFunction(name: "st_clear_hash")!)
        psoStInsert = try device.makeComputePipelineState(function: stLib.makeFunction(name: "st_insert_hash")!)
        psoStVt     = try device.makeComputePipelineState(function: stLib.makeFunction(name: "st_prop_vt")!)
        psoStEe     = try device.makeComputePipelineState(function: stLib.makeFunction(name: "st_prop_ee")!)

        psoBvh8RefitBothBottom = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_bottom")!)
        psoBvh8RefitBothUpper  = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_upper")!)
        psoBvh8QueryBoth       = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_query_both")!)

        // Static mesh buffers (compact vectorized layouts for ST-kNN)
        var faces4Arr = [SIMD4<UInt32>](repeating: .zero, count: f)
        for i in 0..<f {
            let a = mesh.faces[i * 3], b = mesh.faces[i * 3 + 1], c = mesh.faces[i * 3 + 2]
            faces4Arr[i] = SIMD4<UInt32>(a, b, c, mesh.compIds[Int(a)])
        }
        // Pack faceEdges as uint4(e0, e1, e2, maxEdgeId). When all 3 edges of a face have
        // ID <= e (including degenerate faces where maxE == 0), st_prop_ee skips the whole
        // triangle in a single comparison before testing individual edges.
        var faceEdges4Arr = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: f)
        for i in 0..<f {
            let e0 = mesh.faceEdges[i * 3], e1 = mesh.faceEdges[i * 3 + 1], e2 = mesh.faceEdges[i * 3 + 2]
            var maxE: UInt32 = 0
            if e0 != UInt32.max { maxE = max(maxE, e0) }
            if e1 != UInt32.max { maxE = max(maxE, e1) }
            if e2 != UInt32.max { maxE = max(maxE, e2) }
            faceEdges4Arr[i] = SIMD4<UInt32>(e0, e1, e2, maxE)
        }

        bufFaces4     = Self.makeBuf(device, faces4Arr)
        bufEdges      = Self.makeBuf(device, mesh.edges)
        bufVertComp   = Self.makeBuf(device, mesh.compIds)
        bufVertAdj8   = Self.makeBuf(device, mesh.vertAdj8)
        bufFaceAdj4   = Self.makeBuf(device, mesh.faceAdj4)
        bufFaceEdges4 = Self.makeBuf(device, faceEdges4Arr)
        bufEdgeAdj8   = Self.makeBuf(device, mesh.edgeAdj8)

        // ST-kNN buffers (4B faceHashSlots keeps the 64K-bucket 32K hash table at 2 MB, L2-resident)
        var hb: UInt32 = 16384
        while Int(hb) < max(f, e) && hb < 131072 { hb <<= 1 }
        self.hashBuckets = hb

        bufFaceHashCount = Self.makeZeroBuf(device, Int(hb) * 4)
        bufFaceHashMask  = Self.makeZeroBuf(device, Int(hb / 32) * 4)
        bufFaceHashSlots = Self.makeZeroBuf(device, Int(hb) * 8 * 4)
        bufVtCandA       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufVtCandB       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * 4)))
        bufEeCandA       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))
        bufEeCandB       = Self.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * 4)))

        stU.vertexCount = UInt32(v)
        stU.faceCount = UInt32(f)
        stU.edgeCount = UInt32(e)
        stU.maxVtPairs = UInt32(maxVtPairs)
        stU.maxEePairs = UInt32(maxEePairs)
        stU.hashBuckets = hb
        stU.hashMask = hb - 1
        stU.queryRadiusSq = config.queryRadius * config.queryRadius
        stU.invCellSize = 1.0 / (config.queryRadius * 1.72)

        // BVH8 layout + component-aware spatial-median ordering
        func buildBvh8Layout(_ count: Int, vertexCount: Int, maxPairs: Int) -> (Bvh8Params, [UInt32], Int) {
            var offsets = [UInt32](repeating: 0, count: 8)
            var counts  = [UInt32](repeating: 0, count: 8)
            var total: UInt32 = 0
            var cur = max(1, (count + 7) / 8)
            var lvl = 0
            while true {
                offsets[lvl] = total
                counts[lvl] = UInt32(cur)
                total += UInt32(cur)
                lvl += 1
                if cur == 1 || lvl >= 8 { break }
                cur = (cur + 7) / 8
            }
            var p = Bvh8Params()
            p.vertexCount = UInt32(vertexCount)
            p.primCount = UInt32(count)
            p.numLevels = UInt32(lvl)
            p.maxPairs = UInt32(maxPairs)
            p.queryRadius = config.queryRadius
            p.queryRadiusSq = config.queryRadius * config.queryRadius
            p.levelOffset = (offsets[0], offsets[1], offsets[2], offsets[3], offsets[4], offsets[5], offsets[6], offsets[7])
            p.levelCount  = (counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7])
            return (p, counts, Int(total))
        }

        let (fBvh8, fCounts, fTotal) = buildBvh8Layout(f, vertexCount: v, maxPairs: maxVtPairs)
        let (eBvh8, eCounts, eTotal) = buildBvh8Layout(e, vertexCount: v, maxPairs: maxEePairs)
        self.bvh8FaceU = fBvh8
        self.bvh8EdgeU = eBvh8
        self.bvh8FaceLevelCounts = fCounts
        self.bvh8EdgeLevelCounts = eCounts

        var vertCentroids = [SIMD3<Float>](repeating: .zero, count: v)
        for i in 0..<v {
            vertCentroids[i] = SIMD3<Float>(mesh.restPositions[i*3], mesh.restPositions[i*3+1], mesh.restPositions[i*3+2])
        }
        var faceCentroids = [SIMD3<Float>](repeating: .zero, count: f)
        var faceComps = [UInt32](repeating: 0, count: f)
        for i in 0..<f {
            let a = Int(mesh.faces[i*3]), b = Int(mesh.faces[i*3+1]), c = Int(mesh.faces[i*3+2])
            faceCentroids[i] = (vertCentroids[a] + vertCentroids[b] + vertCentroids[c]) * (1.0 / 3.0)
            faceComps[i] = mesh.compIds[a]
        }
        var edgeCentroids = [SIMD3<Float>](repeating: .zero, count: e)
        var edgeComps = [UInt32](repeating: 0, count: e)
        for i in 0..<e {
            let a = Int(mesh.edges[i*2]), b = Int(mesh.edges[i*2+1])
            edgeCentroids[i] = (vertCentroids[a] + vertCentroids[b]) * 0.5
            edgeComps[i] = mesh.compIds[a]
        }

        let faceOrder = CollisionMesh.buildBvh8Order(centroids: faceCentroids, compIds: faceComps, numLevels: Int(fBvh8.numLevels))
        var faceVerts = [SIMD4<UInt32>](repeating: .zero, count: f)
        for k in 0..<f {
            let fid = Int(faceOrder[k])
            faceVerts[k] = SIMD4<UInt32>(mesh.faces[fid*3], mesh.faces[fid*3+1], mesh.faces[fid*3+2], UInt32(fid))
        }
        let edgeOrder = CollisionMesh.buildBvh8Order(centroids: edgeCentroids, compIds: edgeComps, numLevels: Int(eBvh8.numLevels))
        var edgeVerts = [SIMD4<UInt32>](repeating: .zero, count: e)
        for k in 0..<e {
            let eid = Int(edgeOrder[k])
            edgeVerts[k] = SIMD4<UInt32>(mesh.edges[eid*2], mesh.edges[eid*2+1], UInt32(eid), 0)
        }
        let vOrderLevels = max(1, Int(ceil(log(Double(max(1, (v + 7) / 8))) / log(8.0))) + 1)
        let vertOrder = CollisionMesh.buildBvh8Order(centroids: vertCentroids, compIds: mesh.compIds, numLevels: vOrderLevels)

        bufBvh8FaceVerts    = Self.makeBuf(device, faceVerts)
        bufBvh8EdgeVerts    = Self.makeBuf(device, edgeVerts)
        bufBvh8VertOrder    = Self.makeBuf(device, vertOrder)
        bufBvh8FaceNodes    = Self.makeZeroBuf(device, max(1, fTotal) * 96)
        bufBvh8EdgeNodes    = Self.makeZeroBuf(device, max(1, eTotal) * 96)
        bufPos4             = Self.makeZeroBuf(device, max(1, v) * 16)
        bufBvh8FaceScratchA = Self.makeZeroBuf(device, max(1, (f + 511) / 512) * 32)
        bufBvh8FaceScratchB = Self.makeZeroBuf(device, max(1, ((f + 511) / 512 + 255) / 256) * 32)
        bufBvh8EdgeScratchA = Self.makeZeroBuf(device, max(1, (e + 511) / 512) * 32)
        bufBvh8EdgeScratchB = Self.makeZeroBuf(device, max(1, ((e + 511) / 512 + 255) / 256) * 32)

        // Standalone buffers
        bufStandalonePos      = Self.makeBuf(device, mesh.restPositions)
        bufStandaloneVtV      = Self.makeZeroBuf(device, maxVtPairs * 4)
        bufStandaloneVtF      = Self.makeZeroBuf(device, maxVtPairs * 4)
        bufStandaloneEe0      = Self.makeZeroBuf(device, maxEePairs * 4)
        bufStandaloneEe1      = Self.makeZeroBuf(device, maxEePairs * 4)
        bufStandaloneCounters = Self.makeZeroBuf(device, 64)
    }

    /// Reset temporal candidate caches (call on simulation reset / teleport).
    public func reset() {
        let v = mesh.vertexCount
        let e = mesh.edgeCount
        memset(bufVtCandA.contents(), 0xFF, v * 4 * 4)
        memset(bufVtCandB.contents(), 0xFF, v * 4 * 4)
        memset(bufEeCandA.contents(), 0xFF, e * 4 * 4)
        memset(bufEeCandB.contents(), 0xFF, e * 4 * 4)
        stepCounter = 0
    }

    /// Zero-copy GPU encoding directly into the caller's `MTLComputeCommandEncoder`.
    /// `counters` must hold `atomic_uint[0] = vtCount`, `atomic_uint[1] = eeCount`.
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
    ) {
        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        let qR = (queryRadius ?? 0) > 0 ? queryRadius! : config.queryRadius
        let maxVt = UInt32(overrideMaxVt ?? self.maxVtPairs)
        let maxEe = UInt32(overrideMaxEe ?? self.maxEePairs)

        if config.backend == .bvh8 {
            let stride = max(1, config.bvhStride)
            let doBvh = (Int(stepCounter) % stride) == 0
            stepCounter &+= 1
            if !doBvh { return }

            bvh8FaceU.queryRadius = qR; bvh8FaceU.queryRadiusSq = qR * qR; bvh8FaceU.maxPairs = maxVt
            bvh8EdgeU.queryRadius = qR; bvh8EdgeU.queryRadiusSq = qR * qR; bvh8EdgeU.maxPairs = maxEe

            let fTg = (f + 511) / 512
            let eTg = (e + 511) / 512
            let vTg = (v + 511) / 512
            enc.setComputePipelineState(psoBvh8RefitBothBottom)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
            enc.setBuffer(bufPos, offset: 0, index: 2)
            enc.setBuffer(bufBvh8FaceVerts, offset: 0, index: 3)
            enc.setBuffer(bufBvh8EdgeVerts, offset: 0, index: 4)
            enc.setBuffer(bufBvh8FaceNodes, offset: 0, index: 5)
            enc.setBuffer(bufBvh8EdgeNodes, offset: 0, index: 6)
            enc.setBuffer(bufBvh8FaceScratchA, offset: 0, index: 7)
            enc.setBuffer(bufBvh8EdgeScratchA, offset: 0, index: 8)
            enc.setBuffer(bufPos4, offset: 0, index: 9)
            enc.setBuffer(counters, offset: 0, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: fTg + eTg + vTg, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            var startLvl: UInt32 = 3
            var useAAsInput = true
            while startLvl < bvh8FaceU.numLevels || startLvl < bvh8EdgeU.numLevels {
                let fIn = (startLvl < bvh8FaceU.numLevels) ? bvh8FaceLevelCounts[Int(startLvl - 1)] : 0
                let eIn = (startLvl < bvh8EdgeU.numLevels) ? bvh8EdgeLevelCounts[Int(startLvl - 1)] : 0
                let fUpTg = (fIn > 0) ? ((Int(fIn) + 255) / 256) : 0
                let eUpTg = (eIn > 0) ? ((Int(eIn) + 255) / 256) : 0
                var up = Bvh8UpperParams(startLevel: startLvl, faceInCount: fIn, edgeInCount: eIn, faceTgCount: UInt32(fUpTg))
                enc.setComputePipelineState(psoBvh8RefitBothUpper)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
                enc.setBytes(&up, length: MemoryLayout<Bvh8UpperParams>.stride, index: 2)
                enc.setBuffer(useAAsInput ? bufBvh8FaceScratchA : bufBvh8FaceScratchB, offset: 0, index: 3)
                enc.setBuffer(useAAsInput ? bufBvh8EdgeScratchA : bufBvh8EdgeScratchB, offset: 0, index: 4)
                enc.setBuffer(bufBvh8FaceNodes, offset: 0, index: 5)
                enc.setBuffer(bufBvh8EdgeNodes, offset: 0, index: 6)
                enc.setBuffer(useAAsInput ? bufBvh8FaceScratchB : bufBvh8FaceScratchA, offset: 0, index: 7)
                enc.setBuffer(useAAsInput ? bufBvh8EdgeScratchB : bufBvh8EdgeScratchA, offset: 0, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: fUpTg + eUpTg, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                startLvl += 3
                useAAsInput.toggle()
            }

            let qTgSize = 128
            var vtTgCount = UInt32((v + qTgSize - 1) / qTgSize)
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            enc.setComputePipelineState(psoBvh8QueryBoth)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<Bvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<Bvh8Params>.stride, index: 1)
            enc.setBytes(&vtTgCount, length: 4, index: 2)
            enc.setBuffer(bufPos4, offset: 0, index: 3)
            enc.setBuffer(bufBvh8VertOrder, offset: 0, index: 4)
            enc.setBuffer(bufBvh8FaceVerts, offset: 0, index: 5)
            enc.setBuffer(bufBvh8EdgeVerts, offset: 0, index: 6)
            enc.setBuffer(bufBvh8FaceNodes, offset: 0, index: 7)
            enc.setBuffer(bufBvh8EdgeNodes, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(eePair0, offset: 0, index: 12)
            enc.setBuffer(eePair1, offset: 0, index: 13)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
            enc.dispatchThreadgroups(MTLSize(width: Int(vtTgCount) + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            return
        }

        // --- ST-kNN (Spatio-Temporal k-NN Graph-JFA + Rotating Lossy Hash Sampler) ---
        let curDetect = stepCounter
        let doHash: UInt32
        if config.hashStride <= 0 {
            doHash = 0
        } else {
            doHash = (Int(curDetect) % config.hashStride) == 0 ? 1 : 0
        }
        stU.maxVtPairs = maxVt
        stU.maxEePairs = maxEe
        stU.faceRotOffset = f > 0 ? UInt32((UInt64(curDetect) * 4099) % UInt64(f)) : 0
        stU.doHash = doHash
        stU.queryRadiusSq = qR * qR
        stU.invCellSize = 1.0 / (qR * 1.72)
        stepCounter &+= 1

        let ping = (curDetect & 1) == 0
        let vtIn  = ping ? bufVtCandA : bufVtCandB
        let vtOut = ping ? bufVtCandB : bufVtCandA
        let eeIn  = ping ? bufEeCandA : bufEeCandB
        let eeOut = ping ? bufEeCandB : bufEeCandA

        // Pass 1: Zero pair counters (+ hash counts & 8KB L1 occupancy bitmask when doHash != 0) and pack pos4.
        enc.setComputePipelineState(psoStClear)
        enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
        enc.setBuffer(bufFaceHashCount, offset: 0, index: 1)
        enc.setBuffer(bufPos, offset: 0, index: 2)
        enc.setBuffer(counters, offset: 0, index: 3)
        enc.setBuffer(bufVertComp, offset: 0, index: 4)
        enc.setBuffer(bufPos4, offset: 0, index: 5)
        enc.setBuffer(bufFaceHashMask, offset: 0, index: 6)
        let clearThreads = doHash != 0 ? max(v, (Int(hashBuckets) + 3) / 4) : max(1, v)
        enc.dispatchThreadgroups(MTLSize(width: (clearThreads + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // Pass 2 (even substeps): Populate lossy rotating direct-slot face hash + L1 occupancy bitmask.
        if doHash != 0 && f > 0 {
            enc.setComputePipelineState(psoStInsert)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufPos4, offset: 0, index: 1)
            enc.setBuffer(bufFaces4, offset: 0, index: 2)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 3)
            enc.setBuffer(bufFaceHashSlots, offset: 0, index: 4)
            enc.setBuffer(bufFaceHashMask, offset: 0, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (f + 255) / 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        // Pass 3: Morton-ordered VT spatio-temporal propagation + L1 bitmask probe + Top-4 emit.
        if v > 0 {
            enc.setComputePipelineState(psoStVt)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufPos4, offset: 0, index: 1)
            enc.setBuffer(bufFaces4, offset: 0, index: 2)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 3)
            enc.setBuffer(bufFaceAdj4, offset: 0, index: 4)
            enc.setBuffer(bufFaceHashCount, offset: 0, index: 5)
            enc.setBuffer(bufFaceHashSlots, offset: 0, index: 6)
            enc.setBuffer(vtIn, offset: 0, index: 7)
            enc.setBuffer(vtOut, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(bufFaceHashMask, offset: 0, index: 12)
            enc.setBuffer(bufBvh8VertOrder, offset: 0, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: (v + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        // Pass 4: Morton-ordered canonical VT-derived + Graph-JFA EE propagation + Top-4 emit.
        if e > 0 {
            enc.setComputePipelineState(psoStEe)
            enc.setBytes(&stU, length: MemoryLayout<StKnnParams>.stride, index: 0)
            enc.setBuffer(bufPos4, offset: 0, index: 1)
            enc.setBuffer(bufEdges, offset: 0, index: 2)
            enc.setBuffer(bufEdgeAdj8, offset: 0, index: 3)
            enc.setBuffer(vtOut, offset: 0, index: 4)
            enc.setBuffer(bufFaceEdges4, offset: 0, index: 5)
            enc.setBuffer(eeIn, offset: 0, index: 6)
            enc.setBuffer(eeOut, offset: 0, index: 7)
            enc.setBuffer(counters, offset: 0, index: 8)
            enc.setBuffer(eePair0, offset: 0, index: 9)
            enc.setBuffer(eePair1, offset: 0, index: 10)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 11)
            enc.setBuffer(bufBvh8EdgeVerts, offset: 0, index: 12)
            enc.dispatchThreadgroups(MTLSize(width: (e + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    /// Standalone synchronous detect from CPU float pointer (used by C ABI, Python, and benchmarks).
    public func detectRaw(
        positionsPtr: UnsafePointer<Float>,
        queryRadius: Float,
        outVtV: UnsafeMutablePointer<UInt32>?,
        outVtF: UnsafeMutablePointer<UInt32>?,
        outEe0: UnsafeMutablePointer<UInt32>?,
        outEe1: UnsafeMutablePointer<UInt32>?
    ) -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let v = mesh.vertexCount
        bufStandalonePos.contents().copyMemory(from: positionsPtr, byteCount: v * 12)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        encodeDetect(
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
        cmd.commit()
        cmd.waitUntilCompleted()

        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        let cnts = bufStandaloneCounters.contents().bindMemory(to: UInt32.self, capacity: 2)
        let vtCnt = min(Int(cnts[0]), maxVtPairs)
        let eeCnt = min(Int(cnts[1]), maxEePairs)

        if let dstV = outVtV, let dstF = outVtF, vtCnt > 0 {
            dstV.update(from: bufStandaloneVtV.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
            dstF.update(from: bufStandaloneVtF.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
        }
        if let dst0 = outEe0, let dst1 = outEe1, eeCnt > 0 {
            dst0.update(from: bufStandaloneEe0.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
            dst1.update(from: bufStandaloneEe1.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
        }
        return (vtCnt, eeCnt, gpuMs)
    }

    public func detect(positions: [Float], queryRadius: Float? = nil) -> CollisionResult {
        let qR = queryRadius ?? config.queryRadius
        var vtV = [UInt32](repeating: 0, count: maxVtPairs)
        var vtF = [UInt32](repeating: 0, count: maxVtPairs)
        var ee0 = [UInt32](repeating: 0, count: maxEePairs)
        var ee1 = [UInt32](repeating: 0, count: maxEePairs)
        let res = positions.withUnsafeBufferPointer { pBuf in
            detectRaw(
                positionsPtr: pBuf.baseAddress!,
                queryRadius: qR,
                outVtV: &vtV, outVtF: &vtF,
                outEe0: &ee0, outEe1: &ee1
            )
        }
        return CollisionResult(
            vtV: Array(vtV.prefix(res.vtCount)),
            vtF: Array(vtF.prefix(res.vtCount)),
            ee0: Array(ee0.prefix(res.eeCount)),
            ee1: Array(ee1.prefix(res.eeCount)),
            gpuMs: res.gpuMs
        )
    }
}
