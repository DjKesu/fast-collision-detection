import Foundation
import Metal
import simd

/// Fixed parameters for meshlet-knn (kept in sync with MeshletKnn.metal).
private enum MeshletConfig {
    static let maxFacesPerMeshlet = 32              // 8 x 4-wide FP16 TriBox4 blocks
    static let maxVertsPerMeshlet = 32              // 1:1 with 32-lane SIMDgroup cooperative staging
    static let maxClusterVerts = 32                 // one query vertex per SIMD lane
    static let meshletDiagRadiusMult: Float = 7.0   // diameter cap equalizes coarse meshlets to fine scale
    static let coarseEdgeRadiusMult: Float = 2.0    // faces with edge > 2r use the coarse diameter cap
    static let longEdgeRadiusMult: Float = 2.1      // edges longer than 2.1r use direct whole-edge discovery
    static let clusterDiagRadiusMult: Float = 14.0  // caps query-cluster AABB diagonal for tight culling
    static let sgPerTg = 2                          // 64 threads per discovery VT / long-EE threadgroup
    static let reuseVtTgSize = 128                  // threadgroup width for reuse VT
    static let eeTgSize = 128                       // threadgroup width for EE reuse / discovery
}

/// Cached Metal compute pipelines for meshlet-knn.
private final class MeshletPipelines {
    private static let cache: NSCache<NSString, MeshletPipelines> = {
        let c = NSCache<NSString, MeshletPipelines>()
        c.countLimit = 8
        return c
    }()
    private static let lock = NSLock()

    static func load(device: MTLDevice, hasLongEdges: Bool) throws -> MeshletPipelines {
        let key = "\(ObjectIdentifier(device))_\(hasLongEdges ? 1 : 0)" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let created = try MeshletPipelines(device: device, hasLongEdges: hasLongEdges)
        cache.setObject(created, forKey: key)
        return created
    }

    let clearInit, gatherPosCfl, buildBoxes, queryVt, reuseVt, queryEeLong, queryEe, reuseEe, reuseEeScat: MTLComputePipelineState

    private init(device: MTLDevice, hasLongEdges: Bool) throws {
        guard let url = Bundle.module.url(forResource: "MeshletKnn", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled MeshletKnn.metal"])
        }
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }
        let lib = try device.makeLibrary(source: try String(contentsOf: url, encoding: .utf8), options: opts)
        func pso(_ name: String, scatter: Bool = false) throws -> MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var s = scatter
            var l = hasLongEdges
            constants.setConstantValue(&s, type: .bool, index: 0)
            constants.setConstantValue(&l, type: .bool, index: 1)
            let fn = try lib.makeFunction(name: name, constantValues: constants)
            return try device.makeComputePipelineState(function: fn)
        }
        clearInit    = try pso("ms_clear_init")
        gatherPosCfl = try pso("ms_gather_pos_cfl")
        buildBoxes   = try pso("ms_build_boxes")
        queryVt      = try pso("ms_query_vt")
        reuseVt      = try pso("ms_reuse_vt")
        queryEeLong  = try pso("ms_query_ee_long")
        queryEe      = try pso("ms_query_ee")
        reuseEe      = try pso("ms_reuse_ee", scatter: false)
        reuseEeScat  = try pso("ms_reuse_ee", scatter: true)
    }
}

private struct MeshletParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var meshletCount: UInt32 = 0
    var queryClusterCount: UInt32 = 0
    var longEdgeCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var queryRadiusSq: Float = 0
    var flagSlot: UInt32 = 0
    var stepIdx: UInt32 = 0
    var vTgCount: UInt32 = 0
    var leafTgCount: UInt32 = 0
    var vtTgCount: UInt32 = 0
    var reuseVtTgCount: UInt32 = 0
    var eeTgCount: UInt32 = 0
    var longTgCount: UInt32 = 0
    var pad0: UInt32 = 0
}

private struct MeshletVertLocalMask {
    var m0: UInt32 = UInt32.max, m1: UInt32 = UInt32.max
    var inc0: UInt32 = 0, ring0: UInt32 = 0
    var inc1: UInt32 = 0, ring1: UInt32 = 0
}

/// Meshlet-knn GPU backend: <=32F/<=32V diameter-capped meshlets, FP16 spherical
/// triangle boxes, conservative oriented-slab SAT, cooperative SRAM vertex staging
/// for long edges, and bilateral CFL-gated temporal reuse.
final class MeshletKnn {
    let builtRadius: Float
    private(set) var lastRadius: Float

    private let pipelines: MeshletPipelines
    private let vertexCount: Int
    private let edgeCount: Int
    private var params = MeshletParams()
    private var parity = 0
    private var stepIdx: UInt32 = 0
    private var needsReset = true

    // Static topology & meshlet buffers
    private let bufReordToOrigV, bufMeshletOrigVerts, bufMeshletReordVerts: MTLBuffer
    private let bufMeshletFaceCount, bufMeshletFacesLocal: MTLBuffer
    private let bufMeshletFaceReordVerts, bufMeshletFaceReordEdges: MTLBuffer
    private let bufClusterSpan, bufLongEdgeIds: MTLBuffer
    private let bufReordVertAdj8, bufFaceAdj4: MTLBuffer
    private let bufReordEdgeInfo, bufReordEdgeAdjLo, bufReordEdgeAdjHi, bufReordEdgeHop4, bufVertLocalMask: MTLBuffer

    // Per-frame & temporal ping-pong buffers
    private let bufPos4, bufPrevPos4, bufTriBoxes: MTLBuffer
    private let bufMeshletBoxes32, bufMeshletSlabs32, bufSuperBoxes, bufDoDiscFlag, bufIndirect: MTLBuffer
    private let bufVtTop4SlotA, bufVtTop4SlotB, bufEeTop4A, bufEeTop4B, bufEeRevA, bufEeRevB: MTLBuffer
    private let bufEeLongCand, bufEeLongCnt: MTLBuffer

    private static func makeBuf<T>(_ device: MTLDevice, _ arr: [T]) -> MTLBuffer {
        let len = max(16, arr.count * MemoryLayout<T>.stride)
        let buf = device.makeBuffer(length: len, options: [.storageModeShared, .hazardTrackingModeUntracked])!
        if !arr.isEmpty {
            arr.withUnsafeBytes { buf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        return buf
    }

    private static func makePrivateBuf(_ device: MTLDevice, _ bytes: Int) -> MTLBuffer {
        device.makeBuffer(length: max(16, bytes), options: [.storageModePrivate, .hazardTrackingModeUntracked])!
    }

    private static func expandBits(_ v: UInt32) -> UInt32 {
        var x = v & 0x3FF
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8))  & 0x0300F00F
        x = (x | (x << 4))  & 0x030C30C3
        x = (x | (x << 2))  & 0x09249249
        return x
    }

    private static func morton3D(_ x: Float, _ y: Float, _ z: Float) -> UInt32 {
        let xx = UInt32(min(max(x * 1023.0, 0.0), 1023.0))
        let yy = UInt32(min(max(y * 1023.0, 0.0), 1023.0))
        let zz = UInt32(min(max(z * 1023.0, 0.0), 1023.0))
        return (expandBits(xx) << 2) | (expandBits(yy) << 1) | expandBits(zz)
    }

    private static func segDistSq(_ p1: SIMD3<Float>, _ q1: SIMD3<Float>,
                                  _ p2: SIMD3<Float>, _ q2: SIMD3<Float>) -> Float {
        let d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2
        let a = simd_length_squared(d1), e = simd_length_squared(d2)
        let invA: Float = (a > 1e-12) ? (1.0 / a) : 0.0
        let invE: Float = (e > 1e-12) ? (1.0 / e) : 0.0
        let f = simd_dot(d2, r), c = simd_dot(d1, r), b = simd_dot(d1, d2)
        let denom = a * e - b * b
        var s: Float = (denom > 1e-12 * a * e) ? min(max((b * f - c * e) / denom, 0.0), 1.0) : 0.0
        var t: Float = (b * s + f) * invE
        if t <= 0.0 { t = 0.0; s = min(max(-c * invA, 0.0), 1.0) }
        else if t >= 1.0 { t = 1.0; s = min(max((b - c) * invA, 0.0), 1.0) }
        return simd_length_squared((p1 + d1 * s) - (p2 + d2 * t))
    }

    private static func bvh8Levels(for count: Int) -> Int {
        var cur = max(1, (count + 7) / 8), lvl = 0
        while true {
            lvl += 1
            if cur == 1 || lvl >= 8 { return lvl }
            cur = (cur + 7) / 8
        }
    }

    private static func pushUnique4(_ out: inout SIMD4<UInt32>, _ count: inout Int, _ val: UInt32) {
        if count >= 4 { return }
        for j in 0..<count where out[j] == val { return }
        out[count] = val
        count += 1
    }

    private static func appendClusters(
        into spans: inout [SIMD2<UInt32>],
        baseOffset: Int,
        count n: Int,
        maxSize: Int,
        maxDiag: Float,
        posAt: (Int) -> SIMD3<Float>
    ) {
        var off = 0
        while off < n {
            var cnt = 0
            var cLo = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
            var cHi = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
            while off + cnt < n && cnt < maxSize {
                let p = posAt(off + cnt)
                let nLo = simd_min(cLo, p), nHi = simd_max(cHi, p)
                if maxDiag > 0 && cnt >= 4 && simd_length(nHi - nLo) > maxDiag { break }
                cLo = nLo; cHi = nHi
                cnt += 1
            }
            spans.append(SIMD2<UInt32>(UInt32(baseOffset + off), UInt32(cnt)))
            off += cnt
        }
    }

    init(device: MTLDevice, mesh: CollisionMesh, queryRadius: Float) throws {
        self.builtRadius = queryRadius
        self.lastRadius = queryRadius

        let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
        self.vertexCount = v
        self.edgeCount = e
        let maxF = MeshletConfig.maxFacesPerMeshlet
        let maxV = MeshletConfig.maxVertsPerMeshlet
        let maxMeshletDiag = MeshletConfig.meshletDiagRadiusMult * queryRadius
        let maxClusterDiag = MeshletConfig.clusterDiagRadiusMult * queryRadius

        // 1) Rest positions, face centroids/components, and incidence tables
        let restP = (0..<v).map {
            SIMD3<Float>(mesh.restPositions[$0 * 3], mesh.restPositions[$0 * 3 + 1], mesh.restPositions[$0 * 3 + 2])
        }
        var faceCent = [SIMD3<Float>](repeating: .zero, count: f)
        var faceComp = [UInt32](repeating: 0, count: f)
        var faceIsCoarse = [Bool](repeating: false, count: f)
        var vertFaces = [[Int]](repeating: [], count: v)
        var fullVertRing = [Set<Int>](repeating: [], count: v)
        let coarseEdgeThreshSq = pow(MeshletConfig.coarseEdgeRadiusMult * queryRadius, 2)
        for fi in 0..<f {
            let a = Int(mesh.faces[fi * 3]), b = Int(mesh.faces[fi * 3 + 1]), c = Int(mesh.faces[fi * 3 + 2])
            let pa = restP[a], pb = restP[b], pc = restP[c]
            faceCent[fi] = (pa + pb + pc) / 3.0
            faceComp[fi] = mesh.compIds[a]
            let maxE2 = max(simd_length_squared(pb - pa),
                            max(simd_length_squared(pc - pb), simd_length_squared(pa - pc)))
            faceIsCoarse[fi] = (maxE2 > coarseEdgeThreshSq)
            vertFaces[a].append(fi); vertFaces[b].append(fi); vertFaces[c].append(fi)
            fullVertRing[a].insert(b); fullVertRing[a].insert(c)
            fullVertRing[b].insert(a); fullVertRing[b].insert(c)
            fullVertRing[c].insert(a); fullVertRing[c].insert(b)
        }

        // Exact edge-sharing adjacency for BFS meshlet packing
        var faceEdgeNbrs = [[Int]](repeating: [], count: f)
        var edgeOrigFaces = [[Int]](repeating: [], count: e)
        for fi in 0..<f {
            for k in 0..<3 {
                let fe = mesh.faceEdges[fi * 3 + k]
                if fe != UInt32.max && Int(fe) < e { edgeOrigFaces[Int(fe)].append(fi) }
            }
        }
        for fi in 0..<f {
            for k in 0..<3 {
                let fe = mesh.faceEdges[fi * 3 + k]
                if fe == UInt32.max || Int(fe) >= e { continue }
                for nb in edgeOrigFaces[Int(fe)] where nb != fi {
                    if !faceEdgeNbrs[fi].contains(nb) { faceEdgeNbrs[fi].append(nb) }
                }
            }
        }

        // 2) Component-sorted BVH8 spatial face order for coherent BFS seeds
        let seedOrder = CollisionMesh.buildBvh8Order(
            centroids: faceCent, compIds: faceComp, numLevels: Self.bvh8Levels(for: f)
        ).map { Int($0) }

        // 3) Compact scale-stratified diameter-capped <=32F / <=32V meshlet growth
        var faceDone = [Bool](repeating: false, count: f)
        var faceUnassignedDeg = faceEdgeNbrs.map { $0.count }
        var vertMark = [Int](repeating: -1, count: v)
        var candMark = [Int](repeating: -1, count: f)
        var meshletOrigFaces = [[Int]]()
        var meshletVertLists = [[Int]]()
        var meshletCompList = [UInt32]()
        var meshletCentList = [SIMD3<Float>]()

        var cands = [Int](); cands.reserveCapacity(128)
        var nextSeeds = [Int](); nextSeeds.reserveCapacity(64)
        let invAvgEdge2: Float = 1.0 / max(mesh.avgEdgeLen * mesh.avgEdgeLen, 1e-8)
        var seedCursor = 0, curEpoch = 0

        while true {
            var seed = -1, bestDeg = Int.max, bestSeedIdx = -1
            for i in 0..<nextSeeds.count {
                let s = nextSeeds[i]
                if !faceDone[s] && faceUnassignedDeg[s] < bestDeg {
                    bestDeg = faceUnassignedDeg[s]; seed = s; bestSeedIdx = i
                }
            }
            if bestSeedIdx >= 0 {
                nextSeeds[bestSeedIdx] = nextSeeds[nextSeeds.count - 1]
                nextSeeds.removeLast()
            } else {
                while seedCursor < f {
                    let cand = seedOrder[seedCursor]; seedCursor += 1
                    if !faceDone[cand] { seed = cand; break }
                }
            }
            if seed < 0 { break }

            curEpoch += 1
            let comp = faceComp[seed]
            let isCoarseSeed = faceIsCoarse[seed]
            var curFaces = [Int](); curFaces.reserveCapacity(maxF)
            var curVerts = [Int](); curVerts.reserveCapacity(maxV)
            var curLo = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
            var curHi = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
            var centSum = SIMD3<Float>.zero
            cands.removeAll(keepingCapacity: true)

            func addFace(_ fi: Int) {
                faceDone[fi] = true
                for nf in faceEdgeNbrs[fi] { faceUnassignedDeg[nf] -= 1 }
                let a = Int(mesh.faces[fi * 3]), b = Int(mesh.faces[fi * 3 + 1]), c = Int(mesh.faces[fi * 3 + 2])
                curLo = simd_min(curLo, simd_min(restP[a], simd_min(restP[b], restP[c])))
                curHi = simd_max(curHi, simd_max(restP[a], simd_max(restP[b], restP[c])))
                curFaces.append(fi)
                centSum += faceCent[fi]
                for vi in [a, b, c] where vertMark[vi] != curEpoch {
                    vertMark[vi] = curEpoch
                    curVerts.append(vi)
                }
                for nf in faceEdgeNbrs[fi] where !faceDone[nf] && candMark[nf] != curEpoch && faceComp[nf] == comp && faceIsCoarse[nf] == isCoarseSeed {
                    candMark[nf] = curEpoch
                    cands.append(nf)
                }
            }

            func pickBest(curCent: SIMD3<Float>, addW: Float, distW: Float, degW: Float) -> Int {
                var bestIdx = -1, bestScore = Float.greatestFiniteMagnitude
                for ci in 0..<cands.count {
                    let cf = cands[ci]
                    if faceDone[cf] || faceComp[cf] != comp || faceIsCoarse[cf] != isCoarseSeed { continue }
                    let va = Int(mesh.faces[cf * 3]), vb = Int(mesh.faces[cf * 3 + 1]), vc = Int(mesh.faces[cf * 3 + 2])
                    var added = 0
                    if vertMark[va] != curEpoch { added += 1 }
                    if vertMark[vb] != curEpoch && vb != va { added += 1 }
                    if vertMark[vc] != curEpoch && vc != va && vc != vb { added += 1 }
                    if curVerts.count + added > maxV { continue }
                    if isCoarseSeed && maxMeshletDiag > 0 {
                        let nLo = simd_min(curLo, simd_min(restP[va], simd_min(restP[vb], restP[vc])))
                        let nHi = simd_max(curHi, simd_max(restP[va], simd_max(restP[vb], restP[vc])))
                        if simd_length(nHi - nLo) > maxMeshletDiag { continue }
                    }
                    let d2 = simd_length_squared(faceCent[cf] - curCent) * invAvgEdge2
                    let score = Float(added) * addW + d2 * distW + Float(faceUnassignedDeg[cf]) * degW
                    if score < bestScore { bestScore = score; bestIdx = ci }
                }
                return bestIdx
            }

            addFace(seed)
            while curFaces.count < maxF {
                let curCent = centSum * (1.0 / Float(curFaces.count))
                var bestIdx = pickBest(curCent: curCent, addW: 3.0, distW: 0.25, degW: 0.15)
                if bestIdx < 0 {
                    for mv in curVerts {
                        for cf in vertFaces[mv] where !faceDone[cf] && candMark[cf] != curEpoch && faceComp[cf] == comp && faceIsCoarse[cf] == isCoarseSeed {
                            candMark[cf] = curEpoch
                            cands.append(cf)
                        }
                    }
                    bestIdx = pickBest(curCent: curCent, addW: 1.5, distW: 0.35, degW: 0.0)
                }
                if bestIdx < 0 { break }
                let chosen = cands[bestIdx]
                cands[bestIdx] = cands[cands.count - 1]; cands.removeLast()
                addFace(chosen)
            }
            nextSeeds.removeAll(keepingCapacity: true)
            for cf in cands where !faceDone[cf] { nextSeeds.append(cf) }

            meshletOrigFaces.append(curFaces)
            meshletVertLists.append(curVerts)
            meshletCompList.append(comp)
            meshletCentList.append(centSum / Float(max(1, curFaces.count)))
        }

        // Order meshlets by component + BVH8 top-down spatial order for tight SuperBox32 coherence
        let rawMCount = meshletOrigFaces.count
        let rawOrder: [Int] = rawMCount > 0
            ? CollisionMesh.buildBvh8Order(
                centroids: meshletCentList, compIds: meshletCompList, numLevels: Self.bvh8Levels(for: rawMCount)
              ).map { Int($0) }
            : []
        let mCount = max(1, rawOrder.count)

        // 4) Component-sorted BVH8 spatial vertex reorder + tight query clusters (no virtual vertices)
        let reordToOrigV = CollisionMesh.buildBvh8Order(
            centroids: restP, compIds: mesh.compIds, numLevels: Self.bvh8Levels(for: v)
        )
        var clusterSpans = [SIMD2<UInt32>]()
        var compStart = 0
        while compStart < v {
            let comp = mesh.compIds[Int(reordToOrigV[compStart])]
            var compEnd = compStart + 1
            while compEnd < v && mesh.compIds[Int(reordToOrigV[compEnd])] == comp { compEnd += 1 }
            let baseOff = compStart
            Self.appendClusters(into: &clusterSpans, baseOffset: baseOff, count: compEnd - compStart,
                                maxSize: MeshletConfig.maxClusterVerts, maxDiag: maxClusterDiag) { idx in
                restP[Int(reordToOrigV[baseOff + idx])]
            }
            compStart = compEnd
        }
        var origToReordV = [UInt32](repeating: 0, count: max(1, v))
        for rv in 0..<v { origToReordV[Int(reordToOrigV[rv])] = UInt32(rv) }

        var reordVertAdj8 = [UInt32](repeating: UInt32.max, count: max(1, v) * 8)
        for rv in 0..<v {
            let ov = Int(reordToOrigV[rv])
            for k in 0..<8 {
                let nb = mesh.vertAdj8[ov * 8 + k]
                if nb < UInt32(v) {
                    reordVertAdj8[rv * 8 + k] = origToReordV[Int(nb)]
                }
            }
        }

        // 5) Reorder edges spatially by endpoint order + identify long edges (> 2.1r)
        var edgeSortKeys = [(UInt64, UInt32)]()
        edgeSortKeys.reserveCapacity(e)
        for oe in 0..<e {
            let r0 = origToReordV[Int(mesh.edges[oe * 2])], r1 = origToReordV[Int(mesh.edges[oe * 2 + 1])]
            edgeSortKeys.append(((UInt64(min(r0, r1)) << 32) | UInt64(max(r0, r1)), UInt32(oe)))
        }
        edgeSortKeys.sort { $0.0 < $1.0 }

        var reordEdgeInfo = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e))
        var origToReordE = [UInt32](repeating: 0, count: max(1, e))
        var longEdgeReordList = [(UInt32, UInt32, UInt32)]() // (comp, morton, re)
        let longEdgeThreshSq = pow(MeshletConfig.longEdgeRadiusMult * queryRadius, 2)

        for re in 0..<e {
            let origE = edgeSortKeys[re].1
            origToReordE[Int(origE)] = UInt32(re)
            let a = Int(mesh.edges[Int(origE) * 2]), b = Int(mesh.edges[Int(origE) * 2 + 1])
            let isLong = simd_length_squared(restP[b] - restP[a]) > longEdgeThreshSq
            let edgeFlags = (mesh.compIds[a] << 1) | (isLong ? 1 : 0)
            reordEdgeInfo[re] = SIMD4<UInt32>(origToReordV[a], origToReordV[b], origE, edgeFlags)
            if isLong {
                longEdgeReordList.append((mesh.compIds[a], UInt32(re), UInt32(re)))
            }
        }

        // Order long edges spatially by component + Morton code (1 SIMDgroup per long edge; 0 on fine scenes)
        var longEdgeIds = [UInt32]()
        if !longEdgeReordList.isEmpty {
            var compLong = [UInt32: [UInt32]]()
            for (comp, _, re) in longEdgeReordList { compLong[comp, default: []].append(re) }
            for comp in compLong.keys.sorted() {
                let list = compLong[comp]!
                var lo = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
                var hi = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
                for re in list {
                    let ei = Int(reordEdgeInfo[Int(re)].z)
                    let mid = (restP[Int(mesh.edges[ei * 2])] + restP[Int(mesh.edges[ei * 2 + 1])]) * 0.5
                    lo = simd_min(lo, mid); hi = simd_max(hi, mid)
                }
                let ext = simd_max(hi - lo, SIMD3<Float>(repeating: 1e-6))
                var keys = [(UInt32, UInt32)]()
                keys.reserveCapacity(list.count)
                for re in list {
                    let ei = Int(reordEdgeInfo[Int(re)].z)
                    let mid = (restP[Int(mesh.edges[ei * 2])] + restP[Int(mesh.edges[ei * 2 + 1])]) * 0.5
                    let q = simd_clamp((mid - lo) / ext, .zero, SIMD3<Float>(repeating: 1))
                    keys.append((Self.morton3D(q.x, q.y, q.z), re))
                }
                keys.sort { $0.0 < $1.0 }
                for (_, re) in keys { longEdgeIds.append(re) }
            }
        }

        // 6) Pack <=32F / <=32V meshlet arrays (padded to 32V with valid vertex for branchless SRAM staging)
        var meshletOrigVerts = [UInt32](repeating: 0, count: mCount * maxV)
        var meshletReordVerts = [UInt32](repeating: 0, count: mCount * maxV)
        var meshletFaceCount = [UInt32](repeating: 0, count: mCount)
        var meshletFacesLocal = [UInt32](repeating: 0, count: mCount * maxF)
        var meshletFaceReordVerts = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: mCount * maxF)
        var meshletFaceReordEdges = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: mCount * maxF)
        var origFToSlot = [UInt32](repeating: UInt32.max, count: max(1, f))

        for (m, rawIdx) in rawOrder.enumerated() {
            let fids = meshletOrigFaces[rawIdx]
            let vList = meshletVertLists[rawIdx]
            let vCount = min(vList.count, maxV)
            let fallbackOrigV = vList.isEmpty ? UInt32(0) : UInt32(vList[0])
            let fallbackReordV = (Int(fallbackOrigV) < v) ? origToReordV[Int(fallbackOrigV)] : 0

            var localMap = [Int: UInt32](minimumCapacity: vCount)
            for lv in 0..<maxV {
                if lv < vCount {
                    let ov = vList[lv]
                    localMap[ov] = UInt32(lv)
                    meshletOrigVerts[m * maxV + lv] = UInt32(ov)
                    meshletReordVerts[m * maxV + lv] = origToReordV[ov]
                } else {
                    meshletOrigVerts[m * maxV + lv] = fallbackOrigV
                    meshletReordVerts[m * maxV + lv] = fallbackReordV
                }
            }

            meshletFaceCount[m] = UInt32(fids.count)
            var seenMeshletEdges = Set<UInt32>(minimumCapacity: fids.count * 2)
            for (fi, origF) in fids.enumerated() {
                let slot = m * maxF + fi
                origFToSlot[origF] = UInt32(slot)
                let oa = Int(mesh.faces[origF * 3]), ob = Int(mesh.faces[origF * 3 + 1]), oc = Int(mesh.faces[origF * 3 + 2])
                let la = localMap[oa] ?? 0, lb = localMap[ob] ?? 0, lc = localMap[oc] ?? 0
                meshletFaceReordVerts[slot] = SIMD4<UInt32>(origToReordV[oa], origToReordV[ob], origToReordV[oc], UInt32(origF))

                let e0 = mesh.faceEdges[origF * 3], e1 = mesh.faceEdges[origF * 3 + 1], e2 = mesh.faceEdges[origF * 3 + 2]
                let re0 = (e0 != UInt32.max && Int(e0) < e) ? origToReordE[Int(e0)] : UInt32.max
                let re1 = (e1 != UInt32.max && Int(e1) < e) ? origToReordE[Int(e1)] : UInt32.max
                let re2 = (e2 != UInt32.max && Int(e2) < e) ? origToReordE[Int(e2)] : UInt32.max
                var uniqMask: UInt32 = 0
                if re0 != UInt32.max && seenMeshletEdges.insert(re0).inserted { uniqMask |= 1 }
                if re1 != UInt32.max && seenMeshletEdges.insert(re1).inserted { uniqMask |= 2 }
                if re2 != UInt32.max && seenMeshletEdges.insert(re2).inserted { uniqMask |= 4 }
                meshletFacesLocal[slot] = la | (lb << 8) | (lc << 16) | (uniqMask << 24)
                var maxOrigE: UInt32 = 0
                if e0 != UInt32.max && Int(e0) < e { maxOrigE = max(maxOrigE, e0) }
                if e1 != UInt32.max && Int(e1) < e { maxOrigE = max(maxOrigE, e1) }
                if e2 != UInt32.max && Int(e2) < e { maxOrigE = max(maxOrigE, e2) }
                meshletFaceReordEdges[slot] = SIMD4<UInt32>(re0, re1, re2, maxOrigE)
            }
        }

        // Face adjacency (slot-indexed)
        var faceAdj4 = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: mCount * maxF)
        for m in 0..<mCount {
            let fCnt = Int(meshletFaceCount[m])
            for fi in 0..<fCnt {
                let slot = m * maxF + fi
                let origF = Int(meshletFaceReordVerts[slot].w)
                var out = SIMD4<UInt32>(repeating: UInt32.max), cnt = 0
                for k in 0..<4 {
                    let nf = mesh.faceAdj4[origF * 4 + k]
                    if nf != UInt32.max && Int(nf) < f {
                        let nSlot = origFToSlot[Int(nf)]
                        if nSlot != UInt32.max { Self.pushUnique4(&out, &cnt, nSlot) }
                    }
                }
                faceAdj4[slot] = out
            }
        }

        // Edge adjacency: 8 immediate neighbors + 4 two-hop neighbors (delta-16 when in range)
        var reordEdgeAdj8 = [UInt32](repeating: UInt32.max, count: max(1, e) * 8)
        for re in 0..<e {
            let origE = Int(reordEdgeInfo[re].z)
            let base = re * 8
            var cnt = 0
            func pushUnique8(_ val: UInt32) {
                if cnt >= 8 || val == UInt32(re) { return }
                for j in 0..<cnt where reordEdgeAdj8[base + j] == val { return }
                reordEdgeAdj8[base + cnt] = val
                cnt += 1
            }
            for origF in edgeOrigFaces[origE] {
                for k in 0..<3 {
                    let fe = mesh.faceEdges[origF * 3 + k]
                    if fe != UInt32.max && Int(fe) < e && Int(fe) != origE {
                        pushUnique8(origToReordE[Int(fe)])
                    }
                }
            }
            for k in 0..<8 where cnt < 8 {
                let ne = mesh.edgeAdj8[origE * 8 + k]
                if ne == UInt32.max || Int(ne) >= e { break }
                pushUnique8(origToReordE[Int(ne)])
            }
        }

        // Topological 2-ring non-1-ring edges (origO > origE) to seed open EE slots on discovery
        var origVertEdges = [[UInt32]](repeating: [], count: v)
        for oe in 0..<e {
            origVertEdges[Int(mesh.edges[oe * 2])].append(UInt32(oe))
            origVertEdges[Int(mesh.edges[oe * 2 + 1])].append(UInt32(oe))
        }
        var reordEdgeHop4 = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e))
        var vMark1 = [Int32](repeating: -1, count: v), vMark2 = [Int32](repeating: -1, count: v)
        var ring1 = [Int](), ring2 = [Int]()
        ring1.reserveCapacity(20); ring2.reserveCapacity(48)
        for re in 0..<e {
            let origE = Int(reordEdgeInfo[re].z), stamp = Int32(re)
            let a = Int(mesh.edges[origE * 2]), b = Int(mesh.edges[origE * 2 + 1])
            ring1.removeAll(keepingCapacity: true); ring2.removeAll(keepingCapacity: true)
            vMark1[a] = stamp; ring1.append(a)
            if b != a { vMark1[b] = stamp; ring1.append(b) }
            for u in [a, b] {
                for k in 0..<8 {
                    let nb = mesh.vertAdj8[u * 8 + k]
                    if nb == UInt32.max { break }
                    let ni = Int(nb)
                    if vMark1[ni] != stamp { vMark1[ni] = stamp; ring1.append(ni) }
                }
            }
            for r1v in ring1 {
                for k in 0..<8 {
                    let r2 = mesh.vertAdj8[r1v * 8 + k]
                    if r2 == UInt32.max { break }
                    let r2i = Int(r2)
                    if vMark1[r2i] != stamp && vMark2[r2i] != stamp { vMark2[r2i] = stamp; ring2.append(r2i) }
                }
            }
            var hopCands = [(Float, UInt32)]()
            hopCands.reserveCapacity(32)
            var seenCand = [UInt32]()
            seenCand.reserveCapacity(32)
            let pa0 = restP[a], pa1 = restP[b]
            let localCreaseThreshSq: Float = 0.0028 * 0.0028
            for r1v in ring1 where r1v != a && r1v != b {
                for candOrigE in origVertEdges[r1v] where Int(candOrigE) > origE {
                    let ea = Int(mesh.edges[Int(candOrigE) * 2]), eb = Int(mesh.edges[Int(candOrigE) * 2 + 1])
                    if ea == a || ea == b || eb == a || eb == b { continue }
                    let cRe = origToReordE[Int(candOrigE)]
                    if seenCand.contains(cRe) { continue }
                    let d2 = Self.segDistSq(pa0, pa1, restP[ea], restP[eb])
                    if d2 < localCreaseThreshSq {
                        seenCand.append(cRe)
                        hopCands.append((d2, cRe))
                    }
                }
            }
            for r2i in ring2 {
                for candOrigE in origVertEdges[r2i] where Int(candOrigE) > origE {
                    let ea = Int(mesh.edges[Int(candOrigE) * 2]), eb = Int(mesh.edges[Int(candOrigE) * 2 + 1])
                    if vMark1[ea] == stamp || vMark1[eb] == stamp { continue }
                    let cRe = origToReordE[Int(candOrigE)]
                    if seenCand.contains(cRe) { continue }
                    seenCand.append(cRe)
                    let d2 = Self.segDistSq(pa0, pa1, restP[ea], restP[eb])
                    hopCands.append((d2, cRe))
                }
            }
            hopCands.sort { $0.0 < $1.0 }
            var hop = SIMD4<UInt32>(repeating: UInt32.max)
            for k in 0..<min(4, hopCands.count) { hop[k] = hopCands[k].1 }
            if !hopCands.isEmpty && hopCands[0].0 < localCreaseThreshSq {
                hop[0] |= 0x8000_0000
            }
            reordEdgeHop4[re] = hop
        }

        // Split edge adjacency into SoA Lo (primary 4) and Hi (extra 4) for dense cache-line packing
        var reordEdgeAdjLo = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e))
        var reordEdgeAdjHi = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(repeating: UInt32.max), count: max(1, e))
        for re in 0..<e {
            let b8 = re * 8
            reordEdgeAdjLo[re] = SIMD4<UInt32>(reordEdgeAdj8[b8], reordEdgeAdj8[b8 + 1], reordEdgeAdj8[b8 + 2], reordEdgeAdj8[b8 + 3])
            reordEdgeAdjHi[re] = SIMD4<UInt32>(reordEdgeAdj8[b8 + 4], reordEdgeAdj8[b8 + 5], reordEdgeAdj8[b8 + 6], reordEdgeAdj8[b8 + 7])
        }

        // 7) Top-2 local meshlets per vertex with exact incident & full-1-ring face bitmasks
        var vertLocalMask = [MeshletVertLocalMask](repeating: MeshletVertLocalMask(), count: max(1, v))
        var rvIncidentFaces = [[(UInt32, UInt32)]](repeating: [], count: v)
        for m in 0..<mCount {
            for fi in 0..<Int(meshletFaceCount[m]) {
                let fv = meshletFaceReordVerts[m * maxF + fi], bit = UInt32(1) << UInt32(fi)
                let ra = Int(fv.x), rb = Int(fv.y), rc = Int(fv.z)
                rvIncidentFaces[ra].append((UInt32(m), bit))
                if rb != ra { rvIncidentFaces[rb].append((UInt32(m), bit)) }
                if rc != ra && rc != rb { rvIncidentFaces[rc].append((UInt32(m), bit)) }
            }
        }
        for rv in 0..<v {
            var mMap = [UInt32: (inc: UInt32, ring: UInt32)]()
            for (m, bit) in rvIncidentFaces[rv] { mMap[m, default: (0, 0)].inc |= bit }
            let ov = Int(reordToOrigV[rv])
            for nbOrig in fullVertRing[ov] {
                let nb = Int(origToReordV[nbOrig])
                for (m, bit) in rvIncidentFaces[nb] { mMap[m, default: (0, 0)].ring |= bit }
            }
            var res = MeshletVertLocalMask(), c0 = 0, c1 = 0
            for (m, pair) in mMap.sorted(by: { $0.key < $1.key }) {
                let inc = pair.inc, ring = pair.ring & ~inc, cnt = (inc | ring).nonzeroBitCount
                if cnt > c0 {
                    res.m1 = res.m0; c1 = c0; res.inc1 = res.inc0; res.ring1 = res.ring0
                    res.m0 = m; c0 = cnt; res.inc0 = inc; res.ring0 = ring
                } else if cnt > c1 {
                    res.m1 = m; c1 = cnt; res.inc1 = inc; res.ring1 = ring
                }
            }
            vertLocalMask[rv] = res
        }

        // 8) Load compute pipelines and allocate GPU buffers
        let hasLong = !longEdgeIds.isEmpty
        self.pipelines = try MeshletPipelines.load(device: device, hasLongEdges: hasLong)

        bufReordToOrigV          = Self.makeBuf(device, reordToOrigV)
        bufMeshletOrigVerts      = Self.makeBuf(device, meshletOrigVerts)
        bufMeshletReordVerts     = Self.makeBuf(device, meshletReordVerts)
        bufMeshletFaceCount      = Self.makeBuf(device, meshletFaceCount)
        bufMeshletFacesLocal     = Self.makeBuf(device, meshletFacesLocal)
        bufMeshletFaceReordVerts = Self.makeBuf(device, meshletFaceReordVerts)
        bufMeshletFaceReordEdges = Self.makeBuf(device, meshletFaceReordEdges)
        bufClusterSpan           = Self.makeBuf(device, clusterSpans)
        bufLongEdgeIds           = Self.makeBuf(device, longEdgeIds)
        bufReordVertAdj8         = Self.makeBuf(device, reordVertAdj8)
        bufReordEdgeInfo         = Self.makeBuf(device, reordEdgeInfo)
        bufReordEdgeAdjLo        = Self.makeBuf(device, reordEdgeAdjLo)
        bufReordEdgeAdjHi        = Self.makeBuf(device, reordEdgeAdjHi)
        bufReordEdgeHop4         = Self.makeBuf(device, reordEdgeHop4)
        bufVertLocalMask         = Self.makeBuf(device, vertLocalMask)
        bufFaceAdj4              = Self.makeBuf(device, faceAdj4)

        let numBox32 = max(1, (mCount + 31) / 32)
        let numSuper32 = max(1, (numBox32 + 31) / 32)

        bufPos4           = Self.makePrivateBuf(device, max(1, v) * 16)
        bufPrevPos4       = Self.makePrivateBuf(device, max(1, v) * 16)
        bufTriBoxes       = Self.makePrivateBuf(device, max(1, mCount) * 8 * 48)
        bufMeshletBoxes32 = Self.makePrivateBuf(device, numBox32 * 384)
        bufMeshletSlabs32 = Self.makePrivateBuf(device, numBox32 * 256)
        bufSuperBoxes     = Self.makePrivateBuf(device, numSuper32 * 384)
        bufDoDiscFlag     = Self.makePrivateBuf(device, 32)
        bufIndirect       = Self.makePrivateBuf(device, 6 * 12)
        bufVtTop4SlotA    = Self.makePrivateBuf(device, max(1, v) * 16)
        bufVtTop4SlotB    = Self.makePrivateBuf(device, max(1, v) * 16)
        bufEeTop4A        = Self.makePrivateBuf(device, max(1, e) * 16)
        bufEeTop4B        = Self.makePrivateBuf(device, max(1, e) * 16)
        bufEeRevA         = Self.makePrivateBuf(device, max(1, e) * 16)
        bufEeRevB         = Self.makePrivateBuf(device, max(1, e) * 16)
        bufEeLongCand     = Self.makePrivateBuf(device, hasLong ? max(1, e) * 16 : 16)
        bufEeLongCnt      = Self.makePrivateBuf(device, hasLong ? max(1, e) * 4 : 16)

        params.vertexCount = UInt32(v)
        params.faceCount = UInt32(f)
        params.edgeCount = UInt32(e)
        params.meshletCount = UInt32(mCount)
        params.queryClusterCount = UInt32(clusterSpans.count)
        params.longEdgeCount = UInt32(longEdgeIds.count)
        params.vTgCount = UInt32(max(1, (v + 255) / 256))
        params.leafTgCount = UInt32(max(1, (mCount + 31) / 32))
        params.vtTgCount = UInt32(max(1, (clusterSpans.count + MeshletConfig.sgPerTg - 1) / MeshletConfig.sgPerTg))
        params.reuseVtTgCount = UInt32(max(1, (v + MeshletConfig.reuseVtTgSize - 1) / MeshletConfig.reuseVtTgSize))
        params.eeTgCount = UInt32(max(1, (e + MeshletConfig.eeTgSize - 1) / MeshletConfig.eeTgSize))
        params.longTgCount = longEdgeIds.isEmpty ? 0 : UInt32(max(1, (longEdgeIds.count + MeshletConfig.sgPerTg - 1) / MeshletConfig.sgPerTg))

        reset()
    }

    func reset() {
        needsReset = true
        parity = 0
        stepIdx = 0
    }

    func encodeDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        queryRadius qR: Float,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs: UInt32,
        maxEePairs: UInt32
    ) {
        let curStep = stepIdx
        stepIdx &+= 1

        let vtIn     = (parity == 0) ? bufVtTop4SlotA : bufVtTop4SlotB
        let vtOut    = (parity == 0) ? bufVtTop4SlotB : bufVtTop4SlotA
        let eeIn     = (parity == 0) ? bufEeTop4A     : bufEeTop4B
        let eeOut    = (parity == 0) ? bufEeTop4B     : bufEeTop4A
        let eeRevIn  = (parity == 0) ? bufEeRevA      : bufEeRevB
        let eeRevOut = (parity == 0) ? bufEeRevB      : bufEeRevA
        parity ^= 1

        lastRadius = qR
        params.queryRadiusSq = qR * qR
        params.maxVtPairs = maxVtPairs
        params.maxEePairs = maxEePairs
        params.flagSlot = curStep & 1
        params.stepIdx = curStep

        func dispatch(_ pso: MTLComputePipelineState, _ bufs: [MTLBuffer], groups: Int, threads: Int) {
            enc.setComputePipelineState(pso)
            enc.setBytes(&params, length: MemoryLayout<MeshletParams>.stride, index: 0)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }

        func dispatchIndirect(_ pso: MTLComputePipelineState, _ bufs: [MTLBuffer], slot: Int, threads: Int) {
            enc.setComputePipelineState(pso)
            enc.setBytes(&params, length: MemoryLayout<MeshletParams>.stride, index: 0)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            enc.dispatchThreadgroups(indirectBuffer: bufIndirect, indirectBufferOffset: slot * 12,
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }

        if needsReset {
            needsReset = false
            let clearGroups = max(1, (max(vertexCount, edgeCount) + 255) / 256)
            dispatch(pipelines.clearInit,
                     [bufVtTop4SlotA, bufVtTop4SlotB, bufEeTop4A, bufEeTop4B,
                      bufEeRevA, bufEeRevB, bufEeLongCnt, bufDoDiscFlag],
                     groups: clearGroups, threads: 256)
            enc.memoryBarrier(scope: .buffers)
        }

        // Epoch 1: Gather reordered positions, evaluate CFL trigger, and populate indirect dispatch args
        dispatch(pipelines.gatherPosCfl,
                 [bufPos, bufReordToOrigV, bufPos4, bufPrevPos4, bufDoDiscFlag, counters, bufIndirect],
                 groups: Int(params.vTgCount), threads: 256)
        enc.memoryBarrier(scope: .buffers)

        // Epoch 2 (concurrent): Build FP16 TriBoxes + Slabs + SuperBox32 (discovery) OR reuse VT (clean step)
        dispatchIndirect(pipelines.buildBoxes,
                         [bufMeshletReordVerts, bufPos4, bufSuperBoxes, bufMeshletFaceCount,
                          bufMeshletFacesLocal, bufTriBoxes,
                          bufMeshletBoxes32, bufMeshletSlabs32, bufDoDiscFlag],
                         slot: 0, threads: 256)
        dispatchIndirect(pipelines.reuseVt,
                         [bufPos4, bufReordToOrigV, bufReordVertAdj8, vtIn, vtOut,
                          bufMeshletFaceReordVerts, bufFaceAdj4, counters, vtPairV, vtPairF, bufDoDiscFlag],
                         slot: 1, threads: MeshletConfig.reuseVtTgSize)
        enc.memoryBarrier(scope: .buffers)

        // Epoch 3 (concurrent): Discovery VT (+ optional long-edge EE) OR reuse EE
        dispatchIndirect(pipelines.queryVt,
                         [bufPos4, bufClusterSpan, bufReordToOrigV, bufReordVertAdj8, vtIn,
                          counters, vtPairV, vtPairF, bufTriBoxes,
                          bufMeshletFaceReordVerts, bufVertLocalMask,
                          bufMeshletBoxes32, bufMeshletSlabs32, bufSuperBoxes,
                          vtOut, bufPrevPos4, bufFaceAdj4, bufDoDiscFlag],
                         slot: 2, threads: MeshletConfig.sgPerTg * 32)
        if params.longEdgeCount > 0 {
            dispatchIndirect(pipelines.queryEeLong,
                             [bufPos4, bufLongEdgeIds, bufReordEdgeInfo,
                              bufMeshletFaceCount, bufMeshletReordVerts, bufMeshletFacesLocal,
                              bufMeshletFaceReordEdges, bufMeshletBoxes32, bufMeshletSlabs32, bufSuperBoxes,
                              bufEeLongCand, bufEeLongCnt, bufDoDiscFlag],
                             slot: 5, threads: MeshletConfig.sgPerTg * 32)
        }
        let reuseEePso = ((curStep % 6) == 2) ? pipelines.reuseEeScat : pipelines.reuseEe
        dispatchIndirect(reuseEePso,
                         [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                          counters, eePair0, eePair1, eeIn, eeOut, eeRevIn,
                          bufReordEdgeAdjLo, bufReordEdgeAdjHi, bufDoDiscFlag, eeRevOut],
                         slot: 3, threads: MeshletConfig.eeTgSize)
        enc.memoryBarrier(scope: .buffers)

        // Epoch 4: Discovery EE (0 threadgroups on clean reuse steps; single emitter of EE pairs)
        dispatchIndirect(pipelines.queryEe,
                         [bufPos4, bufReordEdgeInfo, vtOut, bufMeshletFaceReordEdges, bufReordVertAdj8,
                          counters, eePair0, eePair1, eeIn, eeOut, eeRevIn, eeRevOut,
                          bufReordEdgeAdjLo, bufReordEdgeAdjHi, bufReordEdgeHop4, bufEeLongCand, bufEeLongCnt, bufDoDiscFlag],
                         slot: 4, threads: MeshletConfig.eeTgSize)
    }
}
