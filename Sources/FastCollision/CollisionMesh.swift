import Foundation
import simd

/// Pure triangle-mesh topology & spatial ordering required by both `st-knn` and `bvh8`.
public struct CollisionMesh {
    public let vertexCount: Int
    public let faceCount: Int
    public let edgeCount: Int
    public let restPositions: [Float]   // [V * 3]
    public let faces: [UInt32]          // [F * 3]
    public let edges: [UInt32]          // [E * 2]
    public let avgEdgeLen: Float

    // Graph-JFA + 1-ring exclusion tables
    public let vertGraph8: [UInt32]     // [V * 8]: up to 6 1-ring + 2 multi-hop jump neighbors
    public let vertAdj8: [UInt32]       // [V * 8]: pure 1-ring neighbors (used by BVH8 lazy leaf exclusion)
    public let faceAdj4: [UInt32]       // [F * 4]: 3 edge-adjacent + 1 2-hop face
    public let faceEdges: [UInt32]      // [F * 3]: 3 edge IDs per face (for VT-derived EE)
    public let edgeAdj8: [UInt32]       // [E * 8]: slots 0..5 = balanced 1-ring vertex-sharing edges; slots 6..7 = closest canonical (nne > e) non-1-ring 2-ring edges
    public let compIds: [UInt32]        // [V]: connected component ID per vertex

    /// Build all topology tables automatically from raw triangle mesh `(restPositions, faces)`.
    public init(restPositions: [Float], faces: [UInt32], edges explicitEdges: [UInt32]? = nil) {
        let vCount = restPositions.count / 3
        let fCount = faces.count / 3
        self.vertexCount = vCount
        self.faceCount = fCount
        self.restPositions = restPositions
        self.faces = faces

        // 1) Build unique undirected edges (or use caller-provided edge list)
        var edgeList: [UInt32]
        var edgeKeyToId = [UInt64: UInt32]()
        if let provided = explicitEdges {
            edgeList = provided
            let eCnt = provided.count / 2
            edgeKeyToId.reserveCapacity(eCnt * 2)
            for e in 0..<eCnt {
                let a = provided[e * 2], b = provided[e * 2 + 1]
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                edgeKeyToId[key] = UInt32(e)
            }
        } else {
            edgeList = []
            edgeList.reserveCapacity(fCount * 3)
            edgeKeyToId.reserveCapacity(fCount * 3)
            for f in 0..<fCount {
                let v0 = faces[f * 3], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2]
                let triEdges: [(UInt32, UInt32)] = [(v0, v1), (v1, v2), (v2, v0)]
                for (a, b) in triEdges {
                    let lo = min(a, b), hi = max(a, b)
                    let key = (UInt64(lo) << 32) | UInt64(hi)
                    if edgeKeyToId[key] == nil {
                        let eid = UInt32(edgeList.count / 2)
                        edgeKeyToId[key] = eid
                        edgeList.append(lo)
                        edgeList.append(hi)
                    }
                }
            }
        }
        let eCount = edgeList.count / 2
        self.edgeCount = eCount
        self.edges = edgeList

        var fEdges = [UInt32](repeating: UInt32.max, count: fCount * 3)
        for f in 0..<fCount {
            let v0 = faces[f * 3], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2]
            let pairs: [(UInt32, UInt32)] = [(v0, v1), (v1, v2), (v2, v0)]
            for k in 0..<3 {
                let a = pairs[k].0, b = pairs[k].1
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                fEdges[f * 3 + k] = edgeKeyToId[key] ?? UInt32.max
            }
        }
        self.faceEdges = fEdges

        // 2) Compute average edge length + vertex 1-ring adjacency + incident edge lists
        var vRing1 = [[UInt32]](repeating: [], count: vCount)
        var vEdges = [[UInt32]](repeating: [], count: vCount)
        var lenSum: Double = 0
        for e in 0..<eCount {
            let a = Int(edgeList[e * 2]), b = Int(edgeList[e * 2 + 1])
            vRing1[a].append(UInt32(b))
            vRing1[b].append(UInt32(a))
            vEdges[a].append(UInt32(e))
            vEdges[b].append(UInt32(e))
            let dx = restPositions[b * 3] - restPositions[a * 3]
            let dy = restPositions[b * 3 + 1] - restPositions[a * 3 + 1]
            let dz = restPositions[b * 3 + 2] - restPositions[a * 3 + 2]
            lenSum += Double(sqrt(dx * dx + dy * dy + dz * dz))
        }
        self.avgEdgeLen = eCount > 0 ? Float(lenSum / Double(eCount)) : 0.01

        // 3) Connected components (BFS) so multi-layer garments split cleanly in BVH8
        var comps = [UInt32](repeating: UInt32.max, count: vCount)
        var nextComp: UInt32 = 0
        var queue = [Int]()
        queue.reserveCapacity(vCount)
        for v in 0..<vCount {
            if comps[v] != UInt32.max { continue }
            comps[v] = nextComp
            queue.removeAll(keepingCapacity: true)
            queue.append(v)
            var head = 0
            while head < queue.count {
                let cur = queue[head]; head += 1
                for nb in vRing1[cur] {
                    let ni = Int(nb)
                    if comps[ni] == UInt32.max {
                        comps[ni] = nextComp
                        queue.append(ni)
                    }
                }
            }
            nextComp += 1
        }
        self.compIds = comps

        // 4) Pure 1-ring vertAdj8 (for BVH8 lazy leaf 1-ring exclusion) + Graph-JFA vertGraph8
        var adj8 = [UInt32](repeating: UInt32.max, count: vCount * 8)
        var graph8 = [UInt32](repeating: UInt32.max, count: vCount * 8)
        for v in 0..<vCount {
            let r1 = vRing1[v]
            for i in 0..<min(8, r1.count) {
                adj8[v * 8 + i] = r1[i]
            }
            var out = 0
            for i in 0..<min(6, r1.count) {
                graph8[v * 8 + out] = r1[i]
                out += 1
            }
            // Add 2-hop and 4-hop jump links for fast Graph-JFA propagation
            if !r1.isEmpty && out < 8 {
                var hop2 = UInt32.max
                outer2: for n1 in r1 {
                    for n2 in vRing1[Int(n1)] {
                        if Int(n2) != v && !r1.contains(n2) {
                            hop2 = n2
                            break outer2
                        }
                    }
                }
                if hop2 != UInt32.max {
                    graph8[v * 8 + out] = hop2
                    out += 1
                    var cur = hop2
                    for _ in 0..<2 {
                        let cands = vRing1[Int(cur)]
                        if !cands.isEmpty {
                            let next = cands[(v + Int(cur)) % cands.count]
                            if Int(next) != v { cur = next }
                        }
                    }
                    if cur != hop2 && Int(cur) != v && out < 8 {
                        graph8[v * 8 + out] = cur
                    }
                }
            }
        }
        self.vertAdj8 = adj8
        self.vertGraph8 = graph8

        // 5) Face adjacency (edge-sharing faces + 1 2-hop face)
        var edgeFaces = [[UInt32]](repeating: [], count: eCount)
        for f in 0..<fCount {
            let v0 = faces[f * 3], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2]
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                if let eid = edgeKeyToId[key] {
                    edgeFaces[Int(eid)].append(UInt32(f))
                }
            }
        }
        var fAdj = [[UInt32]](repeating: [], count: fCount)
        for fs in edgeFaces where fs.count >= 2 {
            for i in 0..<fs.count {
                for j in (i + 1)..<fs.count {
                    fAdj[Int(fs[i])].append(fs[j])
                    fAdj[Int(fs[j])].append(fs[i])
                }
            }
        }
        var fAdj4 = [UInt32](repeating: UInt32.max, count: fCount * 4)
        for f in 0..<fCount {
            let adj = fAdj[f]
            var out = 0
            for i in 0..<min(3, adj.count) {
                fAdj4[f * 4 + out] = adj[i]
                out += 1
            }
            outerF: for nf in adj {
                for nnf in fAdj[Int(nf)] {
                    if Int(nnf) != f && !adj.contains(nnf) && out < 4 {
                        fAdj4[f * 4 + out] = nnf
                        out += 1
                        break outerF
                    }
                }
            }
        }
        self.faceAdj4 = fAdj4

        // 6) Edge adjacency table (fixed 8-slot layout per edge):
        //    - Slots 0..5: up to 6 1-ring vertex-sharing edges interleaved across endpoints (a, b)
        //      so Graph-JFA pulls and target-edge expansion cover both ends symmetrically.
        //    - Slots 6..7: up to 2 closest canonical (nne > e) non-1-ring 2-ring edges.
        //      An edge (va, vb) passes 1-ring exclusion iff neither endpoint lies in
        //      {a, b} U vRing1[a] U vRing1[b]; seeding these directly lets fine meshes
        //      (where 2-ring edge distance < queryRadius) discover same-layer pairs cleanly.
        var eAdj8 = [UInt32](repeating: UInt32.max, count: eCount * 8)
        var exclStamp = [Int32](repeating: -1, count: vCount)
        var ring1Scratch = [Int]()
        ring1Scratch.reserveCapacity(16)

        for e in 0..<eCount {
            let a = Int(edgeList[e * 2]), b = Int(edgeList[e * 2 + 1])
            var adjA = [UInt32]()
            var adjB = [UInt32]()
            for ne in vEdges[a] where Int(ne) != e { adjA.append(ne) }
            for ne in vEdges[b] where Int(ne) != e && !adjA.contains(ne) { adjB.append(ne) }

            // Interleave endpoint a and endpoint b so the first 2, 4, and 6 slots stay balanced.
            var out = 0
            let maxAB = max(adjA.count, adjB.count)
            for i in 0..<maxAB {
                if i < adjA.count && out < 6 { eAdj8[e * 8 + out] = adjA[i]; out += 1 }
                if i < adjB.count && out < 6 { eAdj8[e * 8 + out] = adjB[i]; out += 1 }
            }

            // Stamp {a, b} U vRing1[a] U vRing1[b] in O(deg) with zero per-edge heap allocations.
            let stamp = Int32(e)
            exclStamp[a] = stamp
            exclStamp[b] = stamp
            ring1Scratch.removeAll(keepingCapacity: true)
            for r in vRing1[a] {
                let ri = Int(r)
                if exclStamp[ri] != stamp { exclStamp[ri] = stamp; ring1Scratch.append(ri) }
            }
            for r in vRing1[b] {
                let ri = Int(r)
                if exclStamp[ri] != stamp { exclStamp[ri] = stamp; ring1Scratch.append(ri) }
            }

            if !ring1Scratch.isEmpty {
                let mx = 0.5 * (restPositions[a * 3] + restPositions[b * 3])
                let my = 0.5 * (restPositions[a * 3 + 1] + restPositions[b * 3 + 1])
                let mz = 0.5 * (restPositions[a * 3 + 2] + restPositions[b * 3 + 2])
                var bestD0 = Float.greatestFiniteMagnitude, bestE0 = UInt32.max
                var bestD1 = Float.greatestFiniteMagnitude, bestE1 = UInt32.max

                // Walk 2-ring vertices (neighbors of 1-ring outside the excluded set) to find
                // the two closest canonical (nne > e) non-1-ring edges in rest pose.
                for rv in ring1Scratch {
                    for v2u in vRing1[rv] {
                        let v2 = Int(v2u)
                        if exclStamp[v2] == stamp { continue }
                        for nne in vEdges[v2] {
                            let nni = Int(nne)
                            if nni <= e || nne == bestE0 || nne == bestE1 { continue }
                            let va = Int(edgeList[nni * 2]), vb = Int(edgeList[nni * 2 + 1])
                            if exclStamp[va] == stamp || exclStamp[vb] == stamp { continue }
                            let nmx = 0.5 * (restPositions[va * 3] + restPositions[vb * 3]) - mx
                            let nmy = 0.5 * (restPositions[va * 3 + 1] + restPositions[vb * 3 + 1]) - my
                            let nmz = 0.5 * (restPositions[va * 3 + 2] + restPositions[vb * 3 + 2]) - mz
                            let d2 = nmx * nmx + nmy * nmy + nmz * nmz
                            if d2 < bestD0 {
                                bestD1 = bestD0; bestE1 = bestE0
                                bestD0 = d2; bestE0 = nne
                            } else if d2 < bestD1 {
                                bestD1 = d2; bestE1 = nne
                            }
                        }
                    }
                }
                // Always write to fixed slots 6..7 (ea1.zw in StKnn.metal), even on boundary edges.
                eAdj8[e * 8 + 6] = bestE0
                eAdj8[e * 8 + 7] = bestE1
            }
        }
        self.edgeAdj8 = eAdj8
    }

    /// Build component-aware spatial-median 8-way BVH8 primitive ordering.
    public static func buildBvh8Order(centroids: [SIMD3<Float>], compIds: [UInt32], numLevels: Int) -> [UInt32] {
        let n = centroids.count
        var order = (0..<n).map { UInt32($0) }
        if n <= 8 { return order }

        func keyLess(_ a: UInt32, _ b: UInt32, axis: Int, byComp: Bool) -> Bool {
            if byComp {
                let ca = compIds[Int(a)], cb = compIds[Int(b)]
                if ca != cb { return ca < cb }
            }
            let pa = centroids[Int(a)], pb = centroids[Int(b)]
            if axis == 0 { return pa.x < pb.x }
            if axis == 1 { return pa.y < pb.y }
            return pa.z < pb.z
        }

        func quickSelect(_ loInit: Int, _ hiInit: Int, _ k: Int, axis: Int, byComp: Bool) {
            var lo = loInit
            var hi = hiInit - 1
            while lo < hi {
                let mid = (lo + hi) >> 1
                if keyLess(order[mid], order[lo], axis: axis, byComp: byComp) { order.swapAt(lo, mid) }
                if keyLess(order[hi], order[lo], axis: axis, byComp: byComp) { order.swapAt(lo, hi) }
                if keyLess(order[hi], order[mid], axis: axis, byComp: byComp) { order.swapAt(mid, hi) }
                let pivot = order[mid]
                order.swapAt(mid, hi)
                var store = lo
                for i in lo..<hi {
                    if keyLess(order[i], pivot, axis: axis, byComp: byComp) {
                        order.swapAt(i, store)
                        store += 1
                    }
                }
                order.swapAt(store, hi)
                if store == k { return }
                if store < k { lo = store + 1 } else { hi = store - 1 }
            }
        }

        func splitRange(_ start: Int, _ end: Int, _ mid: Int) {
            var bLo = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
            var bHi = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
            var minC = UInt32.max, maxC: UInt32 = 0
            for i in start..<end {
                let id = Int(order[i])
                let p = centroids[id]
                bLo = simd_min(bLo, p)
                bHi = simd_max(bHi, p)
                let c = compIds[id]
                if c < minC { minC = c }
                if c > maxC { maxC = c }
            }
            let ext = bHi - bLo
            let axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2)
            quickSelect(start, end, mid, axis: axis, byComp: minC != maxC)
        }

        func partitionPow2(_ start: Int, _ end: Int, _ halfSpan: Int) {
            if end - start <= 8 || halfSpan < 8 { return }
            let mid = start + halfSpan
            if mid < end { splitRange(start, end, mid) }
            let nextHalf = halfSpan >> 1
            if nextHalf >= 8 {
                partitionPow2(start, min(mid, end), nextHalf)
                if mid < end { partitionPow2(mid, end, nextHalf) }
            }
        }

        let rootSpan = 1 << (3 * max(0, numLevels - 1))
        partitionPow2(0, n, rootSpan * 4)
        return order
    }
}
