import FastCollision
import Metal
import XCTest

final class StKnnBackendSwitchTests: XCTestCase {
    private struct Pair: Hashable {
        let a: UInt32
        let b: UInt32
    }

    /// Two coarse 8x8 sheets separated by 3 mm, with 4 cm edge lengths so every edge exceeds 2*r (1.5 cm).
    private static func makeCoarseSheets(n: Int = 8, spacing: Float = 0.04, gap: Float = 0.003) -> (mesh: CollisionMesh, positions: [Float]) {
        var positions: [Float] = []
        positions.reserveCapacity(2 * (n + 1) * (n + 1) * 3)
        for layer in 0..<2 {
            let ox: Float = (layer == 1) ? 0.004 : 0.0
            let oy: Float = (layer == 1) ? 0.005 : 0.0
            let z: Float = (layer == 1) ? gap : 0.0
            for j in 0...n {
                for i in 0...n {
                    positions += [spacing * Float(i) + ox, spacing * Float(j) + oy, z]
                }
            }
        }
        var faces: [UInt32] = []
        faces.reserveCapacity(2 * 2 * n * n * 3)
        for layer in 0..<2 {
            let base = UInt32(layer * (n + 1) * (n + 1))
            for j in 0..<n {
                for i in 0..<n {
                    let a = base + UInt32(j * (n + 1) + i)
                    let b = a + 1
                    let c = a + UInt32(n + 1)
                    let d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }
        return (CollisionMesh(restPositions: positions, faces: faces), positions)
    }

    private func assertValidResult(_ result: CollisionResult, mesh: CollisionMesh, context: String) {
        XCTAssertEqual(result.vtV.count, result.vtF.count, context)
        XCTAssertEqual(result.ee0.count, result.ee1.count, context)

        var seenVt = Set<Pair>()
        seenVt.reserveCapacity(result.vtV.count)
        for k in 0..<result.vtV.count {
            let v = result.vtV[k]
            let f = result.vtF[k]
            XCTAssertLessThan(Int(v), mesh.vertexCount, "\(context): VT vertex OOB")
            XCTAssertLessThan(Int(f), mesh.faceCount, "\(context): VT face OOB")
            let fo = Int(f) * 3
            XCTAssertNotEqual(v, mesh.faces[fo], "\(context): VT incident vertex")
            XCTAssertNotEqual(v, mesh.faces[fo + 1], "\(context): VT incident vertex")
            XCTAssertNotEqual(v, mesh.faces[fo + 2], "\(context): VT incident vertex")
            XCTAssertTrue(seenVt.insert(Pair(a: v, b: f)).inserted, "\(context): duplicate VT pair (\(v), \(f))")
        }

        var seenEe = Set<Pair>()
        seenEe.reserveCapacity(result.ee0.count)
        for k in 0..<result.ee0.count {
            let e0 = result.ee0[k]
            let e1 = result.ee1[k]
            XCTAssertLessThan(Int(e0), mesh.edgeCount, "\(context): EE edge0 OOB")
            XCTAssertLessThan(Int(e1), mesh.edgeCount, "\(context): EE edge1 OOB")
            XCTAssertNotEqual(e0, e1, "\(context): EE self pair")
            let lo = min(e0, e1)
            let hi = max(e0, e1)
            let u0 = mesh.edges[Int(lo) * 2]
            let u1 = mesh.edges[Int(lo) * 2 + 1]
            let v0 = mesh.edges[Int(hi) * 2]
            let v1 = mesh.edges[Int(hi) * 2 + 1]
            XCTAssertTrue(u0 != v0 && u0 != v1 && u1 != v0 && u1 != v1, "\(context): EE shared endpoint")
            XCTAssertTrue(seenEe.insert(Pair(a: lo, b: hi)).inserted, "\(context): duplicate EE pair (\(lo), \(hi))")
        }
    }

    private func pairSets(_ result: CollisionResult) -> (vt: Set<Pair>, ee: Set<Pair>) {
        let vt = Set(zip(result.vtV, result.vtF).map { Pair(a: $0, b: $1) })
        let ee = Set(zip(result.ee0, result.ee1).map { Pair(a: min($0, $1), b: max($0, $1)) })
        return (vt, ee)
    }

    /// Verify all edges in the coarse test mesh exceed 2*r so every edge enters the long-edge queue,
    /// then run ST -> meshlet-knn -> ST -> bvh8 -> ST and assert zero OOB/duplicates and exact
    /// pair-count & pair-set parity with a clean ST-only detector.
    func testBackendSwitchPreservesLongEdgeQueueAndParity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let queryRadius: Float = 0.0075
        let (mesh, positions) = Self.makeCoarseSheets()

        // Confirm every single edge is classified as long (len > 2 * r).
        let longThreshSq = 4.0 * queryRadius * queryRadius
        for e in 0..<mesh.edgeCount {
            let u0 = Int(mesh.edges[e * 2])
            let u1 = Int(mesh.edges[e * 2 + 1])
            let dx = positions[u0 * 3] - positions[u1 * 3]
            let dy = positions[u0 * 3 + 1] - positions[u1 * 3 + 1]
            let dz = positions[u0 * 3 + 2] - positions[u1 * 3 + 2]
            XCTAssertGreaterThan(dx * dx + dy * dy + dz * dz, longThreshSq)
        }

        for hashStride in [2, 1] {
            let cfg = CollisionConfig(backend: .stKnn, queryRadius: queryRadius, hashStride: hashStride)
            let switched = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
            let control = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)

            // Step 0: ST
            let r0 = switched.detect(positions: positions)
            let c0 = control.detect(positions: positions)
            assertValidResult(r0, mesh: mesh, context: "stride=\(hashStride) step 0")
            XCTAssertFalse(r0.vtV.isEmpty)
            XCTAssertFalse(r0.ee0.isEmpty)
            XCTAssertEqual(r0.vtV.count, c0.vtV.count)
            XCTAssertEqual(r0.ee0.count, c0.ee0.count)
            XCTAssertEqual(pairSets(r0).vt, pairSets(c0).vt)
            XCTAssertEqual(pairSets(r0).ee, pairSets(c0).ee)

            // Step 1: meshlet-knn
            switched.config.backend = .meshletKnn
            _ = switched.detect(positions: positions)

            // Step 2: ST (reuses global even parity; previously overflowed bufStLongEdgeQueue)
            switched.config.backend = .stKnn
            let r2 = switched.detect(positions: positions)
            let c1 = control.detect(positions: positions)
            assertValidResult(r2, mesh: mesh, context: "stride=\(hashStride) step 2")
            XCTAssertEqual(r2.vtV.count, c1.vtV.count)
            XCTAssertEqual(r2.ee0.count, c1.ee0.count)
            XCTAssertEqual(pairSets(r2).vt, pairSets(c1).vt)
            XCTAssertEqual(pairSets(r2).ee, pairSets(c1).ee)

            // Step 3: bvh8
            switched.config.backend = .bvh8
            _ = switched.detect(positions: positions)

            // Step 4: ST
            switched.config.backend = .stKnn
            let r4 = switched.detect(positions: positions)
            let c2 = control.detect(positions: positions)
            assertValidResult(r4, mesh: mesh, context: "stride=\(hashStride) step 4")
            XCTAssertEqual(r4.vtV.count, c2.vtV.count)
            XCTAssertEqual(r4.ee0.count, c2.ee0.count)
            XCTAssertEqual(pairSets(r4).vt, pairSets(c2).vt)
            XCTAssertEqual(pairSets(r4).ee, pairSets(c2).ee)

            // Reset must restore clean parity with a brand-new ST detector.
            switched.reset()
            let fresh = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
            let rReset = switched.detect(positions: positions)
            let rFresh = fresh.detect(positions: positions)
            assertValidResult(rReset, mesh: mesh, context: "stride=\(hashStride) after reset")
            XCTAssertEqual(rReset.vtV.count, rFresh.vtV.count)
            XCTAssertEqual(rReset.ee0.count, rFresh.ee0.count)
            XCTAssertEqual(pairSets(rReset).vt, pairSets(rFresh).vt)
            XCTAssertEqual(pairSets(rReset).ee, pairSets(rFresh).ee)
        }
    }

    /// Repeated alternating ST <-> other-backend switches must never accumulate stale queue counts.
    func testRepeatedAlternatingSwitchesNeverAccumulateQueueCounts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let queryRadius: Float = 0.0075
        let (mesh, positions) = Self.makeCoarseSheets()
        let cfg = CollisionConfig(backend: .stKnn, queryRadius: queryRadius, hashStride: 2)
        let switched = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)
        let control = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)

        let detours: [CollisionBackend] = [.meshletKnn, .bvh8, .gridHash]
        for iter in 0..<24 {
            switched.config.backend = .stKnn
            let got = switched.detect(positions: positions)
            let exp = control.detect(positions: positions)
            assertValidResult(got, mesh: mesh, context: "iter \(iter)")
            XCTAssertEqual(got.vtV.count, exp.vtV.count, "VT count mismatch at iter \(iter)")
            XCTAssertEqual(got.ee0.count, exp.ee0.count, "EE count mismatch at iter \(iter)")
            XCTAssertEqual(pairSets(got).vt, pairSets(exp).vt, "VT set mismatch at iter \(iter)")
            XCTAssertEqual(pairSets(got).ee, pairSets(exp).ee, "EE set mismatch at iter \(iter)")

            switched.config.backend = detours[iter % detours.count]
            _ = switched.detect(positions: positions)
        }
    }

    /// Running another backend on step 0 must not cause ST-kNN's first step (at odd global step 1)
    /// to skip its initial hash build.
    func testFirstStStepAfterAnotherBackendBuildsInitialHash() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Place two triangles within 0.5*r (3.75 mm) of the origin so zero-initialized prevPos4
        // would fail to trip CFL if ST mistakenly treated step 1 as an off-hash step.
        let positions: [Float] = [
            -0.002, -0.002, 0.000,   0.002, -0.002, 0.000,   0.000, 0.002, 0.000,
            -0.001, -0.001, 0.001,   0.003, -0.001, 0.001,   0.001, 0.003, 0.001,
        ]
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: positions, faces: faces)

        let fresh = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 2)
        )
        let expected = fresh.detect(positions: positions)
        XCTAssertFalse(expected.vtV.isEmpty)

        for firstBackend: CollisionBackend in [.meshletKnn, .bvh8, .gridHash] {
            let engine = try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: firstBackend, queryRadius: 0.0075, hashStride: 2)
            )
            _ = engine.detect(positions: positions)
            engine.config.backend = .stKnn
            let got = engine.detect(positions: positions)
            assertValidResult(got, mesh: mesh, context: "after \(firstBackend)")
            XCTAssertEqual(got.vtV.count, expected.vtV.count, "after \(firstBackend)")
            XCTAssertEqual(got.ee0.count, expected.ee0.count, "after \(firstBackend)")
            XCTAssertEqual(pairSets(got).vt, pairSets(expected).vt, "after \(firstBackend)")
            XCTAssertEqual(pairSets(got).ee, pairSets(expected).ee, "after \(firstBackend)")
        }
    }
}
