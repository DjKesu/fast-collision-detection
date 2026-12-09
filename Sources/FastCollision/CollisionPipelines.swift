import Foundation
import Metal

/// Immutable pipeline states may be shared by engines on the same Metal device.
final class CollisionPipelines {
    private static let cache: NSCache<NSString, CollisionPipelines> = {
        let cache = NSCache<NSString, CollisionPipelines>()
        cache.countLimit = 32
        return cache
    }()

    private static let creationLock = NSLock()

    static func load(device: MTLDevice, topK: Int, swept: Bool) throws -> CollisionPipelines {
        let key = "\(ObjectIdentifier(device))-\(topK)-\(swept)" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        // Several detectors can start together before the first compilation finishes.
        creationLock.lock()
        defer { creationLock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let result = try CollisionPipelines(device: device, topK: topK, swept: swept)
        cache.setObject(result, forKey: key)
        return result
    }

    /// BVH8 specialisation: Top-K per query, and whether the refit writes extrapolated positions.
    let topK: Int
    let swept: Bool
    // ST-kNN pipelines specialized via Metal function_constants (0: kAlwaysHash, 1: kRemap, 2: kCompactTopo)
    // so hot propagation kernels dead-strip unused hash/remap/delta-16 branches at compile time.
    let psoStCflCheck: MTLComputePipelineState
    let psoStCflCheckRemap: MTLComputePipelineState
    let psoStClear: MTLComputePipelineState
    let psoStClearRemap: MTLComputePipelineState
    let psoStPackInsert: MTLComputePipelineState
    private let psoStVtTable: [MTLComputePipelineState]
    private let psoStEeTable: [MTLComputePipelineState]

    func psoStVt(doHash: Bool, remap: Bool, compact: Bool) -> MTLComputePipelineState {
        psoStVtTable[(doHash ? 4 : 0) | (remap ? 2 : 0) | (compact ? 1 : 0)]
    }
    func psoStEe(doHash: Bool, remap: Bool, compact: Bool) -> MTLComputePipelineState {
        psoStEeTable[(doHash ? 4 : 0) | (remap ? 2 : 0) | (compact ? 1 : 0)]
    }
    let psoBvh8RefitBothBottom: MTLComputePipelineState
    let psoBvh8RefitBothUpper: MTLComputePipelineState
    let psoBvh8QueryBoth: MTLComputePipelineState
    let psoBvh8PrepareCflIndirect: MTLComputePipelineState
    let psoGridClear: MTLComputePipelineState
    let psoGridCountPrims: MTLComputePipelineState
    let psoGridScanBlocks: MTLComputePipelineState
    let psoGridScanBlockSums: MTLComputePipelineState
    let psoGridAddInitCursor: MTLComputePipelineState
    let psoGridScatterPrims: MTLComputePipelineState
    let psoGridQueryBoth: MTLComputePipelineState

    private init(device: MTLDevice, topK: Int, swept: Bool) throws {
        self.topK = topK
        self.swept = swept
        // Load bundled Metal shaders
        guard let stUrl = Bundle.module.url(forResource: "StKnn", withExtension: "metal"),
              let bvhUrl = Bundle.module.url(forResource: "Bvh8", withExtension: "metal"),
              let gridUrl = Bundle.module.url(forResource: "GridHash", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing bundled Metal shaders"])
        }
        let stSrc = try String(contentsOf: stUrl, encoding: .utf8)
        let bvhSrc = try String(contentsOf: bvhUrl, encoding: .utf8)
        let gridSrc = try String(contentsOf: gridUrl, encoding: .utf8)

        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }

        let stLib = try device.makeLibrary(source: stSrc, options: opts)
        let bvhOpts = opts.copy() as! MTLCompileOptions
        bvhOpts.preprocessorMacros = [
            "BVH8_TOP_K": NSNumber(value: topK),
            "BVH8_SWEPT": NSNumber(value: swept ? 1 : 0)
        ]
        let bvhLib = try device.makeLibrary(source: bvhSrc, options: bvhOpts)
        let gridLib = try device.makeLibrary(source: gridSrc, options: opts)

        // Metal function_constant indices shared with StKnn.metal
        let stConstAlwaysHash  = 0
        let stConstRemap       = 1
        let stConstCompactTopo = 2

        func makeStRemap(_ name: String, remap: Bool) throws -> MTLComputePipelineState {
            let fc = MTLFunctionConstantValues()
            var rm = remap
            fc.setConstantValue(&rm, type: .bool, index: stConstRemap)
            let fn = try stLib.makeFunction(name: name, constantValues: fc)
            return try device.makeComputePipelineState(function: fn)
        }
        func makeStSpecialized(_ name: String, doHash: Bool, remap: Bool, compactTopo: Bool) throws -> MTLComputePipelineState {
            let fc = MTLFunctionConstantValues()
            var dh = doHash
            var rm = remap
            var ct = compactTopo
            fc.setConstantValue(&dh, type: .bool, index: stConstAlwaysHash)
            fc.setConstantValue(&rm, type: .bool, index: stConstRemap)
            fc.setConstantValue(&ct, type: .bool, index: stConstCompactTopo)
            let fn = try stLib.makeFunction(name: name, constantValues: fc)
            return try device.makeComputePipelineState(function: fn)
        }

        psoStCflCheck      = try makeStRemap("st_cfl_check", remap: false)
        psoStCflCheckRemap = try makeStRemap("st_cfl_check", remap: true)
        psoStClear         = try makeStRemap("st_clear_hash", remap: false)
        psoStClearRemap    = try makeStRemap("st_clear_hash", remap: true)
        psoStPackInsert    = try device.makeComputePipelineState(function: stLib.makeFunction(name: "st_pack_insert_hash")!)

        var vtArr = [MTLComputePipelineState]()
        var eeArr = [MTLComputePipelineState]()
        vtArr.reserveCapacity(8)
        eeArr.reserveCapacity(8)
        for idx in 0..<8 {
            let dh = (idx & 4) != 0
            let rm = (idx & 2) != 0
            let ct = (idx & 1) != 0
            vtArr.append(try makeStSpecialized("st_prop_vt", doHash: dh, remap: rm, compactTopo: ct))
            eeArr.append(try makeStSpecialized("st_prop_ee", doHash: dh, remap: rm, compactTopo: ct))
        }
        psoStVtTable = vtArr
        psoStEeTable = eeArr

        psoBvh8RefitBothBottom   = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_bottom")!)
        psoBvh8RefitBothUpper    = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_refit_both_upper")!)
        psoBvh8QueryBoth         = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_query_both")!)
        psoBvh8PrepareCflIndirect = try device.makeComputePipelineState(function: bvhLib.makeFunction(name: "bvh8_prepare_cfl_indirect")!)

        psoGridClear         = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_clear")!)
        psoGridCountPrims    = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_count_prims")!)
        psoGridScanBlocks    = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_scan_blocks")!)
        psoGridScanBlockSums = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_scan_block_sums")!)
        psoGridAddInitCursor = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_add_and_init_cursor")!)
        psoGridScatterPrims  = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_scatter_prims")!)
        psoGridQueryBoth     = try device.makeComputePipelineState(function: gridLib.makeFunction(name: "grid_query_both")!)
    }
}
