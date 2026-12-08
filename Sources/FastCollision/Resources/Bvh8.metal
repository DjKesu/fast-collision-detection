#include <metal_stdlib>
using namespace metal;

// 3-Level Morton-Ordered GPU Cluster BVH Baseline (matching NeDO / LBVH architecture)
// Level 0: Root clusters (each covers up to 64 primitives)
// Level 1: 8 internal leaf-groups per cluster (each covers up to 8 primitives)
// Level 2: Individual primitives (triangles for VT, edges for EE)
// Refit runs on GPU in 1 pass (bottom-up per 64-prim cluster in threadgroup SRAM!).

struct BvhBounds {
    packed_float3 lo;
    float _pad0;
    packed_float3 hi;
    float _pad1;
};

struct BvhParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint faceClusterCount;
    uint edgeClusterCount;
    uint maxVtPairs;
    uint maxEePairs;
    float queryRadius;
    float edgeParallelEps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float3 bvhReadV3(device const float* a, uint i) {
    uint o = i * 3u;
    return float3(a[o], a[o + 1u], a[o + 2u]);
}

inline bool bvhIsAdj8(device const uint4* adj8, uint v, uint target) {
    uint4 a0 = adj8[v * 2u];
    uint4 a1 = adj8[v * 2u + 1u];
    return any(a0 == uint4(target)) || any(a1 == uint4(target));
}

inline float bvhBoxDistSq(float3 loA, float3 hiA, float3 loB, float3 hiB) {
    float3 gap = max(max(loA - hiB, loB - hiA), float3(0.0f));
    return dot(gap, gap);
}

inline float bvhPointBoxDistSq(float3 p, float3 lo, float3 hi) {
    float3 gap = max(max(lo - p, p - hi), float3(0.0f));
    return dot(gap, gap);
}

inline float bvhTriDistSq(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return length_squared(p - a);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return length_squared(p - b);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        return length_squared(p - (a + (d1 / (d1 - d3)) * ab));
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return length_squared(p - c);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        return length_squared(p - (a + (d2 / (d2 - d6)) * ac));
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return length_squared(p - (b + w * (c - b)));
    }
    float denom = 1.0f / (va + vb + vc);
    float3 cpPt = a + ab * (vb * denom) + ac * (vc * denom);
    return length_squared(p - cpPt);
}

inline float bvhEdgeDistSq(float3 p1, float3 q1, float3 p2, float3 q2, float _unusedEps) {
    float3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s = 0.0f, t = 0.0f;
    const float eps = 1.0e-12f;
    if (a <= eps && e <= eps) return dot(r, r);
    if (a <= eps) { t = clamp(f / max(e, eps), 0.0f, 1.0f); }
    else {
        float c = dot(d1, r);
        if (e <= eps) { s = clamp(-c / max(a, eps), 0.0f, 1.0f); }
        else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom > 1.0e-12f * a * e) ? clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) { t = 0.0f; s = clamp(-c / a, 0.0f, 1.0f); }
            else if (t > 1.0f) { t = 1.0f; s = clamp((b - c) / a, 0.0f, 1.0f); }
        }
    }
    float3 diff = (p1 + d1 * s) - (p2 + d2 * t);
    return dot(diff, diff);
}

// ---------- Kernel 1: GPU Bottom-Up 3-Level BVH Refit (1 threadgroup = 1 cluster of 64 prims) ----------
kernel void bvh_refit_faces(
    constant BvhParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* faceOrder [[buffer(3)]],
    device BvhBounds* faceRoots [[buffer(4)]],
    device BvhBounds* faceLeaves [[buffer(5)]],
    device BvhBounds* facePrims [[buffer(6)]],
    device atomic_uint* pairCounts [[buffer(7)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (tgId == 0u && lid == 0u && u.maxVtPairs > 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (tgId >= u.faceClusterCount) return;

    threadgroup float3 sLo[64];
    threadgroup float3 sHi[64];
    threadgroup float3 lLoArr[8];
    threadgroup float3 lHiArr[8];

    uint idx = tgId * 64u + lid;
    float3 lo(1.0e20f), hi(-1.0e20f);
    if (idx < u.faceCount) {
        uint f = faceOrder[idx];
        uint fo = f * 3u;
        float3 a = bvhReadV3(pos, faces[fo]);
        float3 b = bvhReadV3(pos, faces[fo + 1u]);
        float3 c = bvhReadV3(pos, faces[fo + 2u]);
        lo = min(a, min(b, c));
        hi = max(a, max(b, c));
        facePrims[idx].lo = lo;
        facePrims[idx].hi = hi;
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce 8-wide leaf groups (8 leaves per cluster)
    if ((lid & 7u) == 0u) {
        float3 lLo = sLo[lid], lHi = sHi[lid];
        for (uint k = 1u; k < 8u; k++) {
            lLo = min(lLo, sLo[lid + k]);
            lHi = max(lHi, sHi[lid + k]);
        }
        uint leafIdx = tgId * 8u + (lid >> 3u);
        faceLeaves[leafIdx].lo = lLo;
        faceLeaves[leafIdx].hi = lHi;
        lLoArr[lid >> 3u] = lLo;
        lHiArr[lid >> 3u] = lHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float3 rLo = lLoArr[0], rHi = lHiArr[0];
        for (uint k = 1u; k < 8u; k++) {
            rLo = min(rLo, lLoArr[k]);
            rHi = max(rHi, lHiArr[k]);
        }
        faceRoots[tgId].lo = rLo;
        faceRoots[tgId].hi = rHi;
    }
}

kernel void bvh_refit_edges(
    constant BvhParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    device const uint* edgeOrder [[buffer(3)]],
    device BvhBounds* edgeRoots [[buffer(4)]],
    device BvhBounds* edgeLeaves [[buffer(5)]],
    device BvhBounds* edgePrims [[buffer(6)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (tgId >= u.edgeClusterCount) return;

    threadgroup float3 sLo[64];
    threadgroup float3 sHi[64];
    threadgroup float3 lLoArr[8];
    threadgroup float3 lHiArr[8];

    uint idx = tgId * 64u + lid;
    float3 lo(1.0e20f), hi(-1.0e20f);
    if (idx < u.edgeCount) {
        uint e = edgeOrder[idx];
        uint eo = e * 2u;
        float3 a = bvhReadV3(pos, edges[eo]);
        float3 b = bvhReadV3(pos, edges[eo + 1u]);
        lo = min(a, b);
        hi = max(a, b);
        edgePrims[idx].lo = lo;
        edgePrims[idx].hi = hi;
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((lid & 7u) == 0u) {
        float3 lLo = sLo[lid], lHi = sHi[lid];
        for (uint k = 1u; k < 8u; k++) {
            lLo = min(lLo, sLo[lid + k]);
            lHi = max(lHi, sHi[lid + k]);
        }
        uint leafIdx = tgId * 8u + (lid >> 3u);
        edgeLeaves[leafIdx].lo = lLo;
        edgeLeaves[leafIdx].hi = lHi;
        lLoArr[lid >> 3u] = lLo;
        lHiArr[lid >> 3u] = lHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float3 rLo = lLoArr[0], rHi = lHiArr[0];
        for (uint k = 1u; k < 8u; k++) {
            rLo = min(rLo, lLoArr[k]);
            rHi = max(rHi, lHiArr[k]);
        }
        edgeRoots[tgId].lo = rLo;
        edgeRoots[tgId].hi = rHi;
    }
}

// ---------- Kernel 2: 3-Level GPU BVH VT Query ----------
kernel void bvh_query_vt(
    constant BvhParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* faceOrder [[buffer(3)]],
    device const uint4* vertAdj8 [[buffer(4)]],
    device const BvhBounds* faceRoots [[buffer(5)]],
    device const BvhBounds* faceLeaves [[buffer(6)]],
    device const BvhBounds* facePrims [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* vtPairV [[buffer(9)]],
    device uint* vtPairF [[buffer(10)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= u.vertexCount) return;
    float3 p = bvhReadV3(pos, v);
    float r2 = u.queryRadius * u.queryRadius;

    for (uint c = 0u; c < u.faceClusterCount; c++) {
        BvhBounds rb = faceRoots[c];
        if (bvhPointBoxDistSq(p, float3(rb.lo), float3(rb.hi)) > r2) continue;

        uint leafBase = c * 8u;
        for (uint l = 0u; l < 8u; l++) {
            BvhBounds lb = faceLeaves[leafBase + l];
            if (bvhPointBoxDistSq(p, float3(lb.lo), float3(lb.hi)) > r2) continue;

            uint pBase = (leafBase + l) * 8u;
            uint pEnd = min(pBase + 8u, u.faceCount);
            for (uint k = pBase; k < pEnd; k++) {
                BvhBounds pb = facePrims[k];
                if (bvhPointBoxDistSq(p, float3(pb.lo), float3(pb.hi)) > r2) continue;

                uint f = faceOrder[k];
                uint fo = f * 3u;
                uint a = faces[fo], b = faces[fo + 1u], cc = faces[fo + 2u];
                if (v == a || v == b || v == cc) continue;

                float d2 = bvhTriDistSq(bvhReadV3(pos, a), bvhReadV3(pos, b), bvhReadV3(pos, cc), p);
                if (d2 < r2) {
                    uint slot = atomic_fetch_add_explicit(&pairCounts[0], 1u, memory_order_relaxed);
                    if (slot < u.maxVtPairs) {
                        vtPairV[slot] = v;
                        vtPairF[slot] = f;
                    }
                }
            }
        }
    }
}

// ---------- Kernel 3: 3-Level GPU BVH EE Query (canonical e < other) ----------
kernel void bvh_query_ee(
    constant BvhParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    device const uint* edgeOrder [[buffer(3)]],
    device const uint4* vertAdj8 [[buffer(4)]],
    device const BvhBounds* edgeRoots [[buffer(5)]],
    device const BvhBounds* edgeLeaves [[buffer(6)]],
    device const BvhBounds* edgePrims [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    uint e [[thread_position_in_grid]]
) {
    if (e >= u.edgeCount) return;
    uint eo = e * 2u;
    uint u0 = edges[eo], u1 = edges[eo + 1u];
    float3 p0 = bvhReadV3(pos, u0), p1 = bvhReadV3(pos, u1);
    float3 loP = min(p0, p1), hiP = max(p0, p1);
    float r2 = u.queryRadius * u.queryRadius;

    for (uint c = 0u; c < u.edgeClusterCount; c++) {
        BvhBounds rb = edgeRoots[c];
        if (bvhBoxDistSq(loP, hiP, float3(rb.lo), float3(rb.hi)) > r2) continue;

        uint leafBase = c * 8u;
        for (uint l = 0u; l < 8u; l++) {
            BvhBounds lb = edgeLeaves[leafBase + l];
            if (bvhBoxDistSq(loP, hiP, float3(lb.lo), float3(lb.hi)) > r2) continue;

            uint pBase = (leafBase + l) * 8u;
            uint pEnd = min(pBase + 8u, u.edgeCount);
            for (uint k = pBase; k < pEnd; k++) {
                BvhBounds pb = edgePrims[k];
                if (bvhBoxDistSq(loP, hiP, float3(pb.lo), float3(pb.hi)) > r2) continue;

                uint other = edgeOrder[k];
                if (other <= e) continue;
                uint oeo = other * 2u;
                uint v0 = edges[oeo], v1 = edges[oeo + 1u];
                if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;

                float d2 = bvhEdgeDistSq(p0, p1, bvhReadV3(pos, v0), bvhReadV3(pos, v1), u.edgeParallelEps);
                if (d2 < r2) {
                    uint slot = atomic_fetch_add_explicit(&pairCounts[1], 1u, memory_order_relaxed);
                    if (slot < u.maxEePairs) {
                        eePair0[slot] = e;
                        eePair1[slot] = other;
                    }
                }
            }
        }
    }
}

// ---------- Kernel 4: 3-Level GPU BVH Cloth-to-Animated-Body Closest Point ----------
inline float3 bvhTriClosestPtBary(float3 a, float3 b, float3 c, float3 p, thread float3& uvw) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { uvw = float3(1.0f, 0.0f, 0.0f); return a; }
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { uvw = float3(0.0f, 1.0f, 0.0f); return b; }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        uvw = float3(1.0f - v, v, 0.0f);
        return a + v * ab;
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { uvw = float3(0.0f, 0.0f, 1.0f); return c; }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        uvw = float3(1.0f - w, 0.0f, w);
        return a + w * ac;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        uvw = float3(0.0f, 1.0f - w, w);
        return b + w * (c - b);
    }
    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom, w = vc * denom;
    uvw = float3(1.0f - v - w, v, w);
    return a + ab * v + ac * w;
}

kernel void interp_body_substep(
    constant float4& params [[buffer(0)]], // x = alpha (0..1), y = invSubsteps, z = bodyVertCount
    device const float* framePrev [[buffer(1)]],
    device const float* frameCur [[buffer(2)]],
    device float* subPos [[buffer(3)]],
    device float* subDisp [[buffer(4)]],
    uint v [[thread_position_in_grid]]
) {
    uint count = uint(params.z);
    if (v >= count) return;
    float alpha = params.x;
    float invSs = params.y;
    float3 p0 = bvhReadV3(framePrev, v);
    float3 p1 = bvhReadV3(frameCur, v);
    float3 p = p0 + (p1 - p0) * alpha;
    float3 d = (p1 - p0) * invSs;
    uint o = v * 3u;
    subPos[o] = p.x; subPos[o + 1u] = p.y; subPos[o + 2u] = p.z;
    subDisp[o] = d.x; subDisp[o + 1u] = d.y; subDisp[o + 2u] = d.z;
}

kernel void compute_body_vert_normals(
    constant uint& bodyVertCount [[buffer(0)]],
    device const float* bodyPos [[buffer(1)]],
    device const uint* bodyFaces [[buffer(2)]],
    device const uint* bodyVFaceRowPtr [[buffer(3)]],
    device const uint* bodyVFaceIds [[buffer(4)]],
    device float* bodyVertNormals [[buffer(5)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= bodyVertCount) return;
    uint begin = bodyVFaceRowPtr[v], end = bodyVFaceRowPtr[v + 1u];
    float3 acc(0.0f);
    for (uint k = begin; k < end; k++) {
        uint fo = bodyVFaceIds[k] * 3u;
        float3 a = bvhReadV3(bodyPos, bodyFaces[fo]);
        float3 b = bvhReadV3(bodyPos, bodyFaces[fo + 1u]);
        float3 c = bvhReadV3(bodyPos, bodyFaces[fo + 2u]);
        acc += cross(b - a, c - a);
    }
    float len = length(acc);
    float3 n = (len > 1.0e-12f) ? (acc / len) : float3(0.0f, 1.0f, 0.0f);
    uint o = v * 3u;
    bodyVertNormals[o] = n.x; bodyVertNormals[o + 1u] = n.y; bodyVertNormals[o + 2u] = n.z;
}

struct BodyAttachGPU {
    uint clothV;
    uint t0;
    uint t1;
    uint t2;
    float4 bary;   // xyz
    float4 offset; // xyz
};

kernel void apply_body_attachments(
    constant float4& params [[buffer(0)]], // x = count, y = invDt, z = mode (0=pos+vel, 1=inertial+cand)
    device const BodyAttachGPU* attaches [[buffer(1)]],
    device const float* bodySubPos [[buffer(2)]],
    device const float* bodySubDisp [[buffer(3)]],
    device float* bufA [[buffer(4)]], // pos or inertial
    device float* bufB [[buffer(5)]], // vel or candidate
    uint i [[thread_position_in_grid]]
) {
    uint count = uint(params.x);
    if (i >= count) return;
    BodyAttachGPU att = attaches[i];
    float3 a = bvhReadV3(bodySubPos, att.t0);
    float3 b = bvhReadV3(bodySubPos, att.t1);
    float3 c = bvhReadV3(bodySubPos, att.t2);
    float3 e1 = normalize(b - a);
    float3 n  = normalize(cross(e1, c - a));
    float3 e2 = cross(n, e1);
    float3 target = a * att.bary.x + b * att.bary.y + c * att.bary.z
                  + e1 * att.offset.x + e2 * att.offset.y + n * att.offset.z;

    uint o = att.clothV * 3u;
    if (params.z < 0.5f) {
        float3 ap = a - bvhReadV3(bodySubDisp, att.t0);
        float3 bp = b - bvhReadV3(bodySubDisp, att.t1);
        float3 cp = c - bvhReadV3(bodySubDisp, att.t2);
        float3 pe1 = normalize(bp - ap);
        float3 pn  = normalize(cross(pe1, cp - ap));
        float3 pe2 = cross(pn, pe1);
        float3 prevTarget = ap * att.bary.x + bp * att.bary.y + cp * att.bary.z
                          + pe1 * att.offset.x + pe2 * att.offset.y + pn * att.offset.z;
        float3 vTarget = (target - prevTarget) * params.y;
        bufA[o] = target.x;  bufA[o + 1u] = target.y;  bufA[o + 2u] = target.z;
        bufB[o] = vTarget.x; bufB[o + 1u] = vTarget.y; bufB[o + 2u] = vTarget.z;
    } else {
        bufA[o] = target.x; bufA[o + 1u] = target.y; bufA[o + 2u] = target.z;
        bufB[o] = target.x; bufB[o + 1u] = target.y; bufB[o + 2u] = target.z;
    }
}

// Watertight deterministic ray-parity test (from NVIDIA Warp / NeDO-Metal body_query.metal)
inline float bvhDet2(float2 a, float2 b) {
    float cd = a.y * b.x;
    return fma(a.x, b.y, -cd) + fma(-a.y, b.x, cd);
}

inline int bvhRayHit(float3 a, float3 b, float3 c, float3 ray) {
    float2 rRatio = ray.zx / ray.y;
    float2 sa = a.zx - rRatio * a.y;
    float2 sb = b.zx - rRatio * b.y;
    float2 sc = c.zx - rRatio * c.y;
    float u = bvhDet2(sc, sb);
    float v = bvhDet2(sa, sc);
    float w = bvhDet2(sb, sa);
    if (u == 0.0f || v == 0.0f || w == 0.0f) return -1;
    if (min(u, min(v, w)) < 0.0f && max(u, max(v, w)) > 0.0f) return 0;
    float s = u + v + w;
    float t = (u * a.y + v * b.y + w * c.y) / ray.y;
    return (t == 0.0f) ? -1 : int((t > 0.0f) == (s > 0.0f));
}

inline bool bvhRayBoxHit(float3 p, float3 invRay, float3 lo, float3 hi) {
    float3 t0 = (lo - p) * invRay;
    float3 t1 = (hi - p) * invRay;
    float3 tNear = min(t0, t1);
    float3 tFar  = max(t0, t1);
    float enter = max(0.0f, max(tNear.x, max(tNear.y, tNear.z)));
    float exit  = min(tFar.x, min(tFar.y, tFar.z));
    return enter <= exit;
}

kernel void bvh_query_body(
    constant BvhParams& u [[buffer(0)]],
    device const float* clothPos [[buffer(1)]],
    device const float* bodyPos [[buffer(2)]],
    device const float* bodySubDisp [[buffer(3)]],
    device const uint* bodyFaces [[buffer(4)]],
    device const uint* bodyFaceOrder [[buffer(5)]],
    device const BvhBounds* bodyRoots [[buffer(6)]],
    device const BvhBounds* bodyLeaves [[buffer(7)]],
    device const BvhBounds* bodyPrims [[buffer(8)]],
    device float* bodyContact [[buffer(9)]],
    device uint* bodyHint [[buffer(10)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= u.vertexCount) return;
    float3 p = bvhReadV3(clothPos, v);

    // Bounded search radius (4.5 cm) + exact hint triangle closest-point for ultra-tight BVH pruning!
    float bestD2 = u.queryRadius * u.queryRadius;
    uint bestFace = 0xFFFFFFFFu;
    float3 bestPt(0.0f, -100.0f, 0.0f);
    float3 bestFaceN(0.0f, 1.0f, 0.0f);
    float3 bestDisp(0.0f);
    float3 bestUvw(0.0f);

    uint hint = bodyHint[v];
    if (hint < u.faceCount) {
        uint fo = hint * 3u;
        uint i0 = bodyFaces[fo], i1 = bodyFaces[fo + 1u], i2 = bodyFaces[fo + 2u];
        float3 a = bvhReadV3(bodyPos, i0);
        float3 b = bvhReadV3(bodyPos, i1);
        float3 cc = bvhReadV3(bodyPos, i2);
        float3 uvw;
        float3 cp = bvhTriClosestPtBary(a, b, cc, p, uvw);
        float3 diff = p - cp;
        float d2 = dot(diff, diff);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestFace = hint;
            bestPt = cp;
            bestUvw = uvw;
            float3 fn = cross(b - a, cc - a);
            float fnLen = length(fn);
            bestFaceN = (fnLen > 1.0e-12f) ? (fn / fnLen) : float3(0.0f, 1.0f, 0.0f);
            bestDisp = uvw.x * bvhReadV3(bodySubDisp, i0)
                     + uvw.y * bvhReadV3(bodySubDisp, i1)
                     + uvw.z * bvhReadV3(bodySubDisp, i2);
        }
    }

    // Pass 0: Exact closest triangle via 3-level GPU BVH
    for (uint c = 0u; c < u.faceClusterCount; c++) {
        BvhBounds rb = bodyRoots[c];
        if (bvhPointBoxDistSq(p, float3(rb.lo), float3(rb.hi)) > bestD2) continue;

        uint leafBase = c * 8u;
        for (uint l = 0u; l < 8u; l++) {
            BvhBounds lb = bodyLeaves[leafBase + l];
            if (bvhPointBoxDistSq(p, float3(lb.lo), float3(lb.hi)) > bestD2) continue;

            uint pBase = (leafBase + l) * 8u;
            uint pEnd = min(pBase + 8u, u.faceCount);
            for (uint k = pBase; k < pEnd; k++) {
                BvhBounds pb = bodyPrims[k];
                if (bvhPointBoxDistSq(p, float3(pb.lo), float3(pb.hi)) > bestD2) continue;

                uint f = bodyFaceOrder[k];
                uint fo = f * 3u;
                uint i0 = bodyFaces[fo], i1 = bodyFaces[fo + 1u], i2 = bodyFaces[fo + 2u];
                float3 a = bvhReadV3(bodyPos, i0);
                float3 b = bvhReadV3(bodyPos, i1);
                float3 cc = bvhReadV3(bodyPos, i2);
                float3 uvw;
                float3 cp = bvhTriClosestPtBary(a, b, cc, p, uvw);
                float3 diff = p - cp;
                float d2 = dot(diff, diff);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestFace = f;
                    bestPt = cp;
                    bestUvw = uvw;
                    float3 fn = cross(b - a, cc - a);
                    float fnLen = length(fn);
                    bestFaceN = (fnLen > 1.0e-12f) ? (fn / fnLen) : float3(0.0f, 1.0f, 0.0f);
                    bestDisp = uvw.x * bvhReadV3(bodySubDisp, i0)
                             + uvw.y * bvhReadV3(bodySubDisp, i1)
                             + uvw.z * bvhReadV3(bodySubDisp, i2);
                }
            }
        }
    }

    // Pass 1: Exact sign test — interior closest points have exact sign from face normal (O(1)!),
    // only edge/vertex Voronoi closest points run watertight ray-parity!
    float3 bestN = bestFaceN;
    if (bestFace != 0xFFFFFFFFu) {
        bodyHint[v] = bestFace;
        float dist = sqrt(bestD2);
        bool isInterior = (min(bestUvw.x, min(bestUvw.y, bestUvw.z)) > 1.0e-4f);
        float faceDot = dot(p - bestPt, bestFaceN);
        float sign = (faceDot >= 0.0f) ? 1.0f : -1.0f;
        bool needRayParity = !isInterior && ((bestD2 < 0.000144f) || (faceDot <= 0.0f));
        if (needRayParity) {
            float3 rays[2] = {
                float3(1.0297010f, 1.0864723f, 1.0346949f),
                float3(-1.0731421f, 1.0419283f, 1.0913457f)
            };
            for (uint ri = 0u; ri < 2u; ri++) {
                float3 ray = rays[ri];
                float3 invRay = 1.0f / ray;
                int hits = 0;
                bool uncertain = false;
                for (uint c = 0u; c < u.faceClusterCount; c++) {
                    BvhBounds rb = bodyRoots[c];
                    if (!bvhRayBoxHit(p, invRay, float3(rb.lo), float3(rb.hi))) continue;
                    uint leafBase = c * 8u;
                    for (uint l = 0u; l < 8u; l++) {
                        BvhBounds lb = bodyLeaves[leafBase + l];
                        if (!bvhRayBoxHit(p, invRay, float3(lb.lo), float3(lb.hi))) continue;
                        uint pBase = (leafBase + l) * 8u;
                        uint pEnd = min(pBase + 8u, u.faceCount);
                        for (uint k = pBase; k < pEnd; k++) {
                            BvhBounds pb = bodyPrims[k];
                            if (!bvhRayBoxHit(p, invRay, float3(pb.lo), float3(pb.hi))) continue;
                            uint f = bodyFaceOrder[k];
                            uint fo = f * 3u;
                            float3 a = bvhReadV3(bodyPos, bodyFaces[fo]);
                            float3 b = bvhReadV3(bodyPos, bodyFaces[fo + 1u]);
                            float3 cc = bvhReadV3(bodyPos, bodyFaces[fo + 2u]);
                            int h = bvhRayHit(a - p, b - p, cc - p, ray);
                            if (h < 0) { uncertain = true; break; }
                            hits += h;
                        }
                        if (uncertain) break;
                    }
                    if (uncertain) break;
                }
                if (!uncertain) {
                    sign = (hits & 1) ? -1.0f : 1.0f;
                    break;
                }
            }
        }
        if (dist > 1.0e-7f) {
            bestN = sign * ((p - bestPt) / dist);
        }
    }

    uint bo = v * 9u;
    bodyContact[bo + 0] = bestPt.x;   bodyContact[bo + 1] = bestPt.y;   bodyContact[bo + 2] = bestPt.z;
    bodyContact[bo + 3] = bestN.x;    bodyContact[bo + 4] = bestN.y;    bodyContact[bo + 5] = bestN.z;
    bodyContact[bo + 6] = bestDisp.x; bodyContact[bo + 7] = bestDisp.y; bodyContact[bo + 8] = bestDisp.z;
}

// =================================================================================================
// Newton/Warp-Style Hierarchical 4-Wide GPU BVH (BVH4) for Self-Collision (VT + EE)
// Conservative FP16 Bvh4Node (48 bytes = 2x less bandwidth!) + Direct-Descent + SIMD-Coalesced Emit
// =================================================================================================

struct Bvh4BothUpperParams {
    uint startLevel;
    uint faceInCount;
    uint edgeInCount;
    uint faceTgCount;
};

inline half4 bvh4RoundDownHalf4(float4 v) {
    half4 h = half4(v);
    float4 fv = float4(h);
    float4 adj = v - max(abs(v) * 1.0e-3f, float4(6.2e-5f));
    return select(h, half4(adj), fv > v);
}

inline half4 bvh4RoundUpHalf4(float4 v) {
    half4 h = half4(v);
    float4 fv = float4(h);
    float4 adj = v + max(abs(v) * 1.0e-3f, float4(6.2e-5f));
    return select(h, half4(adj), fv < v);
}

inline float bvhTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float r2) {
    float3 ap = p - a;
    float3 ab = b - a, ac = c - a;
    float3 n = cross(ab, ac);
    float dPlane = dot(ap, n);
    float nn = dot(n, n);
    if (dPlane * dPlane > r2 * nn) return 1.0e20f;

    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }
    return (nn > 0.0f) ? (dPlane * dPlane / nn) : bvhTriDistSq(a, b, c, p);
}

inline float bvhEdgeDistSqFast(float3 p1, float3 d1, float a, float invA, float3 p2, float3 q2) {
    float3 r = p1 - p2;
    float3 d2 = q2 - p2;
    float e = dot(d2, d2);
    float b = dot(d1, d2);
    float c = dot(d1, r);
    float f = dot(d2, r);
    float denom = fma(a, e, -(b * b));
    float s = (denom > 1.0e-12f * a * e) ? clamp(fma(b, f, -(c * e)) / denom, 0.0f, 1.0f) : 0.0f;
    float tNum = fma(b, s, f);
    float t;
    if (tNum <= 0.0f) {
        t = 0.0f;
        s = clamp(-c * invA, 0.0f, 1.0f);
    } else if (tNum >= e) {
        t = 1.0f;
        s = clamp((b - c) * invA, 0.0f, 1.0f);
    } else {
        t = tNum / e;
    }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

inline half3 bvh4RoundDownHalf3(float3 v) {
    half3 h = half3(v);
    float3 fv = float3(h);
    float3 adj = v - max(abs(v) * 1.0e-3f, float3(6.2e-5f));
    return select(h, half3(adj), fv > v);
}

inline half3 bvh4RoundUpHalf3(float3 v) {
    half3 h = half3(v);
    float3 fv = float3(h);
    float3 adj = v + max(abs(v) * 1.0e-3f, float3(6.2e-5f));
    return select(h, half3(adj), fv < v);
}

struct Bvh8Node {
    half4 minX0; half4 minX1;
    half4 minY0; half4 minY1;
    half4 minZ0; half4 minZ1;
    half4 maxX0; half4 maxX1;
    half4 maxY0; half4 maxY1;
    half4 maxZ0; half4 maxZ1;
}; // 96 bytes (< 1 single 128-byte M5 cache line!)

struct Bvh8Params {
    uint vertexCount;
    uint primCount;
    uint numLevels;
    uint maxPairs;
    float queryRadius;
    float queryRadiusSq;
    uint levelOffset[8];
    uint levelCount[8];
    float sweepScale;     // 0.0f for exact s=1 (or step 0), (bvhStride - 1) for velocity-expanded swept bounds
    uint saveAmortCache;  // 1 when bvhStride > 1 to populate 4-slot predicted candidate cache for odd-step rescore
    uint _pad0;
    uint _pad1;
};

constant float BVH_FP16_SCALE = 32.0f;
constant float BVH_FP16_SCALE2 = BVH_FP16_SCALE * BVH_FP16_SCALE;

inline void bvh8PackNodeP(device Bvh8Node& dst, threadgroup const packed_float3* lo, threadgroup const packed_float3* hi, uint base, thread float3& outLo, thread float3& outHi) {
    float3 lo0 = float3(lo[base + 0u]), hi0 = float3(hi[base + 0u]);
    float3 lo1 = float3(lo[base + 1u]), hi1 = float3(hi[base + 1u]);
    float3 lo2 = float3(lo[base + 2u]), hi2 = float3(hi[base + 2u]);
    float3 lo3 = float3(lo[base + 3u]), hi3 = float3(hi[base + 3u]);
    float3 lo4 = float3(lo[base + 4u]), hi4 = float3(hi[base + 4u]);
    float3 lo5 = float3(lo[base + 5u]), hi5 = float3(hi[base + 5u]);
    float3 lo6 = float3(lo[base + 6u]), hi6 = float3(hi[base + 6u]);
    float3 lo7 = float3(lo[base + 7u]), hi7 = float3(hi[base + 7u]);
    // Pre-scale bounds by 32x into normal FP16 range so small query radii (e.g. 5mm -> d2*1024 = 0.0256)
    // stay >400x above FP16 subnormal (6.1e-5) with zero extra multiplies inside the traversal loop.
    dst.minX0 = bvh4RoundDownHalf4(float4(lo0.x, lo1.x, lo2.x, lo3.x) * BVH_FP16_SCALE);
    dst.minX1 = bvh4RoundDownHalf4(float4(lo4.x, lo5.x, lo6.x, lo7.x) * BVH_FP16_SCALE);
    dst.minY0 = bvh4RoundDownHalf4(float4(lo0.y, lo1.y, lo2.y, lo3.y) * BVH_FP16_SCALE);
    dst.minY1 = bvh4RoundDownHalf4(float4(lo4.y, lo5.y, lo6.y, lo7.y) * BVH_FP16_SCALE);
    dst.minZ0 = bvh4RoundDownHalf4(float4(lo0.z, lo1.z, lo2.z, lo3.z) * BVH_FP16_SCALE);
    dst.minZ1 = bvh4RoundDownHalf4(float4(lo4.z, lo5.z, lo6.z, lo7.z) * BVH_FP16_SCALE);
    dst.maxX0 = bvh4RoundUpHalf4(float4(hi0.x, hi1.x, hi2.x, hi3.x) * BVH_FP16_SCALE);
    dst.maxX1 = bvh4RoundUpHalf4(float4(hi4.x, hi5.x, hi6.x, hi7.x) * BVH_FP16_SCALE);
    dst.maxY0 = bvh4RoundUpHalf4(float4(hi0.y, hi1.y, hi2.y, hi3.y) * BVH_FP16_SCALE);
    dst.maxY1 = bvh4RoundUpHalf4(float4(hi4.y, hi5.y, hi6.y, hi7.y) * BVH_FP16_SCALE);
    dst.maxZ0 = bvh4RoundUpHalf4(float4(hi0.z, hi1.z, hi2.z, hi3.z) * BVH_FP16_SCALE);
    dst.maxZ1 = bvh4RoundUpHalf4(float4(hi4.z, hi5.z, hi6.z, hi7.z) * BVH_FP16_SCALE);
    float3 aLo = min(min(lo0, lo1), min(lo2, lo3));
    float3 bLo = min(min(lo4, lo5), min(lo6, lo7));
    float3 aHi = max(max(hi0, hi1), max(hi2, hi3));
    float3 bHi = max(max(hi4, hi5), max(hi6, hi7));
    outLo = min(aLo, bLo);
    outHi = max(aHi, bHi);
}

// 512 threads/tg: builds L0 (64 nodes) + L1 (8 nodes) + L2 (1 node) + packs pos4(xyz, compId) & predPos4 in 1 pass!
kernel void bvh8_refit_both_bottom(
    constant Bvh8Params& faceU [[buffer(0)]],
    constant Bvh8Params& edgeU [[buffer(1)]],
    device const float* pos [[buffer(2)]],
    device const uint4* faceVertsOrdered [[buffer(3)]],
    device const uint4* edgeVertsOrdered [[buffer(4)]],
    device Bvh8Node* faceNodes [[buffer(5)]],
    device Bvh8Node* edgeNodes [[buffer(6)]],
    device BvhBounds* faceScratchOut [[buffer(7)]],
    device BvhBounds* edgeScratchOut [[buffer(8)]],
    device float4* pos4Out [[buffer(9)]],
    device atomic_uint* pairCounts [[buffer(10)]],
    device const uint* vertComp [[buffer(11)]],
    device const float4* prevPos4 [[buffer(12)]],
    device float4* predPos4Out [[buffer(13)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (tgId == 0u && lid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }

    uint fTg = (faceU.primCount + 511u) >> 9u;
    uint eTg = (edgeU.primCount + 511u) >> 9u;
    float sweep = faceU.sweepScale;

    if (tgId >= fTg + eTg) {
        uint v = (tgId - fTg - eTg) * 512u + lid;
        if (v < faceU.vertexCount) {
            uint o = v * 3u;
            float3 p = float3(pos[o], pos[o + 1u], pos[o + 2u]);
            pos4Out[v] = float4(p, as_type<float>(vertComp[v]));
            if (faceU.saveAmortCache != 0u) {
                float3 pPred = (sweep > 0.0f) ? (p + (p - prevPos4[v].xyz) * sweep) : p;
                predPos4Out[v] = float4(pPred, 0.0f);
            }
        }
        return;
    }

    threadgroup packed_float3 sLo[512];
    threadgroup packed_float3 sHi[512];
    threadgroup packed_float3 l0Lo[64];
    threadgroup packed_float3 l0Hi[64];
    threadgroup packed_float3 l1Lo[8];
    threadgroup packed_float3 l1Hi[8];

    bool isFace = (tgId < fTg);
    uint localTg = isFace ? tgId : (tgId - fTg);
    constant Bvh8Params& u = isFace ? faceU : edgeU;
    device Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    device BvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    uint idx = localTg * 512u + lid;
    float3 lo(100.0f), hi(-100.0f);
    if (idx < u.primCount) {
        if (isFace) {
            uint4 fv = faceVertsOrdered[idx];
            float3 a = bvhReadV3(pos, fv.x);
            float3 b = bvhReadV3(pos, fv.y);
            float3 c = bvhReadV3(pos, fv.z);
            lo = min(a, min(b, c));
            hi = max(a, max(b, c));
            if (sweep > 0.0f) {
                float3 aP = a + (a - prevPos4[fv.x].xyz) * sweep;
                float3 bP = b + (b - prevPos4[fv.y].xyz) * sweep;
                float3 cP = c + (c - prevPos4[fv.z].xyz) * sweep;
                lo = min(lo, min(aP, min(bP, cP)));
                hi = max(hi, max(aP, max(bP, cP)));
            }
        } else {
            uint4 ev = edgeVertsOrdered[idx];
            float3 a = bvhReadV3(pos, ev.x);
            float3 b = bvhReadV3(pos, ev.y);
            lo = min(a, b);
            hi = max(a, b);
            if (sweep > 0.0f) {
                float3 aP = a + (a - prevPos4[ev.x].xyz) * sweep;
                float3 bP = b + (b - prevPos4[ev.y].xyz) * sweep;
                lo = min(lo, min(aP, bP));
                hi = max(hi, max(aP, bP));
            }
        }
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 64u) {
        uint n0 = localTg * 64u + lid;
        float3 uLo(100.0f), uHi(-100.0f);
        if (n0 < u.levelCount[0]) {
            bvh8PackNodeP(nodes[u.levelOffset[0] + n0], sLo, sHi, lid * 8u, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (u.numLevels > 1u && lid < 8u) {
        uint n1 = localTg * 8u + lid;
        float3 uLo(100.0f), uHi(-100.0f);
        if (n1 < u.levelCount[1]) {
            bvh8PackNodeP(nodes[u.levelOffset[1] + n1], l0Lo, l0Hi, lid * 8u, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (u.numLevels > 2u && lid == 0u) {
        if (localTg < u.levelCount[2]) {
            float3 rLo, rHi;
            bvh8PackNodeP(nodes[u.levelOffset[2] + localTg], l1Lo, l1Hi, 0u, rLo, rHi);
            scratchOut[localTg].lo = rLo;
            scratchOut[localTg].hi = rHi;
        }
    }
}

// 256 threads/tg, 2 threadgroups total (1 face, 1 edge): builds L3 + L4 + L5 (Root) in 1 single pass!
kernel void bvh8_refit_both_upper(
    constant Bvh8Params& faceU [[buffer(0)]],
    constant Bvh8Params& edgeU [[buffer(1)]],
    constant Bvh4BothUpperParams& up [[buffer(2)]],
    device const BvhBounds* faceScratchIn [[buffer(3)]],
    device const BvhBounds* edgeScratchIn [[buffer(4)]],
    device Bvh8Node* faceNodes [[buffer(5)]],
    device Bvh8Node* edgeNodes [[buffer(6)]],
    device BvhBounds* faceScratchOut [[buffer(7)]],
    device BvhBounds* edgeScratchOut [[buffer(8)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    bool isFace = (tgId < up.faceTgCount);
    uint localTg = isFace ? tgId : (tgId - up.faceTgCount);
    uint inCount = isFace ? up.faceInCount : up.edgeInCount;
    constant Bvh8Params& u = isFace ? faceU : edgeU;
    device const BvhBounds* scratchIn = isFace ? faceScratchIn : edgeScratchIn;
    device Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    device BvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    threadgroup packed_float3 sLo[256];
    threadgroup packed_float3 sHi[256];
    threadgroup packed_float3 l0Lo[32];
    threadgroup packed_float3 l0Hi[32];
    threadgroup packed_float3 l1Lo[8];
    threadgroup packed_float3 l1Hi[8];

    uint idx = localTg * 256u + lid;
    float3 lo(100.0f), hi(-100.0f);
    if (idx < inCount) {
        BvhBounds b = scratchIn[idx];
        lo = float3(b.lo);
        hi = float3(b.hi);
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lvl0 = up.startLevel;
    if (lvl0 < u.numLevels && lid < 32u) {
        uint n0 = localTg * 32u + lid;
        float3 uLo(100.0f), uHi(-100.0f);
        if (n0 < u.levelCount[lvl0]) {
            bvh8PackNodeP(nodes[u.levelOffset[lvl0] + n0], sLo, sHi, lid * 8u, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lvl1 = lvl0 + 1u;
    if (lvl1 < u.numLevels && lid < 8u) {
        uint n1 = localTg * 4u + lid;
        float3 uLo(100.0f), uHi(-100.0f);
        if (lid < 4u && n1 < u.levelCount[lvl1]) {
            bvh8PackNodeP(nodes[u.levelOffset[lvl1] + n1], l0Lo, l0Hi, lid * 8u, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lvl2 = lvl0 + 2u;
    if (lvl2 < u.numLevels && lid == 0u) {
        if (localTg < u.levelCount[lvl2]) {
            float3 rLo, rHi;
            bvh8PackNodeP(nodes[u.levelOffset[lvl2] + localTg], l1Lo, l1Hi, 0u, rLo, rHi);
            scratchOut[localTg].lo = rLo;
            scratchOut[localTg].hi = rHi;
        }
    }
}

constant float BVH_LOCAL_CREASE_R2 = 0.0024f * 0.0024f;
constant uint BVH_INVALID_ID = 0xFFFFFFFFu;
constant bool kBvhAmort [[function_constant(0)]];

// Convert squared radius (m^2) into pre-scaled BVH8 FP16 squared units (32^2 = 1024x).
inline half bvh8ScaleR2Half(float r2) {
    return half(min(r2 * BVH_FP16_SCALE2 * 1.005f + 1.0e-3f, 65000.0f));
}

inline bool bvh8InTop4(uint id, thread const uint* topId, uint topCnt) {
    for (uint i = 0u; i < topCnt; i++) if (topId[i] == id) return true;
    return false;
}

inline void bvh8InsertTop4(
    uint val, float d2,
    thread uint* topVal, thread float* topD2,
    thread uint& topCnt, thread uint& worstIdx, thread float& r2
) {
    if (topCnt < 4u) {
        topVal[topCnt] = val;
        topD2[topCnt] = d2;
        topCnt++;
        if (topCnt == 4u) {
            uint w0 = (topD2[1] > topD2[0]) ? 1u : 0u;
            uint w1 = (topD2[3] > topD2[2]) ? 3u : 2u;
            worstIdx = (topD2[w1] > topD2[w0]) ? w1 : w0;
            r2 = topD2[worstIdx];
        }
    } else if (d2 < r2) {
        topVal[worstIdx] = val;
        topD2[worstIdx] = d2;
        uint w0 = (topD2[1] > topD2[0]) ? 1u : 0u;
        uint w1 = (topD2[3] > topD2[2]) ? 3u : 2u;
        worstIdx = (topD2[w1] > topD2[w0]) ? w1 : w0;
        r2 = topD2[worstIdx];
    }
}

// ---------- Split VT Query: specialized at compile time via kBvhAmort (zero register overhead for s=1!) ----------
kernel void bvh8_query_vt(
    constant Bvh8Params& faceU [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint* vertOrder [[buffer(2)]],
    device const uint4* faceVertsOrdered [[buffer(3)]],
    device const Bvh8Node* faceNodes [[buffer(4)]],
    device atomic_uint* pairCounts [[buffer(5)]],
    device uint* vtPairV [[buffer(6)]],
    device uint* vtPairF [[buffer(7)]],
    device const uint4* vertAdj8 [[buffer(8)]],
    device const float4* predPos4 [[buffer(9)]],
    device uint4* amortVtCache [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    constexpr uint TOP_K = 4u;
    uint stack[32];
    uint topId[TOP_K] = { BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID };
    float topD2[TOP_K];
    uint topCnt = 0u;
    uint worstIdx = 0u;
    int sp = 0;

    bool active = (tid < faceU.vertexCount);
    uint v = active ? vertOrder[tid] : 0u;

    if (active) {
        float4 p4 = pos4[v];
        float3 p = p4.xyz;
        uint myComp = as_type<uint>(p4.w);
        float r2 = faceU.queryRadiusSq;

        // Amortized s=2 tracks Top-4 predicted next-step ordered faces; eliminated at compile time for s=1.
        uint cOrd[TOP_K] = { BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID };
        float cD2[TOP_K];
        uint cCnt = 0u;
        uint cWorstIdx = 0u;
        float cR2 = faceU.queryRadiusSq;

        float3 qLo = p, qHi = p;
        if (kBvhAmort) {
            float3 pPredInit = predPos4[v].xyz;
            qLo = min(p, pPredInit);
            qHi = max(p, pPredInit);
        }
        half3 loH = bvh4RoundDownHalf3(qLo * BVH_FP16_SCALE);
        half3 hiH = bvh4RoundUpHalf3(qHi * BVH_FP16_SCALE);
        half r2H = bvh8ScaleR2Half(r2);

        uint curLvl = faceU.numLevels - 1u;
        uint curIdx = 0u;
        bool hasNode = true;

        while (hasNode) {
            Bvh8Node nd = faceNodes[faceU.levelOffset[curLvl] + curIdx];
            half4 gx0 = max(max(nd.minX0 - hiH.x, loH.x - nd.maxX0), half4(0.0h));
            half4 gy0 = max(max(nd.minY0 - hiH.y, loH.y - nd.maxY0), half4(0.0h));
            half4 gz0 = max(max(nd.minZ0 - hiH.z, loH.z - nd.maxZ0), half4(0.0h));
            half4 d20 = fma(gx0, gx0, fma(gy0, gy0, gz0 * gz0));

            half4 gx1 = max(max(nd.minX1 - hiH.x, loH.x - nd.maxX1), half4(0.0h));
            half4 gy1 = max(max(nd.minY1 - hiH.y, loH.y - nd.maxY1), half4(0.0h));
            half4 gz1 = max(max(nd.minZ1 - hiH.z, loH.z - nd.maxZ1), half4(0.0h));
            half4 d21 = fma(gx1, gx1, fma(gy1, gy1, gz1 * gz1));

            uint mask = (uint(d20.x <= r2H)
                      | (uint(d20.y <= r2H) << 1u)
                      | (uint(d20.z <= r2H) << 2u)
                      | (uint(d20.w <= r2H) << 3u)
                      | (uint(d21.x <= r2H) << 4u)
                      | (uint(d21.y <= r2H) << 5u)
                      | (uint(d21.z <= r2H) << 6u)
                      | (uint(d21.w <= r2H) << 7u));

            if (curLvl == 0u) {
                if (mask != 0u) {
                    // Keep 1-ring adjacency & pPred scoped to leaf evaluation so internal-node traversal
                    // stays below the Apple GPU register-file occupancy cliff.
                    uint pBase = curIdx << 3u;
                    bool adjLoaded = false;
                    uint4 adj0 = uint4(BVH_INVALID_ID), adj1 = uint4(BVH_INVALID_ID);
                    float3 pPred = kBvhAmort ? predPos4[v].xyz : p;

                    while (mask != 0u) {
                        uint c = ctz(mask);
                        mask &= (mask - 1u);
                        uint k = pBase + c;
                        uint4 fv = faceVertsOrdered[k];
                        uint a = fv.x, b = fv.y, cc = fv.z;
                        if (v == a || v == b || v == cc) continue;

                        float4 pa4 = pos4[a];
                        bool isLocal = false;
                        if (as_type<uint>(pa4.w) == myComp) {
                            if (!adjLoaded) { adj0 = vertAdj8[v * 2u]; adj1 = vertAdj8[v * 2u + 1u]; adjLoaded = true; }
                            isLocal = any(adj0 == a) || any(adj1 == a) || any(adj0 == b) || any(adj1 == b) || any(adj0 == cc) || any(adj1 == cc);
                        }

                        bool tightened = false;
                        float limitNow = isLocal ? min(r2, BVH_LOCAL_CREASE_R2) : r2;
                        float d2Now = bvhTriDistSqBounded(pa4.xyz, pos4[b].xyz, pos4[cc].xyz, p, limitNow);
                        if (d2Now < limitNow) {
                            bvh8InsertTop4(fv.w, d2Now, topId, topD2, topCnt, worstIdx, r2);
                            tightened = true;
                        }

                        if (kBvhAmort) {
                            float limitPred = isLocal ? min(cR2, BVH_LOCAL_CREASE_R2) : cR2;
                            float d2Pred = bvhTriDistSqBounded(predPos4[a].xyz, predPos4[b].xyz, predPos4[cc].xyz, pPred, limitPred);
                            if (d2Pred < limitPred) {
                                bvh8InsertTop4(k, d2Pred, cOrd, cD2, cCnt, cWorstIdx, cR2);
                                tightened = true;
                            }
                        }
                        if (tightened) {
                            r2H = bvh8ScaleR2Half(kBvhAmort ? max(r2, cR2) : r2);
                        }
                    }
                }
                if (sp > 0) {
                    uint entry = stack[--sp];
                    curLvl = entry >> 24u;
                    curIdx = entry & 0x00FFFFFFu;
                } else {
                    hasNode = false;
                }
            } else {
                if (mask != 0u) {
                    uint nextLvl = curLvl - 1u;
                    uint cBase = curIdx << 3u;
                    uint firstC = ctz(mask);
                    mask &= (mask - 1u);
                    if (mask != 0u) {
                        uint cLvl = nextLvl << 24u;
                        while (mask != 0u) {
                            uint c = ctz(mask);
                            mask &= (mask - 1u);
                            if (sp < 32) stack[sp++] = cLvl | (cBase + c);
                        }
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (sp > 0) {
                    uint entry = stack[--sp];
                    curLvl = entry >> 24u;
                    curIdx = entry & 0x00FFFFFFu;
                } else {
                    hasNode = false;
                }
            }
        }

        if (kBvhAmort) {
            if (cCnt > 0u) {
                amortVtCache[tid] = uint4(cOrd[0], cOrd[1], cOrd[2], cOrd[3]);
            } else {
                amortVtCache[tid].x = BVH_INVALID_ID;
            }
        }
    }

    uint simdTotal = simd_sum(topCnt);
    if (simdTotal > 0u) {
        uint baseSlot = 0u;
        if (simd_is_first()) {
            baseSlot = atomic_fetch_add_explicit(&pairCounts[0], simdTotal, memory_order_relaxed);
        }
        baseSlot = simd_broadcast_first(baseSlot) + simd_prefix_exclusive_sum(topCnt);
        for (uint i = 0u; i < topCnt; i++) {
            uint s = baseSlot + i;
            if (s < faceU.maxPairs) { vtPairV[s] = v; vtPairF[s] = topId[i]; }
        }
    }
}

// ---------- Split EE Query: specialized at compile time via kBvhAmort (zero register overhead for s=1!) ----------
kernel void bvh8_query_ee(
    constant Bvh8Params& edgeU [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* edgeVertsOrdered [[buffer(2)]],
    device const Bvh8Node* edgeNodes [[buffer(3)]],
    device atomic_uint* pairCounts [[buffer(4)]],
    device uint* eePair0 [[buffer(5)]],
    device uint* eePair1 [[buffer(6)]],
    device const uint4* vertAdj8 [[buffer(7)]],
    device const float4* predPos4 [[buffer(8)]],
    device uint4* amortEeCache [[buffer(9)]],
    uint qIdx [[thread_position_in_grid]]
) {
    constexpr uint TOP_K = 4u;
    uint stack[32];
    uint topId[TOP_K] = { BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID };
    float topD2[TOP_K];
    uint topCnt = 0u;
    uint worstIdx = 0u;
    int sp = 0;

    bool active = (qIdx < edgeU.primCount);
    uint4 ev = active ? edgeVertsOrdered[qIdx] : uint4(0u);
    uint u0 = ev.x, u1 = ev.y, origE = ev.z;

    if (active) {
        float4 p04 = pos4[u0];
        float3 p0 = p04.xyz;
        uint myComp = as_type<uint>(p04.w);
        float3 p1 = pos4[u1].xyz;
        float3 d1 = p1 - p0;
        float aLen2 = dot(d1, d1);
        float invA = 1.0f / max(aLen2, 1.0e-12f);
        float r2 = edgeU.queryRadiusSq;

        uint cOrd[TOP_K] = { BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID };
        float cD2[TOP_K];
        uint cCnt = 0u;
        uint cWorstIdx = 0u;
        float cR2 = edgeU.queryRadiusSq;

        float3 qLo = min(p0, p1), qHi = max(p0, p1);
        if (kBvhAmort) {
            float3 p0P = predPos4[u0].xyz;
            float3 p1P = predPos4[u1].xyz;
            qLo = min(qLo, min(p0P, p1P));
            qHi = max(qHi, max(p0P, p1P));
        }
        half3 loH = bvh4RoundDownHalf3(qLo * BVH_FP16_SCALE);
        half3 hiH = bvh4RoundUpHalf3(qHi * BVH_FP16_SCALE);
        half r2H = bvh8ScaleR2Half(r2);

        uint curLvl = edgeU.numLevels - 1u;
        uint curIdx = 0u;
        bool hasNode = true;

        while (hasNode) {
            Bvh8Node nd = edgeNodes[edgeU.levelOffset[curLvl] + curIdx];
            half4 gx0 = max(max(nd.minX0 - hiH.x, loH.x - nd.maxX0), half4(0.0h));
            half4 gy0 = max(max(nd.minY0 - hiH.y, loH.y - nd.maxY0), half4(0.0h));
            half4 gz0 = max(max(nd.minZ0 - hiH.z, loH.z - nd.maxZ0), half4(0.0h));
            half4 d20 = fma(gx0, gx0, fma(gy0, gy0, gz0 * gz0));

            half4 gx1 = max(max(nd.minX1 - hiH.x, loH.x - nd.maxX1), half4(0.0h));
            half4 gy1 = max(max(nd.minY1 - hiH.y, loH.y - nd.maxY1), half4(0.0h));
            half4 gz1 = max(max(nd.minZ1 - hiH.z, loH.z - nd.maxZ1), half4(0.0h));
            half4 d21 = fma(gx1, gx1, fma(gy1, gy1, gz1 * gz1));

            uint mask = (uint(d20.x <= r2H)
                      | (uint(d20.y <= r2H) << 1u)
                      | (uint(d20.z <= r2H) << 2u)
                      | (uint(d20.w <= r2H) << 3u)
                      | (uint(d21.x <= r2H) << 4u)
                      | (uint(d21.y <= r2H) << 5u)
                      | (uint(d21.z <= r2H) << 6u)
                      | (uint(d21.w <= r2H) << 7u));

            if (curLvl == 0u) {
                uint pBase = curIdx << 3u;
                if (qIdx >= pBase) {
                    uint skip = min(8u, qIdx - pBase + 1u);
                    mask &= (0xFFu << skip);
                }
                if (mask != 0u) {
                    // Keep 1-ring adjacency (16 regs) & predicted edge endpoints (11 regs) scoped to leaf
                    // evaluation so internal-node traversal stays spill-free on Apple Silicon.
                    bool adjLoaded = false;
                    uint4 u0a0 = uint4(BVH_INVALID_ID), u0a1 = uint4(BVH_INVALID_ID);
                    uint4 u1a0 = uint4(BVH_INVALID_ID), u1a1 = uint4(BVH_INVALID_ID);
                    float3 p0Pred = kBvhAmort ? predPos4[u0].xyz : p0;
                    float3 p1Pred = kBvhAmort ? predPos4[u1].xyz : p1;
                    float3 d1Pred = p1Pred - p0Pred;
                    float aLen2Pred = dot(d1Pred, d1Pred);
                    float invAPred = 1.0f / max(aLen2Pred, 1.0e-12f);

                    while (mask != 0u) {
                        uint c = ctz(mask);
                        mask &= (mask - 1u);
                        uint k = pBase + c;
                        uint4 ov = edgeVertsOrdered[k];
                        uint v0 = ov.x, v1 = ov.y;
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;

                        float4 q04 = pos4[v0];
                        bool isLocal = false;
                        if (as_type<uint>(q04.w) == myComp) {
                            if (!adjLoaded) {
                                u0a0 = vertAdj8[u0 * 2u]; u0a1 = vertAdj8[u0 * 2u + 1u];
                                u1a0 = vertAdj8[u1 * 2u]; u1a1 = vertAdj8[u1 * 2u + 1u];
                                adjLoaded = true;
                            }
                            isLocal = any(u0a0 == v0) || any(u0a1 == v0) || any(u1a0 == v0) || any(u1a1 == v0)
                                   || any(u0a0 == v1) || any(u0a1 == v1) || any(u1a0 == v1) || any(u1a1 == v1);
                        }

                        bool tightened = false;
                        float limitNow = isLocal ? min(r2, BVH_LOCAL_CREASE_R2) : r2;
                        float d2Now = bvhEdgeDistSqFast(p0, d1, aLen2, invA, q04.xyz, pos4[v1].xyz);
                        if (d2Now < limitNow) {
                            bvh8InsertTop4(ov.z, d2Now, topId, topD2, topCnt, worstIdx, r2);
                            tightened = true;
                        }

                        if (kBvhAmort) {
                            float limitPred = isLocal ? min(cR2, BVH_LOCAL_CREASE_R2) : cR2;
                            float d2Pred = bvhEdgeDistSqFast(p0Pred, d1Pred, aLen2Pred, invAPred, predPos4[v0].xyz, predPos4[v1].xyz);
                            if (d2Pred < limitPred) {
                                bvh8InsertTop4(k, d2Pred, cOrd, cD2, cCnt, cWorstIdx, cR2);
                                tightened = true;
                            }
                        }
                        if (tightened) {
                            r2H = bvh8ScaleR2Half(kBvhAmort ? max(r2, cR2) : r2);
                        }
                    }
                }
                if (sp > 0) {
                    uint entry = stack[--sp];
                    curLvl = entry >> 24u;
                    curIdx = entry & 0x00FFFFFFu;
                } else {
                    hasNode = false;
                }
            } else {
                uint cBase = curIdx << 3u;
                uint minChild = (qIdx + 1u) >> (3u * curLvl);
                if (minChild > cBase) {
                    uint skip = min(8u, minChild - cBase);
                    mask &= (0xFFu << skip);
                }
                if (mask != 0u) {
                    uint nextLvl = curLvl - 1u;
                    uint firstC = ctz(mask);
                    mask &= (mask - 1u);
                    if (mask != 0u) {
                        uint cLvl = nextLvl << 24u;
                        while (mask != 0u) {
                            uint c = ctz(mask);
                            mask &= (mask - 1u);
                            if (sp < 32) stack[sp++] = cLvl | (cBase + c);
                        }
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (sp > 0) {
                    uint entry = stack[--sp];
                    curLvl = entry >> 24u;
                    curIdx = entry & 0x00FFFFFFu;
                } else {
                    hasNode = false;
                }
            }
        }

        if (kBvhAmort) {
            if (cCnt > 0u) {
                amortEeCache[qIdx] = uint4(cOrd[0], cOrd[1], cOrd[2], cOrd[3]);
            } else {
                amortEeCache[qIdx].x = BVH_INVALID_ID;
            }
        }
    }

    uint simdTotal = simd_sum(topCnt);
    if (simdTotal > 0u) {
        uint baseSlot = 0u;
        if (simd_is_first()) {
            baseSlot = atomic_fetch_add_explicit(&pairCounts[1], simdTotal, memory_order_relaxed);
        }
        baseSlot = simd_broadcast_first(baseSlot) + simd_prefix_exclusive_sum(topCnt);
        for (uint i = 0u; i < topCnt; i++) {
            uint s = baseSlot + i;
            if (s < edgeU.maxPairs) { eePair0[s] = origE; eePair1[s] = topId[i]; }
        }
    }
}

// ---------- Odd-Step Amortized Kernels (Zero BVH Refit / Traversal!) ----------
kernel void bvh8_amort_clear_pack(
    constant Bvh8Params& faceU [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* vertComp [[buffer(2)]],
    device float4* pos4Out [[buffer(3)]],
    device atomic_uint* pairCounts [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (gid < faceU.vertexCount) {
        uint o = gid * 3u;
        pos4Out[gid] = float4(pos[o], pos[o + 1u], pos[o + 2u], as_type<float>(vertComp[gid]));
    }
}

kernel void bvh8_rescore_vt(
    constant Bvh8Params& faceU [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint4* amortVtCache [[buffer(3)]],
    device const uint4* vertAdj8 [[buffer(4)]],
    device atomic_uint* pairCounts [[buffer(5)]],
    device uint* vtPairV [[buffer(6)]],
    device uint* vtPairF [[buffer(7)]],
    device const uint4* faceAdj4 [[buffer(8)]],
    device const uint* vertOrder [[buffer(9)]],
    device const uint4* faceVertsOrdered [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    uint topId[4] = { BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID };
    float topD2[4];
    uint topCnt = 0u;
    uint worstIdx = 0u;
    uint v = 0u;

    if (tid < faceU.vertexCount) {
        uint4 c0 = amortVtCache[tid];
        if (c0.x != BVH_INVALID_ID) {
            v = vertOrder[tid];
            uint cands[4] = { c0.x, c0.y, c0.z, c0.w };
            float4 p4 = pos4[v];
            float3 p = p4.xyz;
            uint myComp = as_type<uint>(p4.w);
            float r2 = faceU.queryRadiusSq;
            bool adjLoaded = false;
            uint4 adj0 = uint4(BVH_INVALID_ID), adj1 = uint4(BVH_INVALID_ID);

            for (uint i = 0u; i < 4u; i++) {
                uint k = cands[i];
                if (k >= faceU.primCount) continue;
                uint4 fv = faceVertsOrdered[k];
                uint f = fv.w;
                if (bvh8InTop4(f, topId, topCnt)) continue;
                uint a = fv.x, b = fv.y, cc = fv.z;
                if (v == a || v == b || v == cc) continue;
                float4 pa4 = pos4[a];
                bool isLocal = false;
                if (as_type<uint>(pa4.w) == myComp) {
                    if (!adjLoaded) { adj0 = vertAdj8[v * 2u]; adj1 = vertAdj8[v * 2u + 1u]; adjLoaded = true; }
                    isLocal = any(adj0 == a) || any(adj1 == a) || any(adj0 == b) || any(adj1 == b) || any(adj0 == cc) || any(adj1 == cc);
                }
                float limitD2 = isLocal ? min(r2, BVH_LOCAL_CREASE_R2) : r2;
                float d2 = bvhTriDistSqBounded(pa4.xyz, pos4[b].xyz, pos4[cc].xyz, p, limitD2);
                if (d2 < limitD2) {
                    bvh8InsertTop4(f, d2, topId, topD2, topCnt, worstIdx, r2);
                }
            }
            // 1-ring target-face expansion around closest hit for sliding / accelerating surfaces
            if (topCnt > 0u) {
                uint min0 = 0u;
                for (uint k = 1u; k < topCnt; k++) if (topD2[k] < topD2[min0]) min0 = k;
                uint4 fa = faceAdj4[topId[min0]];
                uint extra[3] = { fa.x, fa.y, fa.z };
                for (uint i = 0u; i < 3u; i++) {
                    uint f = extra[i];
                    if (f >= faceU.primCount || bvh8InTop4(f, topId, topCnt)) continue;
                    uint fo = f * 3u;
                    uint a = faces[fo], b = faces[fo + 1u], cc = faces[fo + 2u];
                    if (v == a || v == b || v == cc) continue;
                    float4 pa4 = pos4[a];
                    bool isLocal = false;
                    if (as_type<uint>(pa4.w) == myComp) {
                        if (!adjLoaded) { adj0 = vertAdj8[v * 2u]; adj1 = vertAdj8[v * 2u + 1u]; adjLoaded = true; }
                        isLocal = any(adj0 == a) || any(adj1 == a) || any(adj0 == b) || any(adj1 == b) || any(adj0 == cc) || any(adj1 == cc);
                    }
                    float limitD2 = isLocal ? min(r2, BVH_LOCAL_CREASE_R2) : r2;
                    float d2 = bvhTriDistSqBounded(pa4.xyz, pos4[b].xyz, pos4[cc].xyz, p, limitD2);
                    if (d2 < limitD2) {
                        bvh8InsertTop4(f, d2, topId, topD2, topCnt, worstIdx, r2);
                    }
                }
            }
        }
    }

    uint simdTotal = simd_sum(topCnt);
    if (simdTotal > 0u) {
        uint baseSlot = 0u;
        if (simd_is_first()) {
            baseSlot = atomic_fetch_add_explicit(&pairCounts[0], simdTotal, memory_order_relaxed);
        }
        baseSlot = simd_broadcast_first(baseSlot) + simd_prefix_exclusive_sum(topCnt);
        for (uint i = 0u; i < topCnt; i++) {
            uint s = baseSlot + i;
            if (s < faceU.maxPairs) { vtPairV[s] = v; vtPairF[s] = topId[i]; }
        }
    }
}

kernel void bvh8_rescore_ee(
    constant Bvh8Params& edgeU [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint4* edgeVertsOrdered [[buffer(2)]],
    device const uint4* amortEeCache [[buffer(3)]],
    device const uint4* vertAdj8 [[buffer(4)]],
    device atomic_uint* pairCounts [[buffer(5)]],
    device uint* eePair0 [[buffer(6)]],
    device uint* eePair1 [[buffer(7)]],
    uint qIdx [[thread_position_in_grid]]
) {
    uint topId[4] = { BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID, BVH_INVALID_ID };
    float topD2[4];
    uint topCnt = 0u;
    uint worstIdx = 0u;
    uint origE = 0u;

    if (qIdx < edgeU.primCount) {
        uint4 c0 = amortEeCache[qIdx];
        if (c0.x != BVH_INVALID_ID) {
            uint cands[4] = { c0.x, c0.y, c0.z, c0.w };
            uint4 ev = edgeVertsOrdered[qIdx];
            uint u0 = ev.x, u1 = ev.y;
            origE = ev.z;
            float4 p04 = pos4[u0];
            float3 p0 = p04.xyz;
            uint myComp = as_type<uint>(p04.w);
            float3 p1 = pos4[u1].xyz;
            float3 d1 = p1 - p0;
            float aLen2 = dot(d1, d1);
            float invA = 1.0f / max(aLen2, 1.0e-12f);
            float r2 = edgeU.queryRadiusSq;

            bool adjLoaded = false;
            uint4 u0a0 = uint4(BVH_INVALID_ID), u0a1 = uint4(BVH_INVALID_ID);
            uint4 u1a0 = uint4(BVH_INVALID_ID), u1a1 = uint4(BVH_INVALID_ID);

            for (uint i = 0u; i < 4u; i++) {
                uint k = cands[i];
                if (k >= edgeU.primCount) continue;
                uint4 ov = edgeVertsOrdered[k];
                if (bvh8InTop4(ov.z, topId, topCnt)) continue;
                uint v0 = ov.x, v1 = ov.y;
                if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                float4 q04 = pos4[v0];
                bool isLocal = false;
                if (as_type<uint>(q04.w) == myComp) {
                    if (!adjLoaded) {
                        u0a0 = vertAdj8[u0 * 2u]; u0a1 = vertAdj8[u0 * 2u + 1u];
                        u1a0 = vertAdj8[u1 * 2u]; u1a1 = vertAdj8[u1 * 2u + 1u];
                        adjLoaded = true;
                    }
                    isLocal = any(u0a0 == v0) || any(u0a1 == v0) || any(u1a0 == v0) || any(u1a1 == v0)
                           || any(u0a0 == v1) || any(u0a1 == v1) || any(u1a0 == v1) || any(u1a1 == v1);
                }
                float limitD2 = isLocal ? min(r2, BVH_LOCAL_CREASE_R2) : r2;
                float d2 = bvhEdgeDistSqFast(p0, d1, aLen2, invA, q04.xyz, pos4[v1].xyz);
                if (d2 < limitD2) {
                    bvh8InsertTop4(ov.z, d2, topId, topD2, topCnt, worstIdx, r2);
                }
            }
        }
    }

    uint simdTotal = simd_sum(topCnt);
    if (simdTotal > 0u) {
        uint baseSlot = 0u;
        if (simd_is_first()) {
            baseSlot = atomic_fetch_add_explicit(&pairCounts[1], simdTotal, memory_order_relaxed);
        }
        baseSlot = simd_broadcast_first(baseSlot) + simd_prefix_exclusive_sum(topCnt);
        for (uint i = 0u; i < topCnt; i++) {
            uint s = baseSlot + i;
            if (s < edgeU.maxPairs) { eePair0[s] = origE; eePair1[s] = topId[i]; }
        }
    }
}

