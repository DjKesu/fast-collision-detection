// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// Exercises ST-kNN across alternating backend switches on a coarse mesh where every edge exceeds
// 2*queryRadius (so every edge enters the long-edge queue):
//   1. ST (step 0) -> meshlet-knn (step 1) -> ST (step 2) -> bvh8 (step 3) -> ST (step 4)
//      and repeated alternating cycles must produce zero invalid/duplicate pairs and match an
//      uninterrupted ST-kNN control detector in exact VT/EE counts and pair sets.
//   2. Starting with another backend on step 0 must not skip ST-kNN's initial hash build.
#include "fast_collision.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    N = 8,
    kVerts = 2 * (N + 1) * (N + 1),
    kFaces = 2 * 2 * N * N
};

static const float kRadius = 0.0075f;
static const float kSpacing = 0.04f;
static const float kGap = 0.003f;

static int cmpU64(const void* a, const void* b) {
    const uint64_t x = *(const uint64_t*)a;
    const uint64_t y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

static uint64_t packPair(uint32_t a, uint32_t b) {
    return ((uint64_t)a << 32) | (uint64_t)b;
}

static void buildCoarseSheets(float* pos, uint32_t* faces) {
    for (int layer = 0; layer < 2; ++layer) {
        const float ox = layer ? 0.004f : 0.0f;
        const float oy = layer ? 0.005f : 0.0f;
        const float z  = layer ? kGap : 0.0f;
        for (int j = 0; j <= N; ++j) {
            for (int i = 0; i <= N; ++i) {
                float* p = pos + 3 * (layer * (N + 1) * (N + 1) + j * (N + 1) + i);
                p[0] = kSpacing * (float)i + ox;
                p[1] = kSpacing * (float)j + oy;
                p[2] = z;
            }
        }
    }
    uint32_t* f = faces;
    for (int layer = 0; layer < 2; ++layer) {
        const uint32_t base = (uint32_t)(layer * (N + 1) * (N + 1));
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < N; ++i) {
                const uint32_t a = base + (uint32_t)(j * (N + 1) + i);
                const uint32_t b = a + 1u;
                const uint32_t c = a + (uint32_t)(N + 1);
                const uint32_t d = c + 1u;
                *f++ = a; *f++ = b; *f++ = d;
                *f++ = a; *f++ = d; *f++ = c;
            }
        }
    }
}

static int validateAndSort(
    const uint32_t* faces,
    const uint32_t* edges,
    uint32_t vertCount,
    uint32_t faceCount,
    uint32_t edgeCount,
    const uint32_t* vtV,
    const uint32_t* vtF,
    uint32_t vtCount,
    const uint32_t* ee0,
    const uint32_t* ee1,
    uint32_t eeCount,
    uint64_t* outVtKeys,
    uint64_t* outEeKeys
) {
    for (uint32_t k = 0; k < vtCount; ++k) {
        const uint32_t v = vtV[k];
        const uint32_t f = vtF[k];
        if (v >= vertCount || f >= faceCount) return 1;
        const uint32_t f0 = faces[f * 3u + 0u];
        const uint32_t f1 = faces[f * 3u + 1u];
        const uint32_t f2 = faces[f * 3u + 2u];
        if (v == f0 || v == f1 || v == f2) return 2;
        outVtKeys[k] = packPair(v, f);
    }
    qsort(outVtKeys, vtCount, sizeof(uint64_t), cmpU64);
    for (uint32_t k = 1; k < vtCount; ++k) {
        if (outVtKeys[k] == outVtKeys[k - 1u]) return 3;
    }

    for (uint32_t k = 0; k < eeCount; ++k) {
        const uint32_t a = ee0[k];
        const uint32_t b = ee1[k];
        if (a >= edgeCount || b >= edgeCount || a == b) return 4;
        const uint32_t lo = (a < b) ? a : b;
        const uint32_t hi = (a < b) ? b : a;
        const uint32_t u0 = edges[lo * 2u + 0u];
        const uint32_t u1 = edges[lo * 2u + 1u];
        const uint32_t v0 = edges[hi * 2u + 0u];
        const uint32_t v1 = edges[hi * 2u + 1u];
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return 5;
        outEeKeys[k] = packPair(lo, hi);
    }
    qsort(outEeKeys, eeCount, sizeof(uint64_t), cmpU64);
    for (uint32_t k = 1; k < eeCount; ++k) {
        if (outEeKeys[k] == outEeKeys[k - 1u]) return 6;
    }
    return 0;
}

static int compareKeys(const uint64_t* a, uint32_t na, const uint64_t* b, uint32_t nb) {
    if (na != nb) return 1;
    for (uint32_t k = 0; k < na; ++k) {
        if (a[k] != b[k]) return 1;
    }
    return 0;
}

static int testAlternatingSwitches(void) {
    float pos[3 * kVerts];
    uint32_t faces[3 * kFaces];
    buildCoarseSheets(pos, faces);

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, kRadius, &cfg);
    cfg.hash_stride = 2u;

    FcdDetector* sw = fcd_create(pos, kVerts, faces, kFaces, &cfg);
    FcdDetector* ctrl = fcd_create(pos, kVerts, faces, kFaces, &cfg);
    if (!sw || !ctrl) {
        fprintf(stderr, "FAIL: fcd_create returned NULL\n");
        fcd_destroy(sw);
        fcd_destroy(ctrl);
        return 1;
    }

    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(sw, &maxVt, &maxEe);
    const uint32_t edgeCount = fcd_edge_count(sw);
    uint32_t* edges = (uint32_t*)malloc((size_t)edgeCount * 2u * sizeof(uint32_t));
    uint32_t* vtV0 = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    uint32_t* vtF0 = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    uint32_t* ee00 = (uint32_t*)malloc((size_t)maxEe * sizeof(uint32_t));
    uint32_t* ee10 = (uint32_t*)malloc((size_t)maxEe * sizeof(uint32_t));
    uint32_t* vtV1 = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    uint32_t* vtF1 = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    uint32_t* ee01 = (uint32_t*)malloc((size_t)maxEe * sizeof(uint32_t));
    uint32_t* ee11 = (uint32_t*)malloc((size_t)maxEe * sizeof(uint32_t));
    uint64_t* vtK0 = (uint64_t*)malloc((size_t)maxVt * sizeof(uint64_t));
    uint64_t* eeK0 = (uint64_t*)malloc((size_t)maxEe * sizeof(uint64_t));
    uint64_t* vtK1 = (uint64_t*)malloc((size_t)maxVt * sizeof(uint64_t));
    uint64_t* eeK1 = (uint64_t*)malloc((size_t)maxEe * sizeof(uint64_t));
    if (!edges || !vtV0 || !vtF0 || !ee00 || !ee10 || !vtV1 || !vtF1 || !ee01 || !ee11 ||
        !vtK0 || !eeK0 || !vtK1 || !eeK1) {
        fprintf(stderr, "FAIL: OOM\n");
        return 2;
    }
    fcd_get_edges(sw, edges);

    const FcdBackend detours[3] = {
        FCD_BACKEND_MESHLET_KNN,
        FCD_BACKEND_BVH8,
        FCD_BACKEND_GRID_HASH
    };

    int rc = 0;
    for (int iter = 0; iter < 16 && rc == 0; ++iter) {
        FcdDetectStats stSw, stCtrl;
        fcd_set_backend(sw, FCD_BACKEND_ST_KNN);
        if (fcd_detect(sw, pos, kRadius, vtV0, vtF0, ee00, ee10, &stSw) != 0 ||
            fcd_detect(ctrl, pos, kRadius, vtV1, vtF1, ee01, ee11, &stCtrl) != 0) {
            fprintf(stderr, "FAIL: fcd_detect error at iter %d\n", iter);
            rc = 3;
            break;
        }
        if (stSw.vt_count == 0u || stSw.ee_count == 0u) {
            fprintf(stderr, "FAIL: zero pairs at iter %d (vt=%u ee=%u)\n", iter, stSw.vt_count, stSw.ee_count);
            rc = 4;
            break;
        }
        int vErr = validateAndSort(faces, edges, kVerts, kFaces, edgeCount,
                                   vtV0, vtF0, stSw.vt_count, ee00, ee10, stSw.ee_count, vtK0, eeK0);
        int cErr = validateAndSort(faces, edges, kVerts, kFaces, edgeCount,
                                   vtV1, vtF1, stCtrl.vt_count, ee01, ee11, stCtrl.ee_count, vtK1, eeK1);
        if (vErr != 0 || cErr != 0) {
            fprintf(stderr, "FAIL: invalid/duplicate pairs at iter %d (sw=%d ctrl=%d)\n", iter, vErr, cErr);
            rc = 5;
            break;
        }
        if (compareKeys(vtK0, stSw.vt_count, vtK1, stCtrl.vt_count) != 0 ||
            compareKeys(eeK0, stSw.ee_count, eeK1, stCtrl.ee_count) != 0) {
            fprintf(stderr, "FAIL: parity mismatch at iter %d (sw vt=%u ee=%u vs ctrl vt=%u ee=%u)\n",
                    iter, stSw.vt_count, stSw.ee_count, stCtrl.vt_count, stCtrl.ee_count);
            rc = 6;
            break;
        }
        fcd_set_backend(sw, detours[iter % 3]);
        FcdDetectStats stDetour;
        if (fcd_detect(sw, pos, kRadius, vtV0, vtF0, ee00, ee10, &stDetour) != 0) {
            fprintf(stderr, "FAIL: detour detect error at iter %d\n", iter);
            rc = 7;
            break;
        }
    }

    free(edges); free(vtV0); free(vtF0); free(ee00); free(ee10);
    free(vtV1); free(vtF1); free(ee01); free(ee11);
    free(vtK0); free(eeK0); free(vtK1); free(eeK1);
    fcd_destroy(sw);
    fcd_destroy(ctrl);
    return rc;
}

static int testFirstStAfterOtherBackend(void) {
    const float pos[18] = {
        -0.002f, -0.002f, 0.000f,   0.002f, -0.002f, 0.000f,   0.000f, 0.002f, 0.000f,
        -0.001f, -0.001f, 0.001f,   0.003f, -0.001f, 0.001f,   0.001f, 0.003f, 0.001f
    };
    const uint32_t faces[6] = { 0u, 1u, 2u, 3u, 4u, 5u };

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, kRadius, &cfg);
    cfg.hash_stride = 2u;

    FcdDetector* fresh = fcd_create(pos, 6u, faces, 2u, &cfg);
    if (!fresh) return 10;
    FcdDetectStats expStats;
    if (fcd_detect(fresh, pos, kRadius, NULL, NULL, NULL, NULL, &expStats) != 0 || expStats.vt_count == 0u) {
        fcd_destroy(fresh);
        return 11;
    }
    fcd_destroy(fresh);

    const FcdBackend starts[3] = {
        FCD_BACKEND_MESHLET_KNN,
        FCD_BACKEND_BVH8,
        FCD_BACKEND_GRID_HASH
    };
    for (int i = 0; i < 3; ++i) {
        cfg.backend = starts[i];
        FcdDetector* det = fcd_create(pos, 6u, faces, 2u, &cfg);
        if (!det) return 12;
        FcdDetectStats st0, st1;
        if (fcd_detect(det, pos, kRadius, NULL, NULL, NULL, NULL, &st0) != 0) {
            fcd_destroy(det);
            return 13;
        }
        fcd_set_backend(det, FCD_BACKEND_ST_KNN);
        if (fcd_detect(det, pos, kRadius, NULL, NULL, NULL, NULL, &st1) != 0) {
            fcd_destroy(det);
            return 14;
        }
        fcd_destroy(det);
        if (st1.vt_count != expStats.vt_count || st1.ee_count != expStats.ee_count) {
            fprintf(stderr, "FAIL: first ST after backend %d got vt=%u ee=%u, expected vt=%u ee=%u\n",
                    (int)starts[i], st1.vt_count, st1.ee_count, expStats.vt_count, expStats.ee_count);
            return 15;
        }
    }
    return 0;
}

int main(void) {
    int rc = testAlternatingSwitches();
    if (rc != 0) return rc;
    rc = testFirstStAfterOtherBackend();
    if (rc != 0) return rc;
    printf("PASS: test_st_knn_backend_switch\n");
    return 0;
}
