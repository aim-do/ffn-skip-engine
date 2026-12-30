// CPU engine for squared-ReLU transformers stored as Q4_K GGUF: dead-column skipping, early termination, two-pass output layer.
// x86 with AVX-512; links against ggml from llama.cpp. See README.md in this folder.
// Key DDR5 / Zen 4 optimizations tested directly against llama-bench and an earlier version of this engine:
//   1. Parallelized serial sections: Q8_K block-parallel from_float (d=3072 & ff=9216), parallel
//      lut_prep_groups (96 groups), parallel RoPE, parallel head FWHT + LUT, AVX-512 layer_norm & attn.
//   2. MADV_HUGEPAGE (2 MiB huge pages) on GGUF weights + custom tables + parallel first-touch init.
//   3. Output-tiled packed-4bit W_down (DownTiled128: [tile_d][col][64B], TILE_D=128, split-half
//      packing -> zero shuffles, 1 exact cache line/col, FP16 dblk/dmin, AVX-512 register accumulators,
//      ZERO Y[nt][d] reduction buffer, ZERO extra OpenMP barrier per layer, bit-exact to GGUF!).
//   4. 64-row AVX-512 UpPlane64 (_mm512_shuffle_epi8) first-pass abort + native ggml VNNI pass-2.
//   5. 64-row AVX-512 2-bit nested bipolar Hadamard lm_head (--head two2: 4*b0 + 2*b1 - 3, fused
//      single LUT load, cutting exact pass-2 candidates from 20% = 51k rows down to 2% = 5.1k rows!).
//   6. Capped rolling software prefetch (--pf 4) instead of 48-prefetch LFB-overflow bursts.
//   7. Static / coarse-dynamic scheduling + 1-NUMA thread pinning support.

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const std::string & msg) {
    fprintf(stderr, "ENGINE_ERROR %s\n", msg.c_str());
    exit(2);
}

static inline void advise_huge(const void * ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!ptr || bytes < (2u << 20)) return;
    uintptr_t a = (uintptr_t) ptr;
    uintptr_t a0 = a & ~(uintptr_t) 4095;
    size_t len = bytes + (size_t) (a - a0);
    (void) madvise((void *) a0, len, MADV_HUGEPAGE);
#else
    (void) ptr;
    (void) bytes;
#endif
}

struct Arch {
    int L = 0, d = 0, heads = 0, kv = 0, hd = 0, ff = 0, vocab = 0, rot = 0;
    float theta = 10000.0f, eps = 1e-5f;
};

struct QMat {
    const uint8_t * data = nullptr;
    ggml_type type = GGML_TYPE_F32;
    int rows = 0, cols = 0;
    size_t row_bytes = 0;
    const ggml_type_traits_cpu * tr = nullptr;
    const ggml_type_traits_cpu * tv = nullptr;
    ggml_type vt = GGML_TYPE_F32;
    size_t q8_blk_bytes = 0;
};

// ---------------------------------------------------------------------------------------------
// Output-tiled exact column-wise W_down (TILE_D = 128 -> 64 B = 1 cache line per Q4_K column!)
// Split-half 4-bit packing: byte k in [0..63] holds low nibble = r=k, high nibble = r=k+64.
// Zero L1D thrashing, zero Y[nt][d] reduction buffer, zero accuracy loss vs GGUF!
// ---------------------------------------------------------------------------------------------
static constexpr int TILE_D = 128;

struct DownTiled {
    bool q6 = false;
    int h = 0, d = 0, ntiles = 0, sub = 32, nsb = 0, nblk = 0;
    size_t col_bytes = 0;  // 64 for Q4_K, 128 for Q6_K
    // Layout: [ntiles][h][col_bytes]
    std::vector<uint8_t> codes;
    // Layout: [ntiles][nsb][128]
    std::vector<uint8_t> sc, mn;
    // Layout: [ntiles][nblk][128] raw fp16
    std::vector<uint16_t> dblk, dmin;
};

struct Layer {
    const float *ln1w = nullptr, *ln1b = nullptr, *ln2w = nullptr, *ln2b = nullptr;
    QMat wq, wk, wv, wo, up, down;
    DownTiled dt;
};

struct Model {
    Arch a;
    ggml_context * ctx = nullptr;
    QMat emb, out;
    const float *lnfw = nullptr, *lnfb = nullptr;
    std::vector<Layer> layers;
};

static ggml_tensor * tensor(ggml_context * ctx, const std::string & name) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t) die("missing tensor " + name);
    return t;
}

static QMat qmat(ggml_context * ctx, const std::string & name, int rows, int cols) {
    ggml_tensor * t = tensor(ctx, name);
    if ((int) t->ne[0] != cols || (int) t->ne[1] != rows) {
        die("shape mismatch " + name);
    }
    QMat m;
    m.data = (const uint8_t *) t->data;
    m.type = t->type;
    m.rows = rows;
    m.cols = cols;
    m.row_bytes = ggml_row_size(t->type, cols);
    m.tr = ggml_get_type_traits_cpu(t->type);
    if (!m.tr || !m.tr->vec_dot) die("missing vec_dot for " + name);
    m.vt = m.tr->vec_dot_type;
    m.tv = ggml_get_type_traits_cpu(m.vt);
    if (m.vt != GGML_TYPE_Q8_K || !m.tv || !m.tv->from_float) die("expected Q8_K input for " + name);
    m.q8_blk_bytes = ggml_row_size(GGML_TYPE_Q8_K, 256);
    advise_huge(m.data, (size_t) rows * m.row_bytes);
    return m;
}

static const float * fvec(ggml_context * ctx, const std::string & name, int n) {
    ggml_tensor * t = tensor(ctx, name);
    if (t->type != GGML_TYPE_F32 || (int) t->ne[0] != n) die("bad fvec " + name);
    return (const float *) t->data;
}

static inline void k4_scale_min(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

static void build_down_tiled(const QMat & W, DownTiled & dt) {
    const int d = W.rows, h = W.cols;
    if (d % TILE_D != 0 || h % 256 != 0) die("DownTiled dims");
    dt.d = d;
    dt.h = h;
    dt.ntiles = d / TILE_D;
    dt.q6 = (W.type == GGML_TYPE_Q6_K);
    if (!dt.q6 && W.type != GGML_TYPE_Q4_K) die("W_down must be Q4_K or Q6_K");
    dt.sub = dt.q6 ? 16 : 32;
    dt.nsb = h / dt.sub;
    dt.nblk = h / 256;
    dt.col_bytes = dt.q6 ? (size_t) TILE_D : (size_t) (TILE_D / 2);

    const size_t tile_code_bytes = (size_t) h * dt.col_bytes;
    const size_t tile_sc_bytes = (size_t) dt.nsb * TILE_D;
    const size_t tile_blk_elems = (size_t) dt.nblk * TILE_D;

    dt.codes.resize((size_t) dt.ntiles * tile_code_bytes);
    dt.sc.resize((size_t) dt.ntiles * tile_sc_bytes);
    if (!dt.q6) dt.mn.resize((size_t) dt.ntiles * tile_sc_bytes);
    dt.dblk.resize((size_t) dt.ntiles * tile_blk_elems);
    if (!dt.q6) dt.dmin.resize((size_t) dt.ntiles * tile_blk_elems);

    advise_huge(dt.codes.data(), dt.codes.size());
    advise_huge(dt.sc.data(), dt.sc.size());
    if (!dt.q6) advise_huge(dt.mn.data(), dt.mn.size());

    // Parallel first-touch per tile!
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < dt.ntiles; ++t) {
        uint8_t * tcodes = dt.codes.data() + (size_t) t * tile_code_bytes;
        uint8_t * tsc = dt.sc.data() + (size_t) t * tile_sc_bytes;
        uint8_t * tmn = dt.q6 ? nullptr : (dt.mn.data() + (size_t) t * tile_sc_bytes);
        uint16_t * tdblk = dt.dblk.data() + (size_t) t * tile_blk_elems;
        uint16_t * tdmin = dt.q6 ? nullptr : (dt.dmin.data() + (size_t) t * tile_blk_elems);
        memset(tcodes, 0, tile_code_bytes);
        for (int r = 0; r < TILE_D; ++r) {
            const int i = t * TILE_D + r;
            const uint8_t * row = W.data + (size_t) i * W.row_bytes;
            for (int b = 0; b < dt.nblk; ++b) {
                if (!dt.q6) {
                    const uint8_t * blk = row + (size_t) b * 144;
                    uint16_t hd, hm;
                    memcpy(&hd, blk, 2);
                    memcpy(&hm, blk + 2, 2);
                    tdblk[(size_t) b * TILE_D + r] = hd;
                    tdmin[(size_t) b * TILE_D + r] = hm;
                    const uint8_t * scales = blk + 4;
                    const uint8_t * q = blk + 16;
                    const int byte_off = r & 63;
                    const int shift = (r >= 64) ? 4 : 0;
                    for (int s = 0; s < 8; ++s) {
                        uint8_t sc, m;
                        k4_scale_min(s, scales, &sc, &m);
                        const int sb = b * 8 + s;
                        tsc[(size_t) sb * TILE_D + r] = sc;
                        tmn[(size_t) sb * TILE_D + r] = m;
                        const uint8_t * qq = q + (s / 2) * 32;
                        for (int l = 0; l < 32; ++l) {
                            const int j = b * 256 + s * 32 + l;
                            const uint8_t code = (s & 1) ? (uint8_t) (qq[l] >> 4) : (uint8_t) (qq[l] & 0xF);
                            tcodes[(size_t) j * 64 + byte_off] |= (uint8_t) (code << shift);
                        }
                    }
                } else {
                    const uint8_t * blk = row + (size_t) b * 210;
                    const uint8_t * ql = blk;
                    const uint8_t * qh = blk + 128;
                    const int8_t * sc = (const int8_t *) (blk + 192);
                    uint16_t hd;
                    memcpy(&hd, blk + 208, 2);
                    tdblk[(size_t) b * TILE_D + r] = hd;
                    for (int s = 0; s < 16; ++s) tsc[(size_t) (b * 16 + s) * TILE_D + r] = (uint8_t) sc[s];
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t * l4 = ql + half * 64;
                        const uint8_t * h2 = qh + half * 32;
                        for (int l = 0; l < 32; ++l) {
                            const int q1 = (int) ((l4[l] & 0xF) | (((h2[l] >> 0) & 3) << 4)) - 32;
                            const int q2 = (int) ((l4[l + 32] & 0xF) | (((h2[l] >> 2) & 3) << 4)) - 32;
                            const int q3 = (int) ((l4[l] >> 4) | (((h2[l] >> 4) & 3) << 4)) - 32;
                            const int q4 = (int) ((l4[l + 32] >> 4) | (((h2[l] >> 6) & 3) << 4)) - 32;
                            const int j0 = b * 256 + half * 128 + l;
                            tcodes[(size_t) (j0 + 0) * TILE_D + r] = (uint8_t) (int8_t) q1;
                            tcodes[(size_t) (j0 + 32) * TILE_D + r] = (uint8_t) (int8_t) q2;
                            tcodes[(size_t) (j0 + 64) * TILE_D + r] = (uint8_t) (int8_t) q3;
                            tcodes[(size_t) (j0 + 96) * TILE_D + r] = (uint8_t) (int8_t) q4;
                        }
                    }
                }
            }
        }
    }
}

static float down_tiled_value(const DownTiled & dt, int i, int j) {
    const int t = i / TILE_D, r = i % TILE_D;
    const int sb = j / dt.sub, b = j / 256;
    const size_t tile_sc_bytes = (size_t) dt.nsb * TILE_D;
    const size_t tile_blk_elems = (size_t) dt.nblk * TILE_D;
    const float db = ggml_fp16_to_fp32(dt.dblk[(size_t) t * tile_blk_elems + (size_t) b * TILE_D + r]);
    if (!dt.q6) {
        const size_t tile_code_bytes = (size_t) dt.h * 64;
        const uint8_t byte = dt.codes[(size_t) t * tile_code_bytes + (size_t) j * 64 + (r & 63)];
        const int code = (r >= 64) ? (byte >> 4) : (byte & 0xF);
        const float sc = (float) dt.sc[(size_t) t * tile_sc_bytes + (size_t) sb * TILE_D + r];
        const float mn = (float) dt.mn[(size_t) t * tile_sc_bytes + (size_t) sb * TILE_D + r];
        const float dm = ggml_fp16_to_fp32(dt.dmin[(size_t) t * tile_blk_elems + (size_t) b * TILE_D + r]);
        return db * sc * (float) code - dm * mn;
    } else {
        const size_t tile_code_bytes = (size_t) dt.h * TILE_D;
        const int8_t code = (int8_t) dt.codes[(size_t) t * tile_code_bytes + (size_t) j * TILE_D + r];
        const int8_t sc = (int8_t) dt.sc[(size_t) t * tile_sc_bytes + (size_t) sb * TILE_D + r];
        return db * (float) sc * (float) code;
    }
}

static int g_pf = 4;       // capped rolling prefetch lines (NOT 64!)
static int g_pf_ahead = 2;
static double g_tsc_ms = 0.0;
static int g_dyn = 0;      // 0 = static (best for 1-NUMA 512 MiB L3 reuse!), 1 = dynamic

static inline void pf_rec(const uint8_t * p, size_t nbytes) {
    if (g_pf <= 0) return;
    const size_t lim = std::min(nbytes, (size_t) g_pf * 64);
    for (size_t o = 0; o < lim; o += 64) _mm_prefetch((const char *) p + o, _MM_HINT_T0);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline __m512 ld_u8_512(const uint8_t * p) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) p)));
}
static inline __m512 ld_i8_512(const uint8_t * p) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) p)));
}
static inline __m512 ld_f16_512(const uint16_t * p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) p));
}
#endif

static inline __m256 ld_u8_256(const uint8_t * p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) p)));
}
static inline __m256 ld_i8_256(const uint8_t * p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) p)));
}

// Compute output tile t (128 contiguous output rows) directly into x_tile[0..127] (+=)
static void down_tiled_tile(const DownTiled & dt, int t, const int * live, const float * act_live, int n_live, float * x_tile) {
    if (n_live <= 0) return;
    const size_t tile_code_bytes = (size_t) dt.h * dt.col_bytes;
    const size_t tile_sc_bytes = (size_t) dt.nsb * TILE_D;
    const size_t tile_blk_elems = (size_t) dt.nblk * TILE_D;
    const uint8_t * tcodes = dt.codes.data() + (size_t) t * tile_code_bytes;
    const uint8_t * tsc = dt.sc.data() + (size_t) t * tile_sc_bytes;
    const uint8_t * tmn = dt.q6 ? nullptr : (dt.mn.data() + (size_t) t * tile_sc_bytes);
    const uint16_t * tdblk = dt.dblk.data() + (size_t) t * tile_blk_elems;
    const uint16_t * tdmin = dt.q6 ? nullptr : (dt.dmin.data() + (size_t) t * tile_blk_elems);

    if (g_pf > 0) {
        for (int w = 0; w < std::min(n_live, g_pf_ahead); ++w) {
            _mm_prefetch((const char *) (tcodes + (size_t) live[w] * dt.col_bytes), _MM_HINT_T0);
        }
    }

#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512 out[8];
    for (int k = 0; k < 8; ++k) out[k] = _mm512_loadu_ps(x_tile + k * 16);

    if (!dt.q6) {
        const __m512i m4 = _mm512_set1_epi8(0x0F);
        int p = 0;
        while (p < n_live) {
            const int b = live[p] >> 8;
            __m512 T[8], U[8];
            bool t_first = true;
            while (p < n_live && (live[p] >> 8) == b) {
                const int sb = live[p] >> 5;
                __m512 S[8];
                float sa = 0.0f;
                bool s_first = true;
                while (p < n_live && (live[p] >> 5) == sb) {
                    const int j = live[p];
                    if (g_pf > 0 && p + g_pf_ahead < n_live) {
                        _mm_prefetch((const char *) (tcodes + (size_t) live[p + g_pf_ahead] * 64), _MM_HINT_T0);
                    }
                    const float a = act_live[p];
                    sa += a;
                    const __m512 va = _mm512_set1_ps(a);
                    const __m512i x = _mm512_loadu_si512((const void *) (tcodes + (size_t) j * 64));
                    const __m512i lo = _mm512_and_si512(x, m4);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m4);
                    const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(lo)));
                    const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(lo, 1)));
                    const __m512 f2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(lo, 2)));
                    const __m512 f3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(lo, 3)));
                    const __m512 f4 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(hi)));
                    const __m512 f5 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(hi, 1)));
                    const __m512 f6 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(hi, 2)));
                    const __m512 f7 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(hi, 3)));
                    if (s_first) {
                        S[0] = _mm512_mul_ps(va, f0); S[1] = _mm512_mul_ps(va, f1);
                        S[2] = _mm512_mul_ps(va, f2); S[3] = _mm512_mul_ps(va, f3);
                        S[4] = _mm512_mul_ps(va, f4); S[5] = _mm512_mul_ps(va, f5);
                        S[6] = _mm512_mul_ps(va, f6); S[7] = _mm512_mul_ps(va, f7);
                        s_first = false;
                    } else {
                        S[0] = _mm512_fmadd_ps(va, f0, S[0]); S[1] = _mm512_fmadd_ps(va, f1, S[1]);
                        S[2] = _mm512_fmadd_ps(va, f2, S[2]); S[3] = _mm512_fmadd_ps(va, f3, S[3]);
                        S[4] = _mm512_fmadd_ps(va, f4, S[4]); S[5] = _mm512_fmadd_ps(va, f5, S[5]);
                        S[6] = _mm512_fmadd_ps(va, f6, S[6]); S[7] = _mm512_fmadd_ps(va, f7, S[7]);
                    }
                    ++p;
                }
                const uint8_t * scp = tsc + (size_t) sb * TILE_D;
                const uint8_t * mnp = tmn + (size_t) sb * TILE_D;
                const __m512 vsa = _mm512_set1_ps(sa);
                if (t_first) {
                    for (int k = 0; k < 8; ++k) {
                        T[k] = _mm512_mul_ps(ld_u8_512(scp + k * 16), S[k]);
                        U[k] = _mm512_mul_ps(ld_u8_512(mnp + k * 16), vsa);
                    }
                    t_first = false;
                } else {
                    for (int k = 0; k < 8; ++k) {
                        T[k] = _mm512_fmadd_ps(ld_u8_512(scp + k * 16), S[k], T[k]);
                        U[k] = _mm512_fmadd_ps(ld_u8_512(mnp + k * 16), vsa, U[k]);
                    }
                }
            }
            const uint16_t * db = tdblk + (size_t) b * TILE_D;
            const uint16_t * dm = tdmin + (size_t) b * TILE_D;
            for (int k = 0; k < 8; ++k) {
                out[k] = _mm512_fmadd_ps(ld_f16_512(db + k * 16), T[k], out[k]);
                out[k] = _mm512_fnmadd_ps(ld_f16_512(dm + k * 16), U[k], out[k]);
            }
        }
    } else {
        int p = 0;
        while (p < n_live) {
            const int b = live[p] >> 8;
            __m512 T[8];
            bool t_first = true;
            while (p < n_live && (live[p] >> 8) == b) {
                const int sb = live[p] >> 4;
                __m512 S[8];
                bool s_first = true;
                while (p < n_live && (live[p] >> 4) == sb) {
                    const int j = live[p];
                    if (g_pf > 0 && p + g_pf_ahead < n_live) {
                        const char * np = (const char *) (tcodes + (size_t) live[p + g_pf_ahead] * TILE_D);
                        _mm_prefetch(np, _MM_HINT_T0);
                        _mm_prefetch(np + 64, _MM_HINT_T0);
                    }
                    const __m512 va = _mm512_set1_ps(act_live[p]);
                    const uint8_t * cp = tcodes + (size_t) j * TILE_D;
                    if (s_first) {
                        for (int k = 0; k < 8; ++k) S[k] = _mm512_mul_ps(va, ld_i8_512(cp + k * 16));
                        s_first = false;
                    } else {
                        for (int k = 0; k < 8; ++k) S[k] = _mm512_fmadd_ps(va, ld_i8_512(cp + k * 16), S[k]);
                    }
                    ++p;
                }
                const uint8_t * scp = tsc + (size_t) sb * TILE_D;
                if (t_first) {
                    for (int k = 0; k < 8; ++k) T[k] = _mm512_mul_ps(ld_i8_512(scp + k * 16), S[k]);
                    t_first = false;
                } else {
                    for (int k = 0; k < 8; ++k) T[k] = _mm512_fmadd_ps(ld_i8_512(scp + k * 16), S[k], T[k]);
                }
            }
            const uint16_t * db = tdblk + (size_t) b * TILE_D;
            for (int k = 0; k < 8; ++k) out[k] = _mm512_fmadd_ps(ld_f16_512(db + k * 16), T[k], out[k]);
        }
    }
    for (int k = 0; k < 8; ++k) _mm512_storeu_ps(x_tile + k * 16, out[k]);
#else
    // Clean AVX2 fallback for local non-AVX512 testing
    float S[TILE_D], T[TILE_D], U[TILE_D];
    int p = 0;
    while (p < n_live) {
        const int b = live[p] >> 8;
        bool t_first = true;
        while (p < n_live && (live[p] >> 8) == b) {
            const int sb = live[p] / dt.sub;
            float sa = 0.0f;
            bool s_first = true;
            while (p < n_live && (live[p] / dt.sub) == sb) {
                const int j = live[p];
                const float a = act_live[p];
                sa += a;
                if (!dt.q6) {
                    const uint8_t * cp = tcodes + (size_t) j * 64;
                    for (int r = 0; r < 64; ++r) {
                        const float v0 = a * (float) (cp[r] & 0xF);
                        const float v1 = a * (float) (cp[r] >> 4);
                        if (s_first) { S[r] = v0; S[r + 64] = v1; }
                        else { S[r] += v0; S[r + 64] += v1; }
                    }
                } else {
                    const int8_t * cp = (const int8_t *) (tcodes + (size_t) j * TILE_D);
                    for (int r = 0; r < TILE_D; ++r) {
                        const float v = a * (float) cp[r];
                        if (s_first) S[r] = v; else S[r] += v;
                    }
                }
                s_first = false;
                ++p;
            }
            const uint8_t * scp = tsc + (size_t) sb * TILE_D;
            if (!dt.q6) {
                const uint8_t * mnp = tmn + (size_t) sb * TILE_D;
                for (int r = 0; r < TILE_D; ++r) {
                    if (t_first) { T[r] = (float) scp[r] * S[r]; U[r] = (float) mnp[r] * sa; }
                    else { T[r] += (float) scp[r] * S[r]; U[r] += (float) mnp[r] * sa; }
                }
            } else {
                const int8_t * scs = (const int8_t *) scp;
                for (int r = 0; r < TILE_D; ++r) {
                    if (t_first) T[r] = (float) scs[r] * S[r]; else T[r] += (float) scs[r] * S[r];
                }
            }
            t_first = false;
        }
        const uint16_t * db = tdblk + (size_t) b * TILE_D;
        if (!dt.q6) {
            const uint16_t * dm = tdmin + (size_t) b * TILE_D;
            for (int r = 0; r < TILE_D; ++r) x_tile[r] += ggml_fp16_to_fp32(db[r]) * T[r] - ggml_fp16_to_fp32(dm[r]) * U[r];
        } else {
            for (int r = 0; r < TILE_D; ++r) x_tile[r] += ggml_fp16_to_fp32(db[r]) * T[r];
        }
    }
#endif
}

static double check_down_tiled(const QMat & W, const DownTiled & dt) {
    const ggml_type_traits * tt = ggml_get_type_traits(W.type);
    std::vector<float> ref(W.cols);
    double worst = 0.0;
    const int probes[4] = {0, 65, W.rows / 2 + 13, W.rows - 1};
    for (int p = 0; p < 4; ++p) {
        const int i = probes[p];
        tt->to_float(W.data + (size_t) i * W.row_bytes, ref.data(), W.cols);
        for (int j = 0; j < W.cols; ++j) worst = std::max(worst, (double) std::fabs(ref[j] - down_tiled_value(dt, i, j)));
    }
    // Also verify SIMD down_tiled_tile vs scalar across 8 active columns in multiple blocks!
    const int cols[8] = {0, 5, 31, 33, 255, 256, 513, W.cols - 1};
    const float acts[8] = {0.2f, 1.3f, 0.7f, 2.1f, 0.4f, 1.7f, 0.9f, 1.1f};
    for (int t = 0; t < std::min(2, dt.ntiles); ++t) {
        float got[TILE_D] = {0}, expv[TILE_D] = {0};
        down_tiled_tile(dt, t, cols, acts, 8, got);
        for (int r = 0; r < TILE_D; ++r) {
            double s = 0.0;
            for (int c = 0; c < 8; ++c) s += (double) acts[c] * (double) down_tiled_value(dt, t * TILE_D + r, cols[c]);
            expv[r] = (float) s;
            worst = std::max(worst, (double) std::fabs(got[r] - expv[r]));
        }
    }
    return worst;
}

// ---------------------------------------------------------------------------------------------
// 64-row AVX-512 UpPlane64: first-pass MSB sign plane of Q4_K (processes 64 rows per zmm pass!)
// ---------------------------------------------------------------------------------------------
struct UpPlane64 {
    int ff = 0, d = 0, nq = 0, ng = 0, nb = 0;
    size_t rec = 0;
    std::vector<uint8_t> data;  // [ff/64][rec]
    std::vector<float> err;     // [ff]
};

static inline int slot64(int r) { return (r & 1) ? (32 + r / 2) : (r / 2); }

static void build_up64(const QMat & W, UpPlane64 & up) {
    if (W.type != GGML_TYPE_Q4_K || W.rows % 64 != 0 || W.cols % 256 != 0) die("UpPlane64 dims/type");
    up.ff = W.rows;
    up.d = W.cols;
    up.nq = W.cols / 8;
    up.ng = W.cols / 32;
    up.nb = W.cols / 256;
    up.rec = (size_t) up.nq * 64 + (size_t) up.ng * 128 + (size_t) up.nb * 256;
    up.data.resize((size_t) (up.ff / 64) * up.rec);
    up.err.assign(up.ff, 0.0f);
    advise_huge(up.data.data(), up.data.size());

    #pragma omp parallel for schedule(static)
    for (int blk64 = 0; blk64 < up.ff / 64; ++blk64) {
        uint8_t * rec = up.data.data() + (size_t) blk64 * up.rec;
        memset(rec, 0, up.rec);
        uint8_t * bits = rec;
        uint8_t * sc = rec + (size_t) up.nq * 64;
        uint8_t * mn = sc + (size_t) up.ng * 64;
        ggml_fp16_t * hd = (ggml_fp16_t *) (mn + (size_t) up.ng * 64);
        ggml_fp16_t * dm = hd + (size_t) up.nb * 64;
        for (int r = 0; r < 64; ++r) {
            const int i = blk64 * 64 + r;
            const int sl = slot64(r);
            const uint8_t * row = W.data + (size_t) i * W.row_bytes;
            for (int b = 0; b < up.nb; ++b) {
                const uint8_t * blk = row + (size_t) b * 144;
                uint16_t h1, h2;
                memcpy(&h1, blk, 2);
                memcpy(&h2, blk + 2, 2);
                hd[(size_t) b * 64 + sl] = h1;
                dm[(size_t) b * 64 + sl] = h2;
                const uint8_t * scales = blk + 4;
                const uint8_t * q = blk + 16;
                for (int s = 0; s < 8; ++s) {
                    uint8_t s6, m6;
                    k4_scale_min(s, scales, &s6, &m6);
                    const int g = b * 8 + s;
                    sc[(size_t) g * 64 + sl] = s6;
                    mn[(size_t) g * 64 + sl] = m6;
                    const uint8_t * qq = q + (s / 2) * 32;
                    for (int l = 0; l < 32; ++l) {
                        const int code = (s & 1) ? (qq[l] >> 4) : (qq[l] & 0xF);
                        if (code & 8) {
                            const int c = g * 32 + l;
                            bits[(size_t) (c / 8) * 64 + r] |= (uint8_t) (1u << (c % 8));
                        }
                    }
                }
            }
        }
    }
}

// Parallel-ready group LUT preparation for a single group g in [0, d/32)
static inline void lut_prep_one_group(const float * x, int g, int8_t * xq, uint8_t * tabs, int * X, float * dg) {
    const float * xg = x + g * 32;
#if defined(__AVX512F__)
    const __m512 v0 = _mm512_loadu_ps(xg);
    const __m512 v1 = _mm512_loadu_ps(xg + 16);
    const __m512i absm = _mm512_set1_epi32(0x7fffffff);
    const __m512 abs0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), absm));
    const __m512 abs1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), absm));
    const float mx = std::max(_mm512_reduce_max_ps(_mm512_max_ps(abs0, abs1)), 1e-20f);
    const float delta = mx / 31.0f;
    dg[g] = delta;
    const __m512 inv = _mm512_set1_ps(1.0f / delta);
    const __m512i lo = _mm512_set1_epi32(-31), hi = _mm512_set1_epi32(31);
    const __m512i q0 = _mm512_min_epi32(hi, _mm512_max_epi32(lo, _mm512_cvtps_epi32(_mm512_mul_ps(v0, inv))));
    const __m512i q1 = _mm512_min_epi32(hi, _mm512_max_epi32(lo, _mm512_cvtps_epi32(_mm512_mul_ps(v1, inv))));
    X[g] = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
    _mm_storeu_si128((__m128i *) (xq + g * 32), _mm512_cvtsepi32_epi8(q0));
    _mm_storeu_si128((__m128i *) (xq + g * 32 + 16), _mm512_cvtsepi32_epi8(q1));
#else
    float mx = 1e-20f;
    for (int t = 0; t < 32; ++t) mx = std::max(mx, std::fabs(xg[t]));
    const float delta = mx / 31.0f;
    dg[g] = delta;
    const float inv = 1.0f / delta;
    int sum = 0;
    for (int t = 0; t < 32; ++t) {
        int q = (int) std::nearbyint(xg[t] * inv);
        q = std::max(-31, std::min(31, q));
        xq[g * 32 + t] = (int8_t) q;
        sum += q;
    }
    X[g] = sum;
#endif
    for (int p = g * 8; p < g * 8 + 8; ++p) {
        uint8_t * tb = tabs + (size_t) p * 16;
        const int8_t * q = xq + p * 4;
        int t[16];
        t[0] = 124;
        t[1] = 124 + q[0];
        t[2] = 124 + q[1];
        t[3] = t[1] + q[1];
        for (int n = 0; n < 4; ++n) t[4 + n] = t[n] + q[2];
        for (int n = 0; n < 8; ++n) t[8 + n] = t[n] + q[3];
        for (int n = 0; n < 16; ++n) tb[n] = (uint8_t) t[n];
    }
}

static void up_plane_block64(const UpPlane64 & up, const uint8_t * rec, const uint8_t * tabs, const int * X, const float * dg, float * g1) {
    const uint8_t * bits = rec;
    const uint8_t * sc = rec + (size_t) up.nq * 64;
    const uint8_t * mn = sc + (size_t) up.ng * 64;
    const uint16_t * hd = (const uint16_t *) (mn + (size_t) up.ng * 64);
    const uint16_t * dm = hd + (size_t) up.nb * 64;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    __m512 res[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int b = 0; b < up.nb; ++b) {
        __m512 aS[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        __m512 aM[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int s = 0; s < 8; ++s) {
            const int g = b * 8 + s;
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            for (int q = 4 * g; q < 4 * g + 4; ++q) {
                const __m512i x = _mm512_loadu_si512((const void *) (bits + (size_t) q * 64));
                const __m512i lo = _mm512_and_si512(x, m4);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), m4);
                const __m512i t0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (tabs + (size_t) (2 * q) * 16)));
                const __m512i t1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (tabs + (size_t) (2 * q + 1) * 16)));
                const __m512i r0 = _mm512_shuffle_epi8(t0, lo);
                const __m512i r1 = _mm512_shuffle_epi8(t1, hi);
                a0 = _mm512_add_epi16(a0, r0);
                a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r0, 8));
                a0 = _mm512_add_epi16(a0, r1);
                a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r1, 8));
            }
            const __m512i ev = _mm512_sub_epi16(a0, _mm512_slli_epi16(a1, 8));
            const __m512i cg = _mm512_set1_epi16((short) (7 * X[g] - 15872));
            const __m512i vE = _mm512_add_epi16(_mm512_slli_epi16(ev, 4), cg);
            const __m512i vO = _mm512_add_epi16(_mm512_slli_epi16(a1, 4), cg);
            const __m512 vdg = _mm512_set1_ps(0.5f * dg[g]);
            __m512 f[4];
            f[0] = _mm512_mul_ps(vdg, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(vE))));
            f[1] = _mm512_mul_ps(vdg, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(vE, 1))));
            f[2] = _mm512_mul_ps(vdg, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(vO))));
            f[3] = _mm512_mul_ps(vdg, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(vO, 1))));
            const __m512 xg = _mm512_set1_ps(dg[g] * (float) X[g]);
            const uint8_t * scp = sc + (size_t) g * 64;
            const uint8_t * mnp = mn + (size_t) g * 64;
            for (int k = 0; k < 4; ++k) {
                aS[k] = _mm512_fmadd_ps(ld_u8_512(scp + 16 * k), f[k], aS[k]);
                aM[k] = _mm512_fmadd_ps(ld_u8_512(mnp + 16 * k), xg, aM[k]);
            }
        }
        for (int k = 0; k < 4; ++k) {
            const __m512 vh = ld_f16_512(hd + (size_t) b * 64 + 16 * k);
            const __m512 vm = ld_f16_512(dm + (size_t) b * 64 + 16 * k);
            res[k] = _mm512_fmadd_ps(vh, aS[k], res[k]);
            res[k] = _mm512_fnmadd_ps(vm, aM[k], res[k]);
        }
    }
    for (int k = 0; k < 4; ++k) _mm512_storeu_ps(g1 + 16 * k, res[k]);
#else
    for (int r = 0; r < 64; ++r) g1[r] = 0.0f;
    for (int b = 0; b < up.nb; ++b) {
        float aS[64] = {0}, aM[64] = {0};
        for (int s = 0; s < 8; ++s) {
            const int g = b * 8 + s;
            int B[64] = {0};
            for (int q = 4 * g; q < 4 * g + 4; ++q) {
                const uint8_t * bp = bits + (size_t) q * 64;
                const uint8_t * t0 = tabs + (size_t) (2 * q) * 16;
                const uint8_t * t1 = tabs + (size_t) (2 * q + 1) * 16;
                for (int r = 0; r < 64; ++r) B[slot64(r)] += (int) t0[bp[r] & 0xF] + (int) t1[bp[r] >> 4];
            }
            for (int sl = 0; sl < 64; ++sl) {
                const float f = 0.5f * dg[g] * (float) (16 * (B[sl] - 992) + 7 * X[g]);
                aS[sl] += (float) sc[(size_t) g * 64 + sl] * f;
                aM[sl] += (float) mn[(size_t) g * 64 + sl] * (dg[g] * (float) X[g]);
            }
        }
        for (int sl = 0; sl < 64; ++sl) {
            g1[sl] += ggml_fp16_to_fp32(hd[(size_t) b * 64 + sl]) * aS[sl] - ggml_fp16_to_fp32(dm[(size_t) b * 64 + sl]) * aM[sl];
        }
    }
#endif
}

static double up_plane_row_ref(const QMat & W, int i, const int8_t * xq, const float * dg) {
    const uint8_t * row = W.data + (size_t) i * W.row_bytes;
    double tot = 0.0;
    for (int b = 0; b < W.cols / 256; ++b) {
        const uint8_t * blk = row + (size_t) b * 144;
        uint16_t h1, h2;
        memcpy(&h1, blk, 2);
        memcpy(&h2, blk + 2, 2);
        const double d = ggml_fp16_to_fp32(h1), dmin = ggml_fp16_to_fp32(h2);
        const uint8_t * scales = blk + 4;
        const uint8_t * q = blk + 16;
        for (int s = 0; s < 8; ++s) {
            uint8_t s6, m6;
            k4_scale_min(s, scales, &s6, &m6);
            const int g = b * 8 + s;
            const uint8_t * qq = q + (s / 2) * 32;
            double acc = 0.0;
            for (int l = 0; l < 32; ++l) {
                const int code = (s & 1) ? (qq[l] >> 4) : (qq[l] & 0xF);
                const double w = d * s6 * (8.0 * ((code >> 3) & 1) + 3.5) - dmin * m6;
                acc += w * (double) xq[g * 32 + l];
            }
            tot += acc * (double) dg[g];
        }
    }
    return tot;
}

// ---------------------------------------------------------------------------------------------
// 64-row AVX-512 Hadamard lm_head: supports BOTH 1-bit (bits_per_w=1) AND 2-bit nested bipolar
// (bits_per_w=2: q in {-3,-1,+1,+3} = 4*b0 + 2*b1 - 3, fused single LUT load -> 2% candidates!)
// ---------------------------------------------------------------------------------------------
struct HeadH {
    int V = 0, d = 0, nq = 0, block = 512, k = 0, bpw = 2;
    // bpw=1: [V/64][nq][64]; bpw=2: [V/64][nq][128] (64B of b0 then 64B of b1 per chunk q)
    std::vector<uint8_t> bits;
    std::vector<float> rowscale;
    float c = 1.0f, b = 0.0f;
    bool on = false;
};

static inline void fwht_one_block(float * y, int block) {
    const float norm = 1.0f / std::sqrt((float) block);
    for (int len = 1; len < block; len <<= 1) {
        for (int i = 0; i < block; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float u = y[j], v = y[j + len];
                y[j] = u + v;
                y[j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < block; ++i) y[i] *= norm;
}

static void fwht_blocks(float * x, int n, int block) {
    for (int o = 0; o < n; o += block) fwht_one_block(x + o, block);
}

static void build_head(const QMat & W, HeadH & hd, int block, double cand_frac, int bpw) {
    hd.V = W.rows;
    hd.d = W.cols;
    hd.nq = W.cols / 8;
    hd.block = block;
    hd.bpw = bpw;
    hd.k = std::max(1, (int) std::lround(cand_frac * W.rows));
    if (W.rows % 64 != 0 || W.cols % block != 0) die("head dims must be %64 and %block");
    const size_t blk_stride = (size_t) hd.nq * (size_t) (64 * bpw);
    hd.bits.resize((size_t) (W.rows / 64) * blk_stride);
    hd.rowscale.assign(W.rows, 0.0f);
    advise_huge(hd.bits.data(), hd.bits.size());

    const ggml_type_traits * tt = ggml_get_type_traits(W.type);
    #pragma omp parallel
    {
        std::vector<float> w(W.cols);
        #pragma omp for schedule(static)
        for (int blk = 0; blk < W.rows / 64; ++blk) {
            uint8_t * dst_blk = hd.bits.data() + (size_t) blk * blk_stride;
            memset(dst_blk, 0, blk_stride);
            for (int r = 0; r < 64; ++r) {
                const int v = blk * 64 + r;
                tt->to_float(W.data + (size_t) v * W.row_bytes, w.data(), W.cols);
                fwht_blocks(w.data(), W.cols, block);
                if (bpw == 1) {
                    double sum = 0.0;
                    for (int q = 0; q < hd.nq; ++q) {
                        uint8_t byte = 0;
                        for (int t = 0; t < 8; ++t) {
                            const float x = w[q * 8 + t];
                            sum += std::fabs(x);
                            if (x >= 0.0f) byte |= (uint8_t) (1u << t);
                        }
                        dst_blk[(size_t) q * 64 + r] = byte;
                    }
                    hd.rowscale[v] = (float) (sum / W.cols);
                } else {
                    double sq = 0.0;
                    for (int i = 0; i < W.cols; ++i) sq += (double) w[i] * (double) w[i];
                    const float thr = 0.9957f * (float) std::sqrt(sq / W.cols);
                    double num = 0.0, den = 0.0;
                    for (int q = 0; q < hd.nq; ++q) {
                        uint8_t byte0 = 0, byte1 = 0;
                        for (int t = 0; t < 8; ++t) {
                            const float x = w[q * 8 + t];
                            const int b0 = (x >= 0.0f) ? 1 : 0;
                            const int hi = (std::fabs(x) >= thr) ? 1 : 0;
                            const int b1 = b0 ? hi : (1 - hi);
                            const int qi = 4 * b0 + 2 * b1 - 3;  // {-3, -1, +1, +3}
                            num += (double) x * (double) qi;
                            den += (double) qi * (double) qi;
                            if (b0) byte0 |= (uint8_t) (1u << t);
                            if (b1) byte1 |= (uint8_t) (1u << t);
                        }
                        dst_blk[(size_t) q * 128 + r] = byte0;
                        dst_blk[(size_t) q * 128 + 64 + r] = byte1;
                    }
                    hd.rowscale[v] = (float) (num / std::max(1e-12, den));
                }
            }
        }
    }
    hd.on = true;
}

static void head_block64(const uint8_t * bits, const uint8_t * tabs, int nq, int bpw, int32_t * M0, int32_t * M1) {
    for (int r = 0; r < 64; ++r) { M0[r] = 0; if (bpw == 2) M1[r] = 0; }
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (int q0 = 0; q0 < nq; q0 += 64) {
        const int q1 = std::min(nq, q0 + 64);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
        if (bpw == 1) {
            for (int q = q0; q < q1; ++q) {
                const __m512i x = _mm512_loadu_si512((const void *) (bits + (size_t) q * 64));
                const __m512i t0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (tabs + (size_t) (2 * q) * 16)));
                const __m512i t1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (tabs + (size_t) (2 * q + 1) * 16)));
                const __m512i r0 = _mm512_shuffle_epi8(t0, _mm512_and_si512(x, m4));
                const __m512i r1 = _mm512_shuffle_epi8(t1, _mm512_and_si512(_mm512_srli_epi16(x, 4), m4));
                a0 = _mm512_add_epi16(a0, r0);
                a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r0, 8));
                a0 = _mm512_add_epi16(a0, r1);
                a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r1, 8));
            }
        } else {
            for (int q = q0; q < q1; ++q) {
                const __m512i t0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (tabs + (size_t) (2 * q) * 16)));
                const __m512i t1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (tabs + (size_t) (2 * q + 1) * 16)));
                const __m512i x0 = _mm512_loadu_si512((const void *) (bits + (size_t) q * 128));
                const __m512i r0 = _mm512_shuffle_epi8(t0, _mm512_and_si512(x0, m4));
                const __m512i r1 = _mm512_shuffle_epi8(t1, _mm512_and_si512(_mm512_srli_epi16(x0, 4), m4));
                a0 = _mm512_add_epi16(a0, r0);
                a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r0, 8));
                a0 = _mm512_add_epi16(a0, r1);
                a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r1, 8));

                const __m512i x1 = _mm512_loadu_si512((const void *) (bits + (size_t) q * 128 + 64));
                const __m512i u0 = _mm512_shuffle_epi8(t0, _mm512_and_si512(x1, m4));
                const __m512i u1 = _mm512_shuffle_epi8(t1, _mm512_and_si512(_mm512_srli_epi16(x1, 4), m4));
                b0 = _mm512_add_epi16(b0, u0);
                b1 = _mm512_add_epi16(b1, _mm512_srli_epi16(u0, 8));
                b0 = _mm512_add_epi16(b0, u1);
                b1 = _mm512_add_epi16(b1, _mm512_srli_epi16(u1, 8));
            }
        }
        uint16_t e[32], o[32];
        _mm512_storeu_si512((void *) e, _mm512_sub_epi16(a0, _mm512_slli_epi16(a1, 8)));
        _mm512_storeu_si512((void *) o, a1);
        for (int t = 0; t < 32; ++t) { M0[2 * t] += e[t]; M0[2 * t + 1] += o[t]; }
        if (bpw == 2) {
            _mm512_storeu_si512((void *) e, _mm512_sub_epi16(b0, _mm512_slli_epi16(b1, 8)));
            _mm512_storeu_si512((void *) o, b1);
            for (int t = 0; t < 32; ++t) { M1[2 * t] += e[t]; M1[2 * t + 1] += o[t]; }
        }
    }
#else
    for (int q = 0; q < nq; ++q) {
        const uint8_t * t0 = tabs + (size_t) (2 * q) * 16;
        const uint8_t * t1 = tabs + (size_t) (2 * q + 1) * 16;
        const uint8_t * p0 = bits + (size_t) q * (size_t) (64 * bpw);
        for (int r = 0; r < 64; ++r) M0[r] += (int32_t) t0[p0[r] & 0xF] + (int32_t) t1[p0[r] >> 4];
        if (bpw == 2) {
            const uint8_t * p1 = p0 + 64;
            for (int r = 0; r < 64; ++r) M1[r] += (int32_t) t0[p1[r] & 0xF] + (int32_t) t1[p1[r] >> 4];
        }
    }
#endif
}

static void head_block64_ref(const uint8_t * bits, const int8_t * hq, int nq, int bpw, int32_t * M0, int32_t * M1) {
    for (int r = 0; r < 64; ++r) {
        int32_t s0 = 0, s1 = 0;
        for (int q = 0; q < nq; ++q) {
            const uint8_t b0 = bits[(size_t) q * (size_t) (64 * bpw) + r];
            for (int t = 0; t < 8; ++t) if (b0 & (1u << t)) s0 += hq[q * 8 + t];
            if (bpw == 2) {
                const uint8_t b1 = bits[(size_t) q * 128 + 64 + r];
                for (int t = 0; t < 8; ++t) if (b1 & (1u << t)) s1 += hq[q * 8 + t];
            }
        }
        M0[r] = s0;
        if (bpw == 2) M1[r] = s1;
    }
}

// ---------------------------------------------------------------------------------------------
// Runtime State + Timers + AVX-512 Helpers
// ---------------------------------------------------------------------------------------------
enum Phase { PH_EMB = 0, PH_PROJ, PH_ATTN, PH_UP, PH_DOWN, PH_HEAD, PH_OTHER, PH_N };
static const char * PH_NAMES[PH_N] = {"emb", "proj", "attn", "ffn_up", "ffn_down", "head", "other"};

struct alignas(64) TLTime { unsigned long long t[16]; };
enum { TT_UP1 = 0, TT_UP2, TT_DNK, TT_HD1, TT_HD2, TT_PROJ, TT_UPD, TT_DND, TT_HDD, TT_ATT, TT_N };
static const char * TT_NAMES[TT_N] = {"busy_up1", "busy_up2", "busy_down", "busy_head1", "busy_head2",
                                      "busy_proj", "busy_up_dense", "busy_down_dense", "busy_head_dense", "busy_attn"};

struct State {
    int max_t = 0;
    std::vector<float> x, xn, q, k, v, z, o, u, act, y, logits;
    std::vector<float> kc, vc;
    std::vector<uint8_t> qb_d, qb_ff, qb_hq;
    std::vector<int> live;
    std::vector<float> act_live;
    int n_live = 0;
    std::vector<long long> tl_live, tl_pass, tl_cand;
    std::vector<TLTime> tt;
    long long n_tok = 0;

    int amode = 0;  // 0=off, 1=abort, 2=calibrate
    float abort_p = 0.0f;
    std::vector<int8_t> aq;
    std::vector<uint8_t> atabs;
    std::vector<int> aX;
    std::vector<float> adg;
    std::vector<double> cal_e2;

    std::vector<float> scores, cosv, sinv;
    double ph[PH_N] = {0};
    double t_mark = 0.0;

    int head_mode = 0;  // 0=dense, 1=two-pass, 2=calibrate
    std::vector<float> hr, coarse, scratch;
    std::vector<int8_t> hq;
    std::vector<uint8_t> tabs;
    float h_delta = 1.0f, h_thr = 0.0f;
    int h_sum = 0;
    double cal[5] = {0, 0, 0, 0, 0};
    long long cand_n = 0;
};

static HeadH g_head;
static std::vector<UpPlane64> g_up;

static void reset_stats(State & st) {
    for (int p = 0; p < PH_N; ++p) st.ph[p] = 0.0;
    std::fill(st.tl_live.begin(), st.tl_live.end(), 0LL);
    std::fill(st.tl_pass.begin(), st.tl_pass.end(), 0LL);
    std::fill(st.tl_cand.begin(), st.tl_cand.end(), 0LL);
    for (auto & x : st.tt) memset(x.t, 0, sizeof(x.t));
    st.n_tok = 0;
    st.cand_n = 0;
}

static double tl_sum(const std::vector<long long> & v) {
    long long t = 0;
    for (size_t i = 0; i < v.size(); i += 8) t += v[i];
    return (double) t;
}

static inline void mark(State & st, int phase) {
    #pragma omp master
    {
        const double now = omp_get_wtime();
        st.ph[phase] += now - st.t_mark;
        st.t_mark = now;
    }
}

static inline void add_and_layernorm(float * x, const float * addv, const float * w, const float * b, float eps, int n, float * y) {
#if defined(__AVX512F__)
    __m512 s = _mm512_setzero_ps();
    if (addv) {
        for (int i = 0; i < n; i += 16) {
            __m512 v = _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(addv + i));
            _mm512_storeu_ps(x + i, v);
            s = _mm512_add_ps(s, v);
        }
    } else {
        for (int i = 0; i < n; i += 16) s = _mm512_add_ps(s, _mm512_loadu_ps(x + i));
    }
    const float fm = _mm512_reduce_add_ps(s) / (float) n;
    const __m512 vm = _mm512_set1_ps(fm);
    __m512 vvar = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        __m512 c = _mm512_sub_ps(_mm512_loadu_ps(x + i), vm);
        vvar = _mm512_fmadd_ps(c, c, vvar);
    }
    const float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(vvar) / (float) n + eps);
    const __m512 vinv = _mm512_set1_ps(inv);
    for (int i = 0; i < n; i += 16) {
        __m512 c = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm), vinv);
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(c, _mm512_loadu_ps(w + i), _mm512_loadu_ps(b + i)));
    }
#else
    if (addv) for (int i = 0; i < n; ++i) x[i] += addv[i];
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) { double c = x[i] - mean; var += c * c; }
    var /= n;
    const float inv = 1.0f / std::sqrt((float) var + eps);
    const float fm = (float) mean;
    for (int i = 0; i < n; ++i) y[i] = (x[i] - fm) * inv * w[i] + b[i];
#endif
}

template <class F>
static inline void par_for(int n, int fine, F && body) {
    if (g_dyn) {
        const int ch = std::max(1, fine);
        #pragma omp for schedule(dynamic, ch)
        for (int i = 0; i < n; ++i) body(i);
    } else {
        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) body(i);
    }
}

// Block-parallel Q8_K quantization (256-elem independent blocks!)
static inline void quantize_q8k_parallel(const QMat & W, const float * src, uint8_t * dst, int n) {
    const int nblk = n / 256;
    const size_t bsz = W.q8_blk_bytes;
    #pragma omp for schedule(static)
    for (int b = 0; b < nblk; ++b) {
        W.tv->from_float(src + b * 256, dst + (size_t) b * bsz, 256);
    }
}

static inline void matvec_q(State & st, const QMat & W, const uint8_t * qbuf, float * y, int slot) {
    const int nt = omp_get_num_threads();
    const int ch = g_dyn ? std::max(16, W.rows / (nt * 8)) : (W.rows + nt - 1) / nt;
    const int nch = (W.rows + ch - 1) / ch;
    par_for(nch, 1, [&](int c) {
        const unsigned long long b0 = __rdtsc();
        const int i0 = c * ch, i1 = std::min(W.rows, i0 + ch);
        for (int i = i0; i < i1; ++i) {
            float sv = 0.0f;
            W.tr->vec_dot(W.cols, &sv, 0, W.data + (size_t) i * W.row_bytes, 0, qbuf, 0, 1);
            y[i] = sv;
        }
        st.tt[omp_get_thread_num()].t[slot] += __rdtsc() - b0;
    });
}

// ---------------------------------------------------------------------------------------------
// Forward pass for 1 token (called INSIDE #pragma omp parallel!)
// ---------------------------------------------------------------------------------------------
static void forward_token(const Model & M, State & st, int token, int pos, bool skipdown, bool need_logits) {
    const Arch & a = M.a;
    const int d = a.d, hd = a.hd, g = a.heads / a.kv, kvd = a.kv * a.hd;
    const float scale = 1.0f / std::sqrt((float) hd);

    #pragma omp master
    { st.t_mark = omp_get_wtime(); }
    #pragma omp single
    {
        const ggml_type_traits * tt = ggml_get_type_traits(M.emb.type);
        tt->to_float(M.emb.data + (size_t) token * M.emb.row_bytes, st.x.data(), d);
        const int half = a.rot / 2;
        for (int i = 0; i < half; ++i) {
            const float ang = (float) pos * std::pow(a.theta, -2.0f * (float) i / (float) a.rot);
            st.cosv[i] = std::cos(ang);
            st.sinv[i] = std::sin(ang);
        }
    }
    mark(st, PH_EMB);

    for (int l = 0; l < a.L; ++l) {
        const Layer & ly = M.layers[l];
        float * kc = st.kc.data() + ((size_t) l * st.max_t + pos) * kvd;
        float * vc = st.vc.data() + ((size_t) l * st.max_t + pos) * kvd;

        #pragma omp single
        { add_and_layernorm(st.x.data(), nullptr, ly.ln1w, ly.ln1b, a.eps, d, st.xn.data()); }
        quantize_q8k_parallel(ly.wq, st.xn.data(), st.qb_d.data(), d);
        mark(st, PH_OTHER);

        // Single fused parallel loop for Q, K, V projections (1 barrier instead of 3!)
        {
            const int nq = ly.wq.rows, nk = ly.wk.rows, nv = ly.wv.rows, tot = nq + nk + nv;
            const int nt = omp_get_num_threads();
            const int ch = g_dyn ? std::max(16, tot / (nt * 8)) : (tot + nt - 1) / nt;
            par_for((tot + ch - 1) / ch, 1, [&](int c) {
                const unsigned long long b0 = __rdtsc();
                const int i1 = std::min(tot, (c + 1) * ch);
                for (int i = c * ch; i < i1; ++i) {
                    const QMat & W = i < nq ? ly.wq : (i < nq + nk ? ly.wk : ly.wv);
                    const int r = i < nq ? i : (i < nq + nk ? i - nq : i - nq - nk);
                    float * y = i < nq ? st.q.data() : (i < nq + nk ? kc : vc);
                    float sv = 0.0f;
                    W.tr->vec_dot(W.cols, &sv, 0, W.data + (size_t) r * W.row_bytes, 0, st.qb_d.data(), 0, 1);
                    y[r] = sv;
                }
                st.tt[omp_get_thread_num()].t[TT_PROJ] += __rdtsc() - b0;
            });
        }
        mark(st, PH_PROJ);

        // Parallel RoPE over all Q+K heads!
        {
            const int half = a.rot / 2;
            #pragma omp for schedule(static)
            for (int hh = 0; hh < a.heads + a.kv; ++hh) {
                float * vec = hh < a.heads ? st.q.data() + (size_t) hh * hd : kc + (size_t) (hh - a.heads) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x1 = vec[i], x2 = vec[i + half];
                    vec[i] = x1 * st.cosv[i] - x2 * st.sinv[i];
                    vec[i + half] = x2 * st.cosv[i] + x1 * st.sinv[i];
                }
            }
        }

        // Static-per-head AVX-512 attention (preserves per-head KV cache locality!)
        #pragma omp for schedule(static)
        for (int hh = 0; hh < a.heads; ++hh) {
            const unsigned long long b0 = __rdtsc();
            const float * qh = st.q.data() + (size_t) hh * hd;
            const int kh = hh / g;
            float * sc = st.scores.data() + (size_t) hh * st.max_t;
            const float * kbase = st.kc.data() + (size_t) l * st.max_t * kvd + (size_t) kh * hd;
            const float * vbase = st.vc.data() + (size_t) l * st.max_t * kvd + (size_t) kh * hd;
            float mx = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float * kk = kbase + (size_t) t * kvd;
#if defined(__AVX512F__)
                __m512 acc = _mm512_setzero_ps();
                for (int i = 0; i < hd; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(qh + i), _mm512_loadu_ps(kk + i), acc);
                const float s = _mm512_reduce_add_ps(acc) * scale;
#else
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < hd; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kk + i), acc);
                float tmp[8]; _mm256_storeu_ps(tmp, acc);
                const float s = (tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7]) * scale;
#endif
                sc[t] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
            float * zh = st.z.data() + (size_t) hh * hd;
            memset(zh, 0, sizeof(float) * hd);
            const float inv = 1.0f / sum;
            for (int t = 0; t <= pos; ++t) {
                const float p = sc[t] * inv;
                const float * vv = vbase + (size_t) t * kvd;
#if defined(__AVX512F__)
                const __m512 vp = _mm512_set1_ps(p);
                for (int i = 0; i < hd; i += 16) _mm512_storeu_ps(zh + i, _mm512_fmadd_ps(vp, _mm512_loadu_ps(vv + i), _mm512_loadu_ps(zh + i)));
#else
                const __m256 vp = _mm256_set1_ps(p);
                for (int i = 0; i < hd; i += 8) _mm256_storeu_ps(zh + i, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vv + i), _mm256_loadu_ps(zh + i)));
#endif
            }
            st.tt[omp_get_thread_num()].t[TT_ATT] += __rdtsc() - b0;
        }
        mark(st, PH_ATTN);

        // Dense W_o with parallel Q8_K quantization (keeping W_o dense AVX-512 VNNI on DDR5!)
        quantize_q8k_parallel(ly.wo, st.z.data(), st.qb_hq.data(), a.heads * hd);
        matvec_q(st, ly.wo, st.qb_hq.data(), st.o.data(), TT_PROJ);
        mark(st, PH_PROJ);

        // Fused x += o + LayerNorm2 (AVX-512), then parallel Q8_K quant + parallel lut_prep_groups!
        #pragma omp single
        { add_and_layernorm(st.x.data(), st.o.data(), ly.ln2w, ly.ln2b, a.eps, d, st.xn.data()); }
        quantize_q8k_parallel(ly.up, st.xn.data(), st.qb_d.data(), d);
        if (st.amode != 0) {
            const int ng = d / 32;
            #pragma omp for schedule(static)
            for (int g2 = 0; g2 < ng; ++g2) {
                lut_prep_one_group(st.xn.data(), g2, st.aq.data(), st.atabs.data(), st.aX.data(), st.adg.data());
            }
        }
        mark(st, PH_OTHER);

        // FFN W_up: dense OR 64-row AVX-512 early-abort + native ggml VNNI pass-2!
        if (st.amode == 0) {
            matvec_q(st, ly.up, st.qb_d.data(), st.u.data(), TT_UPD);
        } else {
            const UpPlane64 & up = g_up[l];
            const float pth = st.abort_p;
            const bool cal = (st.amode == 2);
            const int nblk64 = a.ff / 64;
            par_for(nblk64, 2, [&](int R) {
                const int th = omp_get_thread_num();
                const unsigned long long c0 = __rdtsc();
                float g1[64];
                up_plane_block64(up, up.data.data() + (size_t) R * up.rec, st.atabs.data(), st.aX.data(), st.adg.data(), g1);
                int sv[64], nsv = 0;
                for (int r = 0; r < 64; ++r) {
                    const int j = R * 64 + r;
                    if (cal || g1[slot64(r)] >= -pth * up.err[j]) sv[nsv++] = j;
                    else st.u[j] = -1.0f;
                }
                for (int w = 0; w < std::min(nsv, g_pf_ahead); ++w) {
                    pf_rec(ly.up.data + (size_t) sv[w] * ly.up.row_bytes, ly.up.row_bytes);
                }
                const unsigned long long c1 = __rdtsc();
                for (int i = 0; i < nsv; ++i) {
                    const int j = sv[i];
                    if (i + g_pf_ahead < nsv) pf_rec(ly.up.data + (size_t) sv[i + g_pf_ahead] * ly.up.row_bytes, ly.up.row_bytes);
                    float sv_val = 0.0f;
                    ly.up.tr->vec_dot(d, &sv_val, 0, ly.up.data + (size_t) j * ly.up.row_bytes, 0, st.qb_d.data(), 0, 1);
                    st.u[j] = sv_val;
                    if (cal) {
                        const double e = (double) sv_val - (double) g1[slot64(j % 64)];
                        st.cal_e2[(size_t) l * a.ff + j] += e * e;
                    }
                }
                const unsigned long long c2 = __rdtsc();
                st.tt[th].t[TT_UP1] += c1 - c0;
                st.tt[th].t[TT_UP2] += c2 - c1;
                st.tl_pass[(size_t) th * 8] += nsv;
            });
        }
        mark(st, PH_UP);

        // FFN W_down: parallel ReLU^2 + Q8_K (dense) OR Output-Tiled TILE_D=128 AVX-512 (skipdown, ZERO reduction!)
        if (!skipdown) {
            const int nblk_ff = a.ff / 256;
            const size_t bsz = ly.down.q8_blk_bytes;
            #pragma omp for schedule(static)
            for (int b = 0; b < nblk_ff; ++b) {
                float * dst_a = st.act.data() + b * 256;
                const float * src_u = st.u.data() + b * 256;
#if defined(__AVX512F__)
                const __m512 z0 = _mm512_setzero_ps();
                for (int k = 0; k < 256; k += 16) {
                    __m512 r = _mm512_max_ps(z0, _mm512_loadu_ps(src_u + k));
                    _mm512_storeu_ps(dst_a + k, _mm512_mul_ps(r, r));
                }
#else
                for (int k = 0; k < 256; ++k) { float r = src_u[k] > 0.0f ? src_u[k] : 0.0f; dst_a[k] = r * r; }
#endif
                ly.down.tv->from_float(dst_a, st.qb_ff.data() + (size_t) b * bsz, 256);
            }
            matvec_q(st, ly.down, st.qb_ff.data(), st.y.data(), TT_DND);
            #pragma omp for schedule(static)
            for (int b = 0; b < d / 64; ++b) {
                for (int i = b * 64; i < b * 64 + 64; ++i) st.x[i] += st.y[i];
            }
        } else {
            // Fast compact live list scan (<1 us for ff=9216!)
            #pragma omp single
            {
                int n = 0;
                const float * up_v = st.u.data();
                int * lv = st.live.data();
                float * alv = st.act_live.data();
                for (int j = 0; j < a.ff; ++j) {
                    const float r = up_v[j];
                    if (r > 0.0f) {
                        lv[n] = j;
                        alv[n] = r * r;
                        ++n;
                    }
                }
                st.n_live = n;
                st.tl_live[0] += n;
            }
            // Output-tiled AVX-512 W_down: each tile writes directly into st.x[t*128 .. +127]! ZERO reduction!
            const int ntiles = ly.dt.ntiles;
            const int nl = st.n_live;
            par_for(ntiles, 1, [&](int t) {
                const unsigned long long b0 = __rdtsc();
                down_tiled_tile(ly.dt, t, st.live.data(), st.act_live.data(), nl, st.x.data() + (size_t) t * TILE_D);
                st.tt[omp_get_thread_num()].t[TT_DNK] += __rdtsc() - b0;
            });
        }
        mark(st, PH_DOWN);
    }

    if (need_logits) {
        const HeadH & hd_ref = g_head;
        const int hm = st.head_mode;

        #pragma omp single
        { add_and_layernorm(st.x.data(), nullptr, M.lnfw, M.lnfb, a.eps, d, st.xn.data()); }
        quantize_q8k_parallel(M.out, st.xn.data(), st.qb_d.data(), d);

        if (hm != 0) {
            const int nb_fwht = d / hd_ref.block;
            #pragma omp for schedule(static)
            for (int bi = 0; bi < nb_fwht; ++bi) {
                float * dst = st.hr.data() + bi * hd_ref.block;
                memcpy(dst, st.xn.data() + bi * hd_ref.block, sizeof(float) * hd_ref.block);
                fwht_one_block(dst, hd_ref.block);
            }
            #pragma omp single
            {
                float mx = 1e-20f;
                for (int i = 0; i < d; ++i) mx = std::max(mx, std::fabs(st.hr[i]));
                st.h_delta = mx / 31.0f;
                const float inv = 1.0f / st.h_delta;
                int hs = 0;
                for (int i = 0; i < d; ++i) {
                    int qv = (int) std::lround(st.hr[i] * inv);
                    qv = std::max(-31, std::min(31, qv));
                    st.hq[i] = (int8_t) qv;
                    hs += qv;
                }
                st.h_sum = hs;
            }
            #pragma omp for schedule(static)
            for (int p = 0; p < d / 4; ++p) {
                uint8_t * tb = st.tabs.data() + (size_t) p * 16;
                const int8_t * q = st.hq.data() + p * 4;
                int t[16];
                t[0] = 124; t[1] = 124 + q[0]; t[2] = 124 + q[1]; t[3] = t[1] + q[1];
                for (int n = 0; n < 4; ++n) t[4 + n] = t[n] + q[2];
                for (int n = 0; n < 8; ++n) t[8 + n] = t[n] + q[3];
                for (int n = 0; n < 16; ++n) tb[n] = (uint8_t) t[n];
            }
        }

        if (hm != 1) matvec_q(st, M.out, st.qb_d.data(), st.logits.data(), TT_HDD);

        if (hm != 0) {
            const int bias = 124 * 2 * hd_ref.nq;
            const int bpw = hd_ref.bpw;
            const size_t blk_stride = (size_t) hd_ref.nq * (size_t) (64 * bpw);
            par_for(hd_ref.V / 64, 16, [&](int blk) {
                const unsigned long long c0 = __rdtsc();
                int32_t M0[64], M1[64];
                head_block64(hd_ref.bits.data() + (size_t) blk * blk_stride, st.tabs.data(), hd_ref.nq, bpw, M0, M1);
                for (int r = 0; r < 64; ++r) {
                    const int v = blk * 64 + r;
                    const int32_t dot = (bpw == 1)
                        ? (2 * (M0[r] - bias) - st.h_sum)
                        : (4 * (M0[r] - bias) + 2 * (M1[r] - bias) - 3 * st.h_sum);
                    const float cz = hd_ref.rowscale[v] * st.h_delta * (float) dot;
                    if (hm == 1) st.logits[v] = hd_ref.c * cz + hd_ref.b;
                    else st.coarse[v] = cz;
                }
                st.tt[omp_get_thread_num()].t[TT_HD1] += __rdtsc() - c0;
            });
        }

        if (hm == 2) {
            #pragma omp single
            {
                double s1 = 0, sz = 0, s11 = 0, s1z = 0;
                for (int v = 0; v < hd_ref.V; ++v) {
                    const double z1 = st.coarse[v], z = st.logits[v];
                    s1 += z1; sz += z; s11 += z1 * z1; s1z += z1 * z;
                }
                st.cal[0] += s1; st.cal[1] += sz; st.cal[2] += s11; st.cal[3] += s1z; st.cal[4] += hd_ref.V;
            }
        }

        if (hm == 1) {
            #pragma omp single
            {
                int ns = 0;
                for (int v = 7; v < hd_ref.V; v += 16) st.scratch[ns++] = st.logits[v];
                const int ks = std::max(1, std::min(ns, hd_ref.k / 16));
                std::nth_element(st.scratch.begin(), st.scratch.begin() + (ks - 1), st.scratch.begin() + ns, [](float x, float y) { return x > y; });
                st.h_thr = st.scratch[ks - 1];
                st.cand_n += 1;
            }
            const int nch = (hd_ref.V + 255) / 256;
            par_for(nch, 8, [&](int ch) {
                const unsigned long long c0 = __rdtsc();
                int cl[256], n = 0;
                const int v1 = std::min(hd_ref.V, ch * 256 + 256);
                for (int v = ch * 256; v < v1; ++v) {
                    if (st.logits[v] >= st.h_thr) cl[n++] = v;
                }
                for (int w = 0; w < std::min(n, g_pf_ahead); ++w) pf_rec(M.out.data + (size_t) cl[w] * M.out.row_bytes, M.out.row_bytes);
                for (int i = 0; i < n; ++i) {
                    if (i + g_pf_ahead < n) pf_rec(M.out.data + (size_t) cl[i + g_pf_ahead] * M.out.row_bytes, M.out.row_bytes);
                    float sv = 0.0f;
                    M.out.tr->vec_dot(M.out.cols, &sv, 0, M.out.data + (size_t) cl[i] * M.out.row_bytes, 0, st.qb_d.data(), 0, 1);
                    st.logits[cl[i]] = sv;
                }
                const int th = omp_get_thread_num();
                st.tl_cand[(size_t) th * 8] += n;
                st.tt[th].t[TT_HD2] += __rdtsc() - c0;
            });
        }
        mark(st, PH_HEAD);
    }
}

static void run_token(const Model & M, State & st, int token, int pos, bool skipdown, bool need_logits) {
    st.n_tok += 1;
    #pragma omp parallel
    { forward_token(M, st, token, pos, skipdown, need_logits); }
}

static std::vector<std::vector<int32_t>> read_tokens(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    int32_t n_seq = 0;
    if (fread(&n_seq, 4, 1, f) != 1) die("read tokens");
    std::vector<std::vector<int32_t>> seqs;
    for (int s = 0; s < n_seq; ++s) {
        int32_t len = 0;
        if (fread(&len, 4, 1, f) != 1) die("read tokens");
        std::vector<int32_t> v(len);
        if (fread(v.data(), 4, len, f) != (size_t) len) die("read tokens");
        seqs.push_back(v);
    }
    fclose(f);
    return seqs;
}

static const char * arg(int argc, char ** argv, const char * key, const char * def) {
    for (int i = 1; i + 1 < argc; ++i) if (strcmp(argv[i], key) == 0) return argv[i + 1];
    return def;
}

int main(int argc, char ** argv) {
    Model M;
    Arch & a = M.a;
    const std::string path = arg(argc, argv, "--gguf", "");
    const std::string tok_path = arg(argc, argv, "--tokens", "");
    const std::string mode = arg(argc, argv, "--mode", "dense");
    const std::string task = arg(argc, argv, "--task", "check");
    const int threads = atoi(arg(argc, argv, "--threads", "1"));
    const int n_gen = atoi(arg(argc, argv, "--n-gen", "64"));
    const int n_prompt = atoi(arg(argc, argv, "--n-prompt", "64"));
    const std::string head = arg(argc, argv, "--head", "dense");  // dense | two1 | two2
    const std::string cal_path = arg(argc, argv, "--cal-tokens", "");
    const int cal_n = atoi(arg(argc, argv, "--cal-n", "128"));
    const int had_block = atoi(arg(argc, argv, "--had-block", "512"));
    const double cand_frac = atof(arg(argc, argv, "--cand-frac", "0.02"));
    a.L = atoi(arg(argc, argv, "--layers", "0"));
    a.d = atoi(arg(argc, argv, "--d", "0"));
    a.heads = atoi(arg(argc, argv, "--heads", "0"));
    a.kv = atoi(arg(argc, argv, "--kv", "0"));
    a.hd = atoi(arg(argc, argv, "--hd", "0"));
    a.ff = atoi(arg(argc, argv, "--ff", "0"));
    a.vocab = atoi(arg(argc, argv, "--vocab", "0"));
    a.rot = atoi(arg(argc, argv, "--rot", "0"));
    a.theta = (float) atof(arg(argc, argv, "--theta", "10000"));
    a.eps = (float) atof(arg(argc, argv, "--eps", "1e-5"));
    const float abort_p = (float) atof(arg(argc, argv, "--abort", "0"));
    const std::string abort_cal = arg(argc, argv, "--abort-cal-tokens", "");
    const int abort_cal_n = atoi(arg(argc, argv, "--abort-cal-n", "1024"));
    const std::string abort_save = arg(argc, argv, "--abort-save", "");
    const std::string abort_load = arg(argc, argv, "--abort-load", "");
    const float head_c = (float) atof(arg(argc, argv, "--head-c", "0"));
    const float head_b = (float) atof(arg(argc, argv, "--head-b", "0"));
    g_pf = atoi(arg(argc, argv, "--pf", "4"));
    g_pf_ahead = std::max(1, atoi(arg(argc, argv, "--pf-ahead", "2")));
    const std::string sched = arg(argc, argv, "--sched", "static");
    g_dyn = (sched == "dynamic") ? 1 : 0;

    const bool skipdown = (mode != "dense");
    {
        const double w0 = omp_get_wtime();
        const unsigned long long c0 = __rdtsc();
        while (omp_get_wtime() - w0 < 0.05) {}
        g_tsc_ms = 1000.0 * (omp_get_wtime() - w0) / (double) (__rdtsc() - c0);
    }
    omp_set_num_threads(threads);
    ggml_cpu_init();

    const double t_load0 = omp_get_wtime();
    gguf_init_params gp;
    gp.no_alloc = false;
    gp.ctx = &M.ctx;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !M.ctx) die("cannot open gguf " + path);
    M.emb = qmat(M.ctx, "token_embd.weight", a.vocab, a.d);
    M.out = qmat(M.ctx, "output.weight", a.vocab, a.d);
    M.lnfw = fvec(M.ctx, "output_norm.weight", a.d);
    M.lnfb = fvec(M.ctx, "output_norm.bias", a.d);
    M.layers.resize(a.L);
    double dt_worst = 0.0;
    for (int l = 0; l < a.L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer & ly = M.layers[l];
        ly.ln1w = fvec(M.ctx, p + "attn_norm.weight", a.d);
        ly.ln1b = fvec(M.ctx, p + "attn_norm.bias", a.d);
        ly.ln2w = fvec(M.ctx, p + "ffn_norm.weight", a.d);
        ly.ln2b = fvec(M.ctx, p + "ffn_norm.bias", a.d);
        ly.wq = qmat(M.ctx, p + "attn_q.weight", a.heads * a.hd, a.d);
        ly.wk = qmat(M.ctx, p + "attn_k.weight", a.kv * a.hd, a.d);
        ly.wv = qmat(M.ctx, p + "attn_v.weight", a.kv * a.hd, a.d);
        ly.wo = qmat(M.ctx, p + "attn_output.weight", a.d, a.heads * a.hd);
        ly.up = qmat(M.ctx, p + "ffn_up.weight", a.ff, a.d);
        ly.down = qmat(M.ctx, p + "ffn_down.weight", a.d, a.ff);
        if (skipdown) {
            build_down_tiled(ly.down, ly.dt);
            dt_worst = std::max(dt_worst, check_down_tiled(ly.down, ly.dt));
        }
    }
    if (skipdown && dt_worst > 1e-4) die("DownTiled selfcheck failed!");

    // Self-check block-parallel Q8_K quantization == full-row from_float!
    {
        std::vector<float> tx(a.d);
        for (int i = 0; i < a.d; ++i) tx[i] = std::sin(0.13f * (float) i);
        std::vector<uint8_t> qa(ggml_row_size(GGML_TYPE_Q8_K, a.d)), qb(qa.size());
        M.layers[0].wq.tv->from_float(tx.data(), qa.data(), a.d);
        #pragma omp parallel
        { quantize_q8k_parallel(M.layers[0].wq, tx.data(), qb.data(), a.d); }
        if (memcmp(qa.data(), qb.data(), qa.size()) != 0) die("parallel Q8_K mismatch!");
    }

    int isa_avx512 = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    isa_avx512 = 1;
#endif
    printf("ENGINE load_s=%.1f mode=%s head=%s threads=%d avx512=%d sched=%s dt_selfcheck=%.3g\n",
           omp_get_wtime() - t_load0, mode.c_str(), head.c_str(), threads, isa_avx512, sched.c_str(), dt_worst);

    if (head == "two1" || head == "two2") {
        const int bpw = (head == "two2") ? 2 : 1;
        const double th0 = omp_get_wtime();
        build_head(M.out, g_head, had_block, cand_frac, bpw);
        printf("ENGINE head build_s=%.1f bpw=%d candidates=%d first_pass_mib=%.1f\n",
               omp_get_wtime() - th0, bpw, g_head.k, (double) (g_head.bits.size() + g_head.rowscale.size() * 4) / 1048576.0);
    } else if (head != "dense") {
        die("bad head " + head);
    }

    std::vector<std::vector<int32_t>> seqs = read_tokens(tok_path);
    int max_len = 0;
    for (auto & s : seqs) max_len = std::max(max_len, (int) s.size());
    std::vector<std::vector<int32_t>> cal_seqs, abort_seqs;
    if (g_head.on && head_c == 0.0f) {
        cal_seqs = read_tokens(cal_path);
        max_len = std::max(max_len, cal_n);
    }
    if (abort_p > 0.0f && abort_load.empty()) {
        abort_seqs = read_tokens(abort_cal);
        for (auto & s : abort_seqs) max_len = std::max(max_len, (int) s.size());
    }

    State st;
    st.max_t = std::max(max_len, n_prompt + n_gen) + 1;
    const int d = a.d, hq = a.heads * a.hd, kvd = a.kv * a.hd;
    st.x.resize(d); st.xn.resize(d); st.q.resize(hq); st.k.resize(kvd); st.v.resize(kvd);
    st.z.resize(hq); st.o.resize(d); st.u.resize(a.ff); st.act.resize(a.ff); st.y.resize(d); st.logits.resize(a.vocab);
    st.kc.assign((size_t) a.L * st.max_t * kvd, 0.0f);
    st.vc.assign((size_t) a.L * st.max_t * kvd, 0.0f);
    st.qb_d.resize(ggml_row_size(GGML_TYPE_Q8_K, d));
    st.qb_ff.resize(ggml_row_size(GGML_TYPE_Q8_K, a.ff));
    st.qb_hq.resize(ggml_row_size(GGML_TYPE_Q8_K, hq));
    st.live.resize(a.ff); st.act_live.resize(a.ff);
    st.scores.resize((size_t) a.heads * st.max_t);
    st.cosv.resize(a.rot / 2 + 1); st.sinv.resize(a.rot / 2 + 1);
    st.tl_live.assign((size_t) threads * 8, 0);
    st.tl_pass.assign((size_t) threads * 8, 0);
    st.tl_cand.assign((size_t) threads * 8, 0);
    st.tt.resize(threads);
    reset_stats(st);

    if (abort_p > 0.0f) {
        g_up.resize(a.L);
        const double ta0 = omp_get_wtime();
        for (int l = 0; l < a.L; ++l) build_up64(M.layers[l].up, g_up[l]);
        st.aq.resize(d);
        st.atabs.resize((size_t) (d / 4) * 16);
        st.aX.resize(d / 32);
        st.adg.resize(d / 32);
        st.cal_e2.assign((size_t) a.L * a.ff, 0.0);
        st.abort_p = abort_p;

        // Self-check 64-row AVX-512 up_plane_block64 vs exact scalar ref!
        std::vector<float> xr(d);
        uint32_t rng = 777u;
        for (int i = 0; i < d; ++i) {
            rng = rng * 1664525u + 1013904223u;
            xr[i] = ((float) ((rng >> 8) & 0xFFFF) / 32768.0f - 1.0f) * (i % 97 == 5 ? 20.0f : 1.0f);
        }
        for (int g2 = 0; g2 < d / 32; ++g2) lut_prep_one_group(xr.data(), g2, st.aq.data(), st.atabs.data(), st.aX.data(), st.adg.data());
        double worst = 0.0, scl = 1e-30;
        const int lays[2] = {0, a.L - 1};
        const int probes[2] = {0, a.ff / 64 - 1};
        for (int lp : lays) {
            for (int pi : probes) {
                float g1[64];
                up_plane_block64(g_up[lp], g_up[lp].data.data() + (size_t) pi * g_up[lp].rec, st.atabs.data(), st.aX.data(), st.adg.data(), g1);
                for (int r = 0; r < 64; ++r) {
                    const double ref = up_plane_row_ref(M.layers[lp].up, pi * 64 + r, st.aq.data(), st.adg.data());
                    worst = std::max(worst, std::fabs(ref - (double) g1[slot64(r)]));
                    scl = std::max(scl, std::fabs(ref));
                }
            }
        }
        printf("ENGINE abort64 build_s=%.1f selfcheck_rel=%.3g\n", omp_get_wtime() - ta0, worst / scl);
        if (worst / scl > 1e-3) die("UpPlane64 selfcheck failed!");

        if (!abort_load.empty()) {
            FILE * f = fopen(abort_load.c_str(), "rb");
            int32_t hdr[2] = {0, 0};
            if (!f || fread(hdr, 4, 2, f) != 2 || hdr[0] != a.L || hdr[1] != a.ff) die("bad abort file");
            for (int l = 0; l < a.L; ++l) if (fread(g_up[l].err.data(), 4, a.ff, f) != (size_t) a.ff) die("bad abort file");
            fclose(f);
        } else {
            st.amode = 2;
            int done = 0;
            for (size_t sq = 0; sq < abort_seqs.size() && done < abort_cal_n; ++sq) {
                for (int t = 0; t < (int) abort_seqs[sq].size() && done < abort_cal_n; ++t, ++done) run_token(M, st, abort_seqs[sq][t], t, skipdown, false);
            }
            for (int l = 0; l < a.L; ++l) {
                auto & e = g_up[l].err;
                float mx = 0.0f;
                for (int j = 0; j < a.ff; ++j) {
                    e[j] = std::max(1e-5f, (float) std::sqrt(st.cal_e2[(size_t) l * a.ff + j] / done));
                    mx = std::max(mx, e[j]);
                }
                const float sc = std::max(mx / 255.0f, 1e-6f);
                for (int j = 0; j < a.ff; ++j) e[j] = std::min(255.0f, std::nearbyint(e[j] / sc)) * sc;
            }
            if (!abort_save.empty()) {
                FILE * f = fopen(abort_save.c_str(), "wb");
                const int32_t hdr[2] = {a.L, a.ff};
                fwrite(hdr, 4, 2, f);
                for (int l = 0; l < a.L; ++l) fwrite(g_up[l].err.data(), 4, a.ff, f);
                fclose(f);
            }
        }
        st.amode = 1;
        reset_stats(st);
    }

    if (g_head.on) {
        st.hr.resize(d); st.hq.resize(d); st.tabs.resize((size_t) (d / 4) * 16);
        st.coarse.resize(a.vocab); st.scratch.resize(a.vocab);
        // Self-check 64-row AVX-512 head_block64 vs scalar ref!
        uint32_t rng = 12345u;
        for (int i = 0; i < d; ++i) { rng = rng * 1664525u + 1013904223u; st.hq[i] = (int8_t) ((int) ((rng >> 16) % 63u) - 31); }
        for (int p = 0; p < d / 4; ++p) {
            for (int n = 0; n < 16; ++n) {
                int sv = 124;
                for (int t = 0; t < 4; ++t) if (n & (1 << t)) sv += st.hq[p * 4 + t];
                st.tabs[(size_t) p * 16 + n] = (uint8_t) sv;
            }
        }
        const size_t blk_stride = (size_t) g_head.nq * (size_t) (64 * g_head.bpw);
        const int blks[2] = {0, g_head.V / 64 - 1};
        long long bad = 0;
        const int bias = 124 * 2 * g_head.nq;
        for (int bi : blks) {
            int32_t m0a[64], m1a[64], m0b[64], m1b[64];
            const uint8_t * bp = g_head.bits.data() + (size_t) bi * blk_stride;
            head_block64(bp, st.tabs.data(), g_head.nq, g_head.bpw, m0a, m1a);
            head_block64_ref(bp, st.hq.data(), g_head.nq, g_head.bpw, m0b, m1b);
            for (int r = 0; r < 64; ++r) {
                bad += (m0a[r] - bias != m0b[r]);
                if (g_head.bpw == 2) bad += (m1a[r] - bias != m1b[r]);
            }
        }
        if (bad != 0) die("Head64 selfcheck failed!");

        if (head_c != 0.0f) {
            g_head.c = head_c;
            g_head.b = head_b;
        } else {
            st.head_mode = 2;
            for (int t = 0; t < cal_n; ++t) run_token(M, st, cal_seqs[0][t], t, skipdown, true);
            const double n = st.cal[4], m1 = st.cal[0] / n, mz = st.cal[1] / n;
            g_head.c = (float) ((st.cal[3] / n - m1 * mz) / std::max(1e-12, st.cal[2] / n - m1 * m1));
            g_head.b = (float) (mz - g_head.c * m1);
        }
        st.head_mode = 1;
        reset_stats(st);
        printf("ENGINE head selfcheck=ok bpw=%d c=%.5f b=%.5f\n", g_head.bpw, g_head.c, g_head.b);
    }

    const std::string mode_tag = mode + "+" + head;
    if (task == "check") {
        double tot = 0.0;
        long long ntok = 0;
        const double t0 = omp_get_wtime();
        for (size_t s = 0; s < seqs.size(); ++s) {
            const auto & v = seqs[s];
            double nll = 0.0;
            for (int t = 0; t + 1 < (int) v.size(); ++t) {
                run_token(M, st, v[t], t, skipdown, true);
                double mx = -1e30;
                for (int i = 0; i < a.vocab; ++i) mx = std::max(mx, (double) st.logits[i]);
                double se = 0.0;
                for (int i = 0; i < a.vocab; ++i) se += std::exp((double) st.logits[i] - mx);
                nll -= (double) st.logits[v[t + 1]] - mx - std::log(se);
            }
            const int n = (int) v.size() - 1;
            printf("ENGINE_SEQ %d tokens=%d nll=%.6f\n", (int) s, n, nll / n);
            fflush(stdout);
            tot += nll;
            ntok += n;
        }
        const double dt = omp_get_wtime() - t0;
        const double cells = (double) std::max(1LL, st.n_tok) * a.L * a.ff;
        printf("ENGINE_CHECK mode=%s tokens=%lld mean_nll=%.6f seconds=%.1f tok_per_s=%.2f cand=%.1f live=%.4f s1=%.4f\n",
               mode_tag.c_str(), ntok, tot / (double) ntok, dt, (double) ntok / dt,
               st.cand_n ? tl_sum(st.tl_cand) / (double) st.cand_n : 0.0,
               tl_sum(st.tl_live) / cells, st.amode ? tl_sum(st.tl_pass) / cells : 1.0);
    } else if (task == "bench") {
        const auto & v = seqs[0];
        for (int t = 0; t < n_prompt; ++t) run_token(M, st, v[t], t, skipdown, t + 1 == n_prompt);
        reset_stats(st);
        const double t0 = omp_get_wtime();
        int cur = (n_prompt > 0) ? 0 : v[0];
        for (int gi = 0; gi < n_gen; ++gi) {
            int best = cur;
            if (n_prompt > 0 || gi > 0) {
                best = 0;
                float bv = st.logits[0];
                for (int i = 1; i < a.vocab; ++i) if (st.logits[i] > bv) { bv = st.logits[i]; best = i; }
            }
            run_token(M, st, best, n_prompt + gi, skipdown, true);
        }
        const double dt = omp_get_wtime() - t0;
        printf("ENGINE_BENCH mode=%s threads=%d n_prompt=%d n_gen=%d seconds=%.4f tok_per_s=%.3f ms_per_tok=%.3f",
               mode_tag.c_str(), threads, n_prompt, n_gen, dt, n_gen / dt, 1000.0 * dt / n_gen);
        for (int p = 0; p < PH_N; ++p) printf(" ms_%s=%.3f", PH_NAMES[p], 1000.0 * st.ph[p] / n_gen);
        const double cells = (double) std::max(1LL, st.n_tok) * a.L * a.ff;
        if (skipdown) printf(" live=%.4f", tl_sum(st.tl_live) / cells);
        if (st.amode) printf(" s1=%.4f", tl_sum(st.tl_pass) / cells);
        if (st.cand_n) printf(" cand=%.1f", tl_sum(st.tl_cand) / (double) st.cand_n);
        for (int k = 0; k < TT_N; ++k) {
            unsigned long long tot = 0;
            for (int t = 0; t < threads; ++t) tot += st.tt[t].t[k];
            printf(" %s=%.3f", TT_NAMES[k], (double) tot * g_tsc_ms / (double) std::max(1LL, st.n_tok) / (double) threads);
        }
        printf(" pf=%d sched=%s\n", g_pf, g_dyn ? "dynamic" : "static");
    } else {
        die("unknown task " + task);
    }
    gguf_free(gctx);
    return 0;
}
