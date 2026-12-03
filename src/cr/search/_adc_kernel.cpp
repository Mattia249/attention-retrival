// Portable C++17 / AVX2 Asymmetric Distance Computation (ADC) kernel for Stage 1.5 ColBERT PLAID.
// Computes per-tile (default 32-token) MaxSim directly from compressed centroid codes and packed
// residual bytes without ever decompressing 128-d float vectors.
//
// Build (Windows MSVC):
//   cl /O2 /arch:AVX2 /LD /std:c++17 /EHsc _adc_kernel.cpp /Fe:_adc_kernel.dll
// Build (Linux GCC/Clang):
//   g++ -O3 -march=native -shared -fPIC -std=c++17 _adc_kernel.cpp -o _adc_kernel.so

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#define CR_EXPORT extern "C" __declspec(dllexport)
#else
#define CR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Gather unique centroid codes across all merged token regions in O(N_reg) time.
// Supports both uint16 (compact, <= 65535 centroids) and int64 (legacy merged_codes.npy).
CR_EXPORT int32_t cr_gather_unique_codes(
    const void* codes_ptr,
    int32_t code_bytes,          // 2 = uint16, 4 = uint32, 8 = int64
    const int64_t* reg_starts,
    const int64_t* reg_lens,
    int64_t n_regions,
    int32_t n_centroids,
    int32_t* out_uniq_codes,     // [n_centroids] max capacity
    int32_t* out_tok_cidx        // [total_reg_tokens]
) {
    if (n_regions <= 0 || n_centroids <= 0) {
        return 0;
    }
    std::vector<int32_t> map(static_cast<size_t>(n_centroids), -1);
    int32_t n_uniq = 0;
    int64_t out_pos = 0;

    if (code_bytes == 2) {
        const auto* codes = static_cast<const uint16_t*>(codes_ptr);
        for (int64_t r = 0; r < n_regions; ++r) {
            const int64_t s = reg_starts[r];
            const int64_t len = reg_lens[r];
            for (int64_t i = 0; i < len; ++i) {
                const int32_t c = static_cast<int32_t>(codes[s + i]);
                int32_t idx = map[c];
                if (idx < 0) {
                    idx = n_uniq++;
                    map[c] = idx;
                    out_uniq_codes[idx] = c;
                }
                out_tok_cidx[out_pos++] = idx;
            }
        }
    } else if (code_bytes == 4) {
        const auto* codes = static_cast<const uint32_t*>(codes_ptr);
        for (int64_t r = 0; r < n_regions; ++r) {
            const int64_t s = reg_starts[r];
            const int64_t len = reg_lens[r];
            for (int64_t i = 0; i < len; ++i) {
                const int32_t c = static_cast<int32_t>(codes[s + i]);
                int32_t idx = map[c];
                if (idx < 0) {
                    idx = n_uniq++;
                    map[c] = idx;
                    out_uniq_codes[idx] = c;
                }
                out_tok_cidx[out_pos++] = idx;
            }
        }
    } else {
        const auto* codes = static_cast<const int64_t*>(codes_ptr);
        for (int64_t r = 0; r < n_regions; ++r) {
            const int64_t s = reg_starts[r];
            const int64_t len = reg_lens[r];
            for (int64_t i = 0; i < len; ++i) {
                const int32_t c = static_cast<int32_t>(codes[s + i]);
                int32_t idx = map[c];
                if (idx < 0) {
                    idx = n_uniq++;
                    map[c] = idx;
                    out_uniq_codes[idx] = c;
                }
                out_tok_cidx[out_pos++] = idx;
            }
        }
    }
    return n_uniq;
}

#if defined(__AVX2__)
template <int N_VEC>
static inline void adc_tile_avx2(
    const uint8_t* __restrict residuals,
    const float* __restrict c_dot,
    const int32_t* __restrict tok_cidx,
    const float* __restrict r_lut,
    const uint8_t* __restrict inv_norm_u8,
    float inv_bias,
    float inv_scale,
    int64_t flat_start,
    int64_t tok_off,
    int32_t n_tok,
    int32_t n_bytes,
    int32_t q_pad,
    int32_t q_base,
    float* __restrict out_row
) {
    __m256 tmax[N_VEC];
    const __m256 neg_inf = _mm256_set1_ps(-FLT_MAX);
    for (int m = 0; m < N_VEC; ++m) {
        tmax[m] = neg_inf;
    }

    const size_t stride_byte = static_cast<size_t>(256) * static_cast<size_t>(q_pad);
    for (int32_t i = 0; i < n_tok; ++i) {
        const float* cd = c_dot + static_cast<size_t>(tok_cidx[tok_off + i]) * q_pad + q_base;
        __m256 acc[N_VEC];
        for (int m = 0; m < N_VEC; ++m) {
            acc[m] = _mm256_loadu_ps(cd + m * 8);
        }
        const uint8_t* rp = residuals + static_cast<size_t>(flat_start + i) * n_bytes;
        const float* lut_j = r_lut + q_base;
        for (int32_t j = 0; j < n_bytes; ++j) {
            const float* lr = lut_j + static_cast<size_t>(rp[j]) * q_pad;
            for (int m = 0; m < N_VEC; ++m) {
                acc[m] = _mm256_add_ps(acc[m], _mm256_loadu_ps(lr + m * 8));
            }
            lut_j += stride_byte;
        }
        if (inv_norm_u8 != nullptr) {
            const float inv_n = inv_bias + inv_scale * static_cast<float>(inv_norm_u8[flat_start + i]);
            const __m256 inv_v = _mm256_set1_ps(inv_n);
            for (int m = 0; m < N_VEC; ++m) {
                acc[m] = _mm256_mul_ps(acc[m], inv_v);
            }
        }
        for (int m = 0; m < N_VEC; ++m) {
            tmax[m] = _mm256_max_ps(tmax[m], acc[m]);
        }
    }

    for (int m = 0; m < N_VEC; ++m) {
        _mm256_storeu_ps(out_row + q_base + m * 8, tmax[m]);
    }
}
#endif

static inline void adc_tile_generic(
    const uint8_t* __restrict residuals,
    const float* __restrict c_dot,
    const int32_t* __restrict tok_cidx,
    const float* __restrict r_lut,
    const uint8_t* __restrict inv_norm_u8,
    float inv_bias,
    float inv_scale,
    int64_t flat_start,
    int64_t tok_off,
    int32_t n_tok,
    int32_t n_bytes,
    int32_t q_pad,
    float* __restrict out_row
) {
#if defined(__AVX2__)
    if (q_pad == 8) {
        adc_tile_avx2<1>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    if (q_pad == 16) {
        adc_tile_avx2<2>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    if (q_pad == 24) {
        adc_tile_avx2<3>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    if (q_pad == 32) {
        adc_tile_avx2<4>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    if (q_pad == 40) {
        adc_tile_avx2<5>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    if (q_pad == 48) {
        adc_tile_avx2<6>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    if (q_pad == 64) {
        adc_tile_avx2<8>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, 0, out_row);
        return;
    }
    int32_t q_base = 0;
    for (; q_base + 32 <= q_pad; q_base += 32) {
        adc_tile_avx2<4>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, q_base, out_row);
    }
    for (; q_base + 8 <= q_pad; q_base += 8) {
        adc_tile_avx2<1>(residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale, flat_start, tok_off, n_tok, n_bytes, q_pad, q_base, out_row);
    }
    return;
#else
    for (int32_t q = 0; q < q_pad; ++q) {
        out_row[q] = -FLT_MAX;
    }
    const size_t stride_byte = static_cast<size_t>(256) * static_cast<size_t>(q_pad);
    std::vector<float> acc(static_cast<size_t>(q_pad));
    for (int32_t i = 0; i < n_tok; ++i) {
        const float* cd = c_dot + static_cast<size_t>(tok_cidx[tok_off + i]) * q_pad;
        for (int32_t q = 0; q < q_pad; ++q) {
            acc[q] = cd[q];
        }
        const uint8_t* rp = residuals + static_cast<size_t>(flat_start + i) * n_bytes;
        const float* lut_j = r_lut;
        for (int32_t j = 0; j < n_bytes; ++j) {
            const float* lr = lut_j + static_cast<size_t>(rp[j]) * q_pad;
            for (int32_t q = 0; q < q_pad; ++q) {
                acc[q] += lr[q];
            }
            lut_j += stride_byte;
        }
        if (inv_norm_u8 != nullptr) {
            const float inv_n = inv_bias + inv_scale * static_cast<float>(inv_norm_u8[flat_start + i]);
            for (int32_t q = 0; q < q_pad; ++q) {
                acc[q] *= inv_n;
            }
        }
        for (int32_t q = 0; q < q_pad; ++q) {
            if (acc[q] > out_row[q]) {
                out_row[q] = acc[q];
            }
        }
    }
#endif
}

// Compute per-tile max similarity [total_tiles, Q_pad] directly from packed PLAID residuals + codes.
CR_EXPORT void cr_adc_tile_max_regions(
    const uint8_t* residuals,
    const float* c_dot,
    const int32_t* tok_cidx,
    const float* r_lut,
    const uint8_t* inv_norm_u8,
    float inv_bias,
    float inv_scale,
    const int64_t* reg_starts,
    const int64_t* reg_lens,
    const int64_t* reg_tok_offs,
    const int64_t* reg_tile_offs,
    int64_t n_regions,
    int32_t n_bytes,
    int32_t q_pad,
    int32_t tile_size,
    float* out_tile_max
) {
    for (int64_t r = 0; r < n_regions; ++r) {
        const int64_t rs = reg_starts[r];
        const int64_t rlen = reg_lens[r];
        const int64_t rtok = reg_tok_offs[r];
        const int64_t rtile = reg_tile_offs[r];
        const int64_t n_tiles = (rlen + tile_size - 1) / tile_size;
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t loc = t * tile_size;
            const int32_t n_tok = static_cast<int32_t>(std::min<int64_t>(tile_size, rlen - loc));
            float* out_row = out_tile_max + static_cast<size_t>(rtile + t) * q_pad;
            adc_tile_generic(
                residuals, c_dot, tok_cidx, r_lut, inv_norm_u8, inv_bias, inv_scale,
                rs + loc, rtok + loc, n_tok, n_bytes, q_pad, out_row
            );
        }
    }
}

// Fast coarse centroid-only MaxSim per bucket over a candidate bucket subset (zero residual reads).
// For each bucket b, computes sum_{q=0..Q-1} max_{t in bucket_b} c_dot[tok_cidx[t], q].
// Used by prior-guided rescue to scan all buckets of top-K BM25 documents in ~1 ms without
// invoking FastPlaid's slow brute-force subset decompression.
CR_EXPORT void cr_centroid_bucket_maxsim(
    const float* __restrict c_dot,         // [U, Q_pad]
    const int32_t* __restrict tok_cidx,    // [total_sub_tokens]
    const int64_t* __restrict bkt_lens,    // [n_buckets]
    int64_t n_buckets,
    int32_t q_real,
    int32_t q_pad,
    float* __restrict out_scores           // [n_buckets]
) {
    int64_t cur = 0;
#if defined(__AVX2__)
    std::vector<float> tmax_buf(static_cast<size_t>(q_pad));
    const __m256 neg_inf = _mm256_set1_ps(-FLT_MAX);
    for (int64_t b = 0; b < n_buckets; ++b) {
        const int64_t blen = bkt_lens[b];
        if (blen <= 0) {
            out_scores[b] = -FLT_MAX;
            continue;
        }
        // Fast path for Q_pad <= 32 (4 AVX2 registers live completely in YMM)
        if (q_pad <= 32) {
            const int nvec = q_pad / 8;
            __m256 tmax[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
            for (int64_t i = 0; i < blen; ++i) {
                const float* cd = c_dot + static_cast<size_t>(tok_cidx[cur + i]) * q_pad;
                for (int m = 0; m < nvec; ++m) {
                    tmax[m] = _mm256_max_ps(tmax[m], _mm256_loadu_ps(cd + m * 8));
                }
            }
            for (int m = 0; m < nvec; ++m) {
                _mm256_storeu_ps(tmax_buf.data() + m * 8, tmax[m]);
            }
        } else {
            for (int32_t q = 0; q < q_pad; ++q) tmax_buf[q] = -FLT_MAX;
            for (int64_t i = 0; i < blen; ++i) {
                const float* cd = c_dot + static_cast<size_t>(tok_cidx[cur + i]) * q_pad;
                for (int32_t q = 0; q < q_pad; q += 8) {
                    __m256 cur_v = _mm256_loadu_ps(tmax_buf.data() + q);
                    __m256 v = _mm256_loadu_ps(cd + q);
                    _mm256_storeu_ps(tmax_buf.data() + q, _mm256_max_ps(cur_v, v));
                }
            }
        }
        float sum = 0.0f;
        for (int32_t q = 0; q < q_real; ++q) sum += tmax_buf[q];
        out_scores[b] = sum;
        cur += blen;
    }
#else
    std::vector<float> tmax(static_cast<size_t>(q_real));
    for (int64_t b = 0; b < n_buckets; ++b) {
        const int64_t blen = bkt_lens[b];
        if (blen <= 0) {
            out_scores[b] = -FLT_MAX;
            continue;
        }
        for (int32_t q = 0; q < q_real; ++q) tmax[q] = -FLT_MAX;
        for (int64_t i = 0; i < blen; ++i) {
            const float* cd = c_dot + static_cast<size_t>(tok_cidx[cur + i]) * q_pad;
            for (int32_t q = 0; q < q_real; ++q) {
                if (cd[q] > tmax[q]) tmax[q] = cd[q];
            }
        }
        float sum = 0.0f;
        for (int32_t q = 0; q < q_real; ++q) sum += tmax[q];
        out_scores[b] = sum;
        cur += blen;
    }
#endif
}

// Per-bucket, per-query-token coarse centroid MaxSim matrix [n_buckets, q_pad].
// Computes out_mat[b, q] = max_{t in bucket_b} c_dot[tok_cidx[t], q] for q < q_real.
// Enables unbiased whole-document background (median_b) and header-exclusivity estimation
// as well as conditional-surprise bucket selection in ~1-3 ms on CPU.
CR_EXPORT void cr_centroid_bucket_maxsim_matrix(
    const float* __restrict c_dot,         // [U, Q_pad]
    const int32_t* __restrict tok_cidx,    // [total_sub_tokens]
    const int64_t* __restrict bkt_lens,    // [n_buckets]
    int64_t n_buckets,
    int32_t q_real,
    int32_t q_pad,
    float* __restrict out_mat              // [n_buckets, Q_pad]
) {
    int64_t cur = 0;
#if defined(__AVX2__)
    const __m256 neg_inf = _mm256_set1_ps(-FLT_MAX);
    for (int64_t b = 0; b < n_buckets; ++b) {
        const int64_t blen = bkt_lens[b];
        float* row = out_mat + static_cast<size_t>(b) * q_pad;
        if (blen <= 0) {
            for (int32_t q = 0; q < q_pad; ++q) row[q] = -FLT_MAX;
            continue;
        }
        if (q_pad <= 64) {
            const int nvec = q_pad / 8;
            __m256 tmax[8] = {
                neg_inf, neg_inf, neg_inf, neg_inf,
                neg_inf, neg_inf, neg_inf, neg_inf
            };
            for (int64_t i = 0; i < blen; ++i) {
                const float* cd = c_dot + static_cast<size_t>(tok_cidx[cur + i]) * q_pad;
                for (int m = 0; m < nvec; ++m) {
                    tmax[m] = _mm256_max_ps(tmax[m], _mm256_loadu_ps(cd + m * 8));
                }
            }
            for (int m = 0; m < nvec; ++m) {
                _mm256_storeu_ps(row + m * 8, tmax[m]);
            }
        } else {
            for (int32_t q = 0; q < q_pad; ++q) row[q] = -FLT_MAX;
            for (int64_t i = 0; i < blen; ++i) {
                const float* cd = c_dot + static_cast<size_t>(tok_cidx[cur + i]) * q_pad;
                for (int32_t q = 0; q < q_pad; q += 8) {
                    __m256 cur_v = _mm256_loadu_ps(row + q);
                    __m256 v = _mm256_loadu_ps(cd + q);
                    _mm256_storeu_ps(row + q, _mm256_max_ps(cur_v, v));
                }
            }
        }
        cur += blen;
    }
#else
    for (int64_t b = 0; b < n_buckets; ++b) {
        const int64_t blen = bkt_lens[b];
        float* row = out_mat + static_cast<size_t>(b) * q_pad;
        for (int32_t q = 0; q < q_pad; ++q) row[q] = -FLT_MAX;
        if (blen <= 0) {
            continue;
        }
        for (int64_t i = 0; i < blen; ++i) {
            const float* cd = c_dot + static_cast<size_t>(tok_cidx[cur + i]) * q_pad;
            for (int32_t q = 0; q < q_real; ++q) {
                if (cd[q] > row[q]) row[q] = cd[q];
            }
        }
        cur += blen;
    }
#endif
}
