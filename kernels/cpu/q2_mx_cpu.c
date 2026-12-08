/*
 * SparkMiMo-Engine: Q2_MX Host Quantizer, MXFP4 Direct Transcoder & ARMv9.2 Grace CPU Kernels
 *
 * Implements:
 *   1. Closed-form weighted-MSE 32-element micro-block solver across all 4 kurtosis codebooks
 *      (CB0..CB3) and 6-bit fine mantissa scales, preserving OCP E8M0 micro-scaling dynamic range.
 *   2. Direct MXFP4 -> Q2_MX transcoder operating straight on E2M1 + E8M0 blocks without
 *      materializing any intermediate BF16/FP16 GGUF on disk.
 *   3. ARMv9.2 NEON + SDOT (vdotq_s32) accelerated Q2_MX x Q8_1 dot-product for NVIDIA Grace
 *      Cortex-X925 / Cortex-A725 cores (with portable scalar fallback on x86/Windows).
 */

#include "spark_q2_mx.h"
#include <float.h>
#include <assert.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Nearest 2-bit centroid index for normalized target value `u = w / eff_scale` in int8 units */
static inline uint8_t spark_nearest_cb_idx(float u, const int8_t cb[4]) {
    /* Decision boundaries are midpoints between sorted centroids cb[0] < cb[1] < cb[2] < cb[3] */
    const float t01 = 0.5f * (float)(cb[0] + cb[1]);
    const float t12 = 0.5f * (float)(cb[1] + cb[2]);
    const float t23 = 0.5f * (float)(cb[2] + cb[3]);
    if (u <= t12) {
        return (u <= t01) ? 0u : 1u;
    } else {
        return (u <= t23) ? 2u : 3u;
    }
}

/*
 * Quantize a single 32-element micro-block `vals[32]` (already normalized by `base_scale = 2^(e-127)`,
 * or raw float values if `preset_e < 0`) into:
 *   - out_e      : OCP E8M0 byte
 *   - out_sm     : packed [7:6]=cb_id, [5:0]=m_q
 *   - out_qs[8]  : 8 bytes packed 2-bit indices (4 contiguous weights per byte)
 */
static void quantize_subblock_32_optimal(
    const float   * SPARK_RESTRICT vals,
    const float   * SPARK_RESTRICT imp,      /* NULL or 32 importance weights */
    int                            preset_e, /* >=0: preserve/anchor around MXFP4 E8M0; <0: derive from max_abs */
    uint8_t       * SPARK_RESTRICT out_e,
    uint8_t       * SPARK_RESTRICT out_sm,
    uint8_t       * SPARK_RESTRICT out_qs)
{
    float max_abs = 0.0f;
    for (int i = 0; i < QK_MXFP4_MICRO; ++i) {
        const float a = fabsf(vals[i]);
        if (a > max_abs) max_abs = a;
    }

    if (!(max_abs > 0.0f)) {
        *out_e  = 0;
        *out_sm = spark_q2_mx_make_sm(2u, 0u); /* CB2 has exact zero at index 1 */
        memset(out_qs, 0x55, 8);               /* 0b01_01_01_01 -> index 1 -> exact 0 */
        return;
    }

    /*
     * Determine E8M0 exponent `e`:
     *   With fine_mantissa m_q in [0..63] -> (m_q+1)/32 in (0.03125 .. 2.0] and max centroid
     *   up to 116/64 = 1.8125, representable peak is base_scale * 3.625.
     *   If preset_e comes from MXFP4 (where E2M1 peak is 6.0 * 2^(e_mx - 127)),
     *   if max_abs > 3.55 * 2^(preset_e - 127), bumping e by +1 prevents clipping +/-6.0 outliers!
     */
    uint8_t e_byte = 0;
    if (preset_e >= 0 && preset_e <= 254) {
        e_byte = (uint8_t)preset_e;
        const float base_try = spark_e8m0_to_fp32(e_byte);
        if (max_abs > 3.50f * base_try && e_byte < 254) {
            e_byte += 1;
        } else if (max_abs < 0.85f * base_try && e_byte > 1) {
            /* Shift exponent down by 1 to double fine-mantissa 6-bit resolution! */
            e_byte -= 1;
        }
    } else {
        /* Choose E8M0 so max_abs / base_scale lands in [1.65, 3.30), utilizing upper half of 6-bit m_q */
        e_byte = spark_fp32_to_e8m0(max_abs * 0.60f);
        const float base_try = spark_e8m0_to_fp32(e_byte);
        if (max_abs > 3.50f * base_try && e_byte < 254) {
            e_byte += 1;
        }
    }

    const float base_scale = spark_e8m0_to_fp32(e_byte);
    const float inv_unit   = 2048.0f / base_scale; /* because eff_scale = base_scale * (m_q+1) / 2048 */

    /* Normalized target values in units of (base_scale / 2048): target_i ~= centroid * (m_q + 1) */
    float norm_v[QK_MXFP4_MICRO];
    float w_imp[QK_MXFP4_MICRO];
    for (int i = 0; i < QK_MXFP4_MICRO; ++i) {
        norm_v[i] = vals[i] * inv_unit;
        w_imp[i]  = (imp != NULL) ? (imp[i] > 1e-8f ? imp[i] : 1e-8f) : 1.0f;
    }

    float   best_err = FLT_MAX;
    uint8_t best_cb  = 0;
    uint8_t best_mq  = 31;
    uint8_t best_idx[QK_MXFP4_MICRO];

    /*
     * Fast Coarse-to-Fine + Alternating Lloyd-Max Refinement across all 4 Kurtosis Codebooks:
     *   1. Coarse grid search over m_q (step 3) + boundary points to avoid local minima.
     *   2. Closed-form least-squares optimal m_q update + 3 alternating assignment steps.
     */
    for (uint8_t cb_id = 0; cb_id < 4; ++cb_id) {
        const int8_t * cb = SPARK_Q2_MX_CODEBOOKS[cb_id];
        const float max_c = (float)((-cb[0] > cb[3]) ? -cb[0] : cb[3]);

        /* Initial m_q estimate matching block peak */
        const float norm_peak = max_abs * inv_unit;
        int mq_init = (int)lrintf(norm_peak / max_c) - 1;
        if (mq_init < 0)  mq_init = 0;
        if (mq_init > 63) mq_init = 63;

        /* Test multi-scale seeds from 0.65x to 1.15x of peak to handle heavy tails vs dense blocks */
        static const int offsets[9] = { -16, -12, -8, -5, -3, -1, 0, 2, 4 };
        for (int s = 0; s < 9; ++s) {
            int mq_cand = mq_init + offsets[s];
            if (mq_cand < 0)  mq_cand = 0;
            if (mq_cand > 63) mq_cand = 63;

            uint8_t cur_idx[QK_MXFP4_MICRO];

            /* 2 alternating projection refinements (assign -> closed-form optimal scale) */
            for (int iter = 0; iter < 2; ++iter) {
                const float inv_m = 1.0f / (float)(mq_cand + 1);
                float num = 0.0f;
                float den = 0.0f;
                for (int i = 0; i < QK_MXFP4_MICRO; ++i) {
                    const uint8_t idx = spark_nearest_cb_idx(norm_v[i] * inv_m, cb);
                    cur_idx[i] = idx;
                    const float c = (float)cb[idx];
                    num += w_imp[i] * norm_v[i] * c;
                    den += w_imp[i] * c * c;
                }
                if (den > 0.0f) {
                    int refined = (int)lrintf(num / den) - 1;
                    if (refined < 0)  refined = 0;
                    if (refined > 63) refined = 63;
                    mq_cand = refined;
                }
            }

            /* Final assignment and weighted MSE evaluation for mq_cand and neighbors (mq_cand +/- 1) */
            for (int delta = -1; delta <= 1; ++delta) {
                const int mq_test = mq_cand + delta;
                if (mq_test < 0 || mq_test > 63) continue;

                const float m_mul = (float)(mq_test + 1);
                const float inv_m = 1.0f / m_mul;
                float err = 0.0f;
                uint8_t tmp_idx[QK_MXFP4_MICRO];

                for (int i = 0; i < QK_MXFP4_MICRO; ++i) {
                    const uint8_t idx = spark_nearest_cb_idx(norm_v[i] * inv_m, cb);
                    tmp_idx[i] = idx;
                    const float diff = norm_v[i] - (float)cb[idx] * m_mul;
                    err += w_imp[i] * diff * diff;
                }

                if (err < best_err) {
                    best_err = err;
                    best_cb  = cb_id;
                    best_mq  = (uint8_t)mq_test;
                    memcpy(best_idx, tmp_idx, QK_MXFP4_MICRO);
                }
            }
        }
    }

    *out_e  = e_byte;
    *out_sm = spark_q2_mx_make_sm(best_cb, best_mq);

    /* Pack 32 x 2-bit indices into 8 dp4a-coalesced bytes */
    for (int j = 0; j < 8; ++j) {
        const uint8_t c0 = best_idx[4 * j + 0] & 0x03u;
        const uint8_t c1 = best_idx[4 * j + 1] & 0x03u;
        const uint8_t c2 = best_idx[4 * j + 2] & 0x03u;
        const uint8_t c3 = best_idx[4 * j + 3] & 0x03u;
        out_qs[j] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
}

void quantize_row_q2_mx_imatrix(
    const float * SPARK_RESTRICT x,
    const float * SPARK_RESTRICT imatrix_weights,
    block_q2_mx * SPARK_RESTRICT y,
    int64_t k)
{
    assert(k % QK_Q2_MX == 0);
    const int64_t nb = k / QK_Q2_MX;

    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * QK_Q2_MX;
        for (int sub = 0; sub < Q2_MX_NSUB; ++sub) {
            const float * x_sub   = xb + sub * QK_MXFP4_MICRO;
            const float * imp_sub = (imatrix_weights != NULL)
                                  ? (imatrix_weights + b * QK_Q2_MX + sub * QK_MXFP4_MICRO)
                                  : NULL;
            quantize_subblock_32_optimal(
                x_sub,
                imp_sub,
                -1,
                &y[b].e[sub],
                &y[b].sm[sub],
                &y[b].qs[sub * 8]);
        }
    }
}

void quantize_row_q2_mx_ref(const float * SPARK_RESTRICT x, block_q2_mx * SPARK_RESTRICT y, int64_t k) {
    quantize_row_q2_mx_imatrix(x, NULL, y, k);
}

/*
 * Direct OCP MXFP4 -> Q2_MX Transcoder:
 *   Decodes each 17-byte `spark_block_mxfp4` (32 E2M1 nibbles + 1 E8M0 byte) in L1 registers
 *   and encodes 4 consecutive micro-blocks directly into 1 x 40-byte `block_q2_mx`.
 *   Note: Upstream ggml `block_mxfp4` stores low nibbles for elements [0..15] and high nibbles
 *   for elements [16..31] inside `qs[0..15]`.
 */
void transcode_mxfp4_to_q2_mx_row(
    const spark_block_mxfp4 * SPARK_RESTRICT src_mxfp4,
    const float             * SPARK_RESTRICT imatrix_weights,
    block_q2_mx             * SPARK_RESTRICT dst_q2_mx,
    int64_t                                  k)
{
    assert(k % QK_Q2_MX == 0);
    const int64_t nb = k / QK_Q2_MX;

    for (int64_t b = 0; b < nb; ++b) {
        for (int sub = 0; sub < Q2_MX_NSUB; ++sub) {
            const spark_block_mxfp4 * src_sub = &src_mxfp4[b * Q2_MX_NSUB + sub];
            const float scale = spark_e8m0_to_fp32(src_sub->e);

            float vals[QK_MXFP4_MICRO];
            for (int j = 0; j < 16; ++j) {
                const uint8_t packed = src_sub->qs[j];
                vals[j]      = SPARK_MXFP4_E2M1_LUT[packed & 0x0Fu] * scale;
                vals[j + 16] = SPARK_MXFP4_E2M1_LUT[(packed >> 4) & 0x0Fu] * scale;
            }

            const float * imp_sub = (imatrix_weights != NULL)
                                  ? (imatrix_weights + b * QK_Q2_MX + sub * QK_MXFP4_MICRO)
                                  : NULL;

            quantize_subblock_32_optimal(
                vals,
                imp_sub,
                (int)src_sub->e,
                &dst_q2_mx[b].e[sub],
                &dst_q2_mx[b].sm[sub],
                &dst_q2_mx[b].qs[sub * 8]);
        }
    }
}

void dequantize_row_q2_mx(const block_q2_mx * SPARK_RESTRICT x, float * SPARK_RESTRICT y, int64_t k) {
    assert(k % QK_Q2_MX == 0);
    const int64_t nb = k / QK_Q2_MX;

    for (int64_t b = 0; b < nb; ++b) {
        float * yb = y + b * QK_Q2_MX;
        for (int sub = 0; sub < Q2_MX_NSUB; ++sub) {
            const float    d  = spark_q2_mx_subblock_scale(x[b].e[sub], x[b].sm[sub]);
            const uint8_t  cb = spark_q2_mx_get_cb(x[b].sm[sub]);
            const int8_t * lut = SPARK_Q2_MX_CODEBOOKS[cb];
            const uint8_t * qs = &x[b].qs[sub * 8];
            float * y_sub = yb + sub * QK_MXFP4_MICRO;

            for (int j = 0; j < 8; ++j) {
                const uint8_t p = qs[j];
                y_sub[4 * j + 0] = (float)lut[(p >> 0) & 0x03u] * d;
                y_sub[4 * j + 1] = (float)lut[(p >> 2) & 0x03u] * d;
                y_sub[4 * j + 2] = (float)lut[(p >> 4) & 0x03u] * d;
                y_sub[4 * j + 3] = (float)lut[(p >> 6) & 0x03u] * d;
            }
        }
    }
}

void quantize_row_q8_1_spark(const float * SPARK_RESTRICT x, spark_block_q8_1 * SPARK_RESTRICT y, int64_t k) {
    assert(k % QK_MXFP4_MICRO == 0);
    const int64_t nb = k / QK_MXFP4_MICRO;

    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * QK_MXFP4_MICRO;
        float amax = 0.0f;
        for (int i = 0; i < QK_MXFP4_MICRO; ++i) {
            const float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            y[b].d = 0u;
            y[b].s = 0u;
            memset(y[b].qs, 0, QK_MXFP4_MICRO);
            continue;
        }
        const float d  = amax / 127.0f;
        const float id = 127.0f / amax;
        int32_t sumi = 0;
        for (int i = 0; i < QK_MXFP4_MICRO; ++i) {
            int v = (int)lrintf(xb[i] * id);
            if (v < -127) v = -127;
            if (v >  127) v =  127;
            y[b].qs[i] = (int8_t)v;
            sumi += v;
        }
        y[b].d = spark_fp32_to_fp16(d);
        y[b].s = spark_fp32_to_fp16(d * (float)sumi);
    }
}

/*
 * Vector Dot Product: Q2_MX (weights) x Q8_1 (activations)
 *   - On NVIDIA DGX Spark's 20-core Grace CPU (Armv9.2 Cortex-X925 / A725 with +dotprod),
 *     uses hardware `vqtbl1q_s8` 16-lane register table lookup to expand 32 x 2-bit codes
 *     into 2 x int8x16_t vectors in 4 instructions, followed by `vdotq_s32` (SDOT)!
 *   - On x86 / portable targets, uses clean unrolled int32 accumulation.
 */
void ggml_vec_dot_q2_mx_q8_1(
    int                        n,
    float                    * SPARK_RESTRICT s,
    size_t                     bs,
    const void               * SPARK_RESTRICT vx,
    size_t                     bx,
    const void               * SPARK_RESTRICT vy,
    size_t                     by,
    int                        nrc)
{
    (void)bs;
    (void)bx;
    (void)by;
    (void)nrc;
    assert(n % QK_Q2_MX == 0);

    const block_q2_mx      * SPARK_RESTRICT x = (const block_q2_mx *)vx;
    const spark_block_q8_1 * SPARK_RESTRICT y = (const spark_block_q8_1 *)vy;
    const int nb = n / QK_Q2_MX;

    float sumf = 0.0f;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask2 = vdupq_n_u8(0x03u);

    for (int b = 0; b < nb; ++b) {
        for (int sub = 0; sub < Q2_MX_NSUB; ++sub) {
            const spark_block_q8_1 * y_sub = &y[b * Q2_MX_NSUB + sub];
            const float d_comb = spark_q2_mx_subblock_scale(x[b].e[sub], x[b].sm[sub]) * spark_fp16_to_fp32(y_sub->d);
            const uint8_t cb_id = spark_q2_mx_get_cb(x[b].sm[sub]);

            /* Load 4-byte codebook into low 4 lanes of int8x16_t register for TBL1 lookup */
            int8_t lut_buf[16] = {0};
            memcpy(lut_buf, SPARK_Q2_MX_CODEBOOKS[cb_id], 4);
            const int8x16_t cb_tbl = vld1q_s8(lut_buf);

            /* Pure in-register 128-bit NEON unpack of 8 packed bytes -> 32 contiguous 2-bit indices */
            const uint8x8_t raw8 = vld1_u8(&x[b].qs[sub * 8]);
            const uint8x8_t u0   = raw8;
            const uint8x8_t u1   = vshr_n_u8(raw8, 2);
            const uint8x8_t u2   = vshr_n_u8(raw8, 4);
            const uint8x8_t u3   = vshr_n_u8(raw8, 6);

            const uint8x8x2_t z02     = vzip_u8(u0, u2);
            const uint8x8x2_t z13     = vzip_u8(u1, u3);
            const uint8x8x2_t lo_pair = vzip_u8(z02.val[0], z13.val[0]);
            const uint8x8x2_t hi_pair = vzip_u8(z02.val[1], z13.val[1]);

            const uint8x16_t idx_lo = vandq_u8(vcombine_u8(lo_pair.val[0], lo_pair.val[1]), mask2);
            const uint8x16_t idx_hi = vandq_u8(vcombine_u8(hi_pair.val[0], hi_pair.val[1]), mask2);

            const int8x16_t w_lo = vqtbl1q_s8(cb_tbl, idx_lo);
            const int8x16_t w_hi = vqtbl1q_s8(cb_tbl, idx_hi);

            const int8x16_t a_lo = vld1q_s8(y_sub->qs +  0);
            const int8x16_t a_hi = vld1q_s8(y_sub->qs + 16);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w_lo, a_lo);
            acc = vdotq_s32(acc, w_hi, a_hi);

            const int32_t dot_i32 = vaddvq_s32(acc);
            sumf += (float)dot_i32 * d_comb;
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        for (int sub = 0; sub < Q2_MX_NSUB; ++sub) {
            const spark_block_q8_1 * y_sub = &y[b * Q2_MX_NSUB + sub];
            const float d_comb = spark_q2_mx_subblock_scale(x[b].e[sub], x[b].sm[sub]) * spark_fp16_to_fp32(y_sub->d);
            const int8_t * lut = SPARK_Q2_MX_CODEBOOKS[spark_q2_mx_get_cb(x[b].sm[sub])];
            const uint8_t * qs = &x[b].qs[sub * 8];
            const int8_t  * aq = y_sub->qs;

            int32_t sumi = 0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t p = qs[j];
                sumi += (int32_t)lut[(p >> 0) & 0x03u] * (int32_t)aq[4 * j + 0]
                      + (int32_t)lut[(p >> 2) & 0x03u] * (int32_t)aq[4 * j + 1]
                      + (int32_t)lut[(p >> 4) & 0x03u] * (int32_t)aq[4 * j + 2]
                      + (int32_t)lut[(p >> 6) & 0x03u] * (int32_t)aq[4 * j + 3];
            }
            sumf += (float)sumi * d_comb;
        }
    }
#endif

    *s = sumf;
}
