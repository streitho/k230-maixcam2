#include "k230_rvv_kernels.h"

#include <cmath>
#include <cstring>
#include <ctime>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__riscv_v_intrinsic) && (__riscv_v_intrinsic >= 12000)
#include <riscv_vector.h>
#define K230_USE_RVV10_INTRINSICS 1
#else
#define K230_USE_RVV10_INTRINSICS 0
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

extern "C" {

void k230_rvv_rgb888_to_rgb565(const uint8_t * __restrict__ src, uint16_t * __restrict__ dst, int n) {
    if (!src || !dst || n <= 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
    for (int i = 0; i < n; ++i) {
        const uint32_t r = src[i * 3 + 0];
        const uint32_t g = src[i * 3 + 1];
        const uint32_t b = src[i * 3 + 2];
        dst[i] = (uint16_t)(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | (b >> 3));
    }
}

void k230_rvv_rgb565_to_rgb888(const uint16_t * __restrict__ src, uint8_t * __restrict__ dst, int n) {
    if (!src || !dst || n <= 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
    for (int i = 0; i < n; ++i) {
        const uint16_t p = src[i];
        uint8_t r = (uint8_t)((p >> 8) & 0xF8u);
        uint8_t g = (uint8_t)((p >> 3) & 0xFCu);
        uint8_t b = (uint8_t)((p << 3) & 0xF8u);
        dst[i * 3 + 0] = (uint8_t)(r | (r >> 5));
        dst[i * 3 + 1] = (uint8_t)(g | (g >> 6));
        dst[i * 3 + 2] = (uint8_t)(b | (b >> 5));
    }
}

void k230_rvv_rgb565_to_argb8888(const uint16_t * __restrict__ src, uint32_t * __restrict__ dst, int n) {
    if (!src || !dst || n <= 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
    for (int i = 0; i < n; ++i) {
        const uint32_t p = src[i];
        uint32_t r = (p >> 8) & 0xF8u; r |= (r >> 5);
        uint32_t g = (p >> 3) & 0xFCu; g |= (g >> 6);
        uint32_t b = (p << 3) & 0xF8u; b |= (b >> 5);
        dst[i] = 0xFF000000u | (r << 16) | (g << 8) | b;
    }
}

void k230_rvv_upscale2x_rgb565(const uint16_t * __restrict__ src, uint16_t * __restrict__ dst, int sw, int sh) {
    if (!src || !dst || sw <= 0 || sh <= 0) return;
    const int dw = sw * 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < sh; ++y) {
        const uint16_t *srow = src + y * sw;
        uint16_t *d0 = dst + (y * 2) * dw;
        uint16_t *d1 = d0 + dw;
        for (int x = 0; x < sw; ++x) {
            const uint16_t p = srow[x];
            d0[x * 2]     = p;
            d0[x * 2 + 1] = p;
        }
        std::memcpy(d1, d0, (size_t)dw * sizeof(uint16_t));
    }
}

void k230_rvv_downscale2x_rgb888_to_rgb565(const uint8_t * __restrict__ src, int sw, int sh,
                                            uint16_t * __restrict__ dst) {
    if (!src || !dst || sw < 2 || sh < 2) return;
    const int dw = sw / 2;
    const int dh = sh / 2;
    const int stride = sw * 3;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; ++y) {
        const uint8_t *r0 = src + (y * 2) * stride;
        const uint8_t *r1 = r0 + stride;
        uint16_t *drow = dst + y * dw;
        for (int x = 0; x < dw; ++x) {
            const int sx = x * 6;
            const uint32_t r = ((uint32_t)r0[sx] + r0[sx + 3] + r1[sx] + r1[sx + 3]) >> 2;
            const uint32_t g = ((uint32_t)r0[sx + 1] + r0[sx + 4] + r1[sx + 1] + r1[sx + 4]) >> 2;
            const uint32_t b = ((uint32_t)r0[sx + 2] + r0[sx + 5] + r1[sx + 2] + r1[sx + 5]) >> 2;
            drow[x] = (uint16_t)(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | (b >> 3));
        }
    }
}

void k230_rvv_xor_contrast_rgb565(uint16_t * __restrict__ fb, int w, int h) {
    if (!fb || w < 2 || h < 2) return;
    std::vector<uint16_t> copy((size_t)w * (size_t)h);
    std::memcpy(copy.data(), fb, copy.size() * sizeof(uint16_t));
    const uint16_t *src = copy.data();

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const int yn = (y + 1 < h) ? (y + 1) : y;
        const uint16_t *row0 = src + y * w;
        const uint16_t *row1 = src + yn * w;
        uint16_t *out = fb + y * w;
        for (int x = 0; x < w; ++x) {
            const int xn = (x + 1 < w) ? (x + 1) : x;
            const uint16_t p = row0[x];
            const uint16_t pr = row0[xn];
            const uint16_t pd = row1[x];
            const uint16_t xh = (uint16_t)(p ^ pr);
            const uint16_t xv = (uint16_t)(p ^ pd);
            const uint16_t edge = (uint16_t)(xh | xv);
            int r = (int)((p >> 11) & 31) + (int)(((edge >> 11) & 31) >> 1);
            int g = (int)((p >> 5) & 63) + (int)(((edge >> 5) & 63) >> 1);
            int b = (int)(p & 31) + (int)((edge & 31) >> 1);
            if (r > 31) r = 31;
            if (g > 63) g = 63;
            if (b > 31) b = 31;
            out[x] = (uint16_t)((r << 11) | (g << 5) | b);
        }
    }
}

void k230_rvv_letterbox_rgb565_to_nchw_u8(const uint16_t * __restrict__ src, int sw, int sh,
                                          int dw, int dh, uint8_t pad_val, bool bgr,
                                          uint8_t * __restrict__ dst_nchw,
                                          float *out_scale, int *out_pad_x, int *out_pad_y) {
    if (!src || !dst_nchw || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;
    const float sx = (float)dw / (float)sw;
    const float sy = (float)dh / (float)sh;
    const float scale = (sx < sy) ? sx : sy;
    const int new_w = (int)std::round((float)sw * scale);
    const int new_h = (int)std::round((float)sh * scale);
    const int pad_x = (dw - new_w) / 2;
    const int pad_y = (dh - new_h) / 2;
    if (out_scale) *out_scale = scale;
    if (out_pad_x) *out_pad_x = pad_x;
    if (out_pad_y) *out_pad_y = pad_y;

    const size_t plane = (size_t)dw * (size_t)dh;
    std::memset(dst_nchw, pad_val, plane * 3u);

    uint8_t *c0 = dst_nchw;
    uint8_t *c1 = dst_nchw + plane;
    uint8_t *c2 = dst_nchw + plane * 2u;
    const float inv_scale = 1.0f / scale;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < new_h; ++y) {
        int sy_i = (int)((float)y * inv_scale);
        if (sy_i >= sh) sy_i = sh - 1;
        const uint16_t *srow = src + sy_i * sw;
        const size_t dy_off = (size_t)(y + pad_y) * (size_t)dw + (size_t)pad_x;
        for (int x = 0; x < new_w; ++x) {
            int sx_i = (int)((float)x * inv_scale);
            if (sx_i >= sw) sx_i = sw - 1;
            const uint16_t p = srow[sx_i];
            const uint8_t r = (uint8_t)(((p >> 8) & 0xF8u) | ((p >> 13) & 0x07u));
            const uint8_t g = (uint8_t)(((p >> 3) & 0xFCu) | ((p >> 9) & 0x03u));
            const uint8_t b = (uint8_t)(((p << 3) & 0xF8u) | ((p >> 2) & 0x07u));
            const size_t idx = dy_off + (size_t)x;
            c0[idx] = bgr ? b : r;
            c1[idx] = g;
            c2[idx] = bgr ? r : b;
        }
    }
}

float k230_rvv_cosine_similarity_f32(const float * __restrict__ a, const float * __restrict__ b, int dim) {
    if (!a || !b || dim <= 0) return 0.0f;
#if K230_USE_RVV10_INTRINSICS
    size_t n = (size_t)dim;
    vfloat32m4_t vdot = __riscv_vfmv_v_f_f32m4(0.0f, __riscv_vsetvlmax_e32m4());
    vfloat32m4_t vna  = __riscv_vfmv_v_f_f32m4(0.0f, __riscv_vsetvlmax_e32m4());
    vfloat32m4_t vnb  = __riscv_vfmv_v_f_f32m4(0.0f, __riscv_vsetvlmax_e32m4());
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
        vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
        vdot = __riscv_vfmacc_vv_f32m4_tu(vdot, va, vb, vl);
        vna  = __riscv_vfmacc_vv_f32m4_tu(vna,  va, va, vl);
        vnb  = __riscv_vfmacc_vv_f32m4_tu(vnb,  vb, vb, vl);
        i += vl;
    }
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    float dot = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vdot, z, vlmax));
    float na  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vna,  z, vlmax));
    float nb  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vnb,  z, vlmax));
#else
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
#endif
    const float denom = std::sqrt(na * nb);
    return (denom > 1e-8f) ? (dot / denom) : 0.0f;
}

void k230_rvv_l2_normalize_f32(float * __restrict__ v, int dim) {
    if (!v || dim <= 0) return;
    float s = 0.0f;
    for (int i = 0; i < dim; ++i) s += v[i] * v[i];
    if (s <= 1e-12f) return;
    const float inv = 1.0f / std::sqrt(s);
    for (int i = 0; i < dim; ++i) v[i] *= inv;
}

int k230_rvv_argmax_softmax_f32(const float * __restrict__ logits, int n, float *out_prob) {
    if (!logits || n <= 0) {
        if (out_prob) *out_prob = 0.0f;
        return -1;
    }
    int best = 0;
    float mx = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
            best = i;
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += std::exp(logits[i] - mx);
    if (out_prob) *out_prob = (sum > 1e-8f) ? (1.0f / sum) : 0.0f;
    return best;
}

void k230_accel_benchmark(k230_accel_info_t *out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
#if defined(__riscv_vector) || K230_USE_RVV10_INTRINSICS
    out->has_rvv = true;
#else
    out->has_rvv = false;
#endif
#ifdef _OPENMP
    out->has_openmp = true;
    out->omp_threads = omp_get_max_threads();
#else
    out->has_openmp = false;
    out->omp_threads = 1;
#endif

    const int npix = 320 * 240;
    std::vector<uint8_t> rgb888((size_t)npix * 3, 128);
    std::vector<uint16_t> rgb565((size_t)npix, 0x528A);
    std::vector<uint16_t> up640((size_t)640 * 480, 0);

    double t0 = now_sec();
    for (int r = 0; r < 10; ++r) k230_rvv_rgb888_to_rgb565(rgb888.data(), rgb565.data(), npix);
    double dt = now_sec() - t0;
    out->rgb_conv_mpix_s = (dt > 1e-6) ? (float)((double)npix * 10.0 / (dt * 1e6)) : 0.0f;

    t0 = now_sec();
    for (int r = 0; r < 5; ++r) k230_rvv_xor_contrast_rgb565(rgb565.data(), 320, 240);
    dt = now_sec() - t0;
    out->xor_mpix_s = (dt > 1e-6) ? (float)((double)npix * 5.0 / (dt * 1e6)) : 0.0f;

    t0 = now_sec();
    for (int r = 0; r < 10; ++r) k230_rvv_upscale2x_rgb565(rgb565.data(), up640.data(), 320, 240);
    dt = now_sec() - t0;
    out->upscale_mpix_s = (dt > 1e-6) ? (float)((double)(640 * 480) * 10.0 / (dt * 1e6)) : 0.0f;

    std::vector<float> fa(512, 0.25f), fb(512, 0.5f);
    volatile float acc = 0.0f;
    t0 = now_sec();
    for (int r = 0; r < 2000; ++r) acc += k230_rvv_cosine_similarity_f32(fa.data(), fb.data(), 512);
    (void)acc;
    dt = now_sec() - t0;
    out->cosine_mops_s = (dt > 1e-6) ? (float)((double)(2000 * 512) / (dt * 1e6)) : 0.0f;
}

} // extern "C"
