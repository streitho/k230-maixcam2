#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool has_rvv;
    bool has_openmp;
    int omp_threads;
    float rgb_conv_mpix_s;
    float xor_mpix_s;
    float cosine_mops_s;
    float upscale_mpix_s;
} k230_accel_info_t;

/* Query active K230 RVV 1.0 / OpenMP acceleration capabilities & live benchmark */
void k230_accel_benchmark(k230_accel_info_t *out);

/* Fast RGB888 -> RGB565LE conversion (RVV 1.0 + OpenMP parallel) */
void k230_rvv_rgb888_to_rgb565(const uint8_t *src_rgb888, uint16_t *dst_rgb565, int num_pixels);

/* Fast RGB565LE -> RGB888 conversion (RVV 1.0 + OpenMP parallel) */
void k230_rvv_rgb565_to_rgb888(const uint16_t *src_rgb565, uint8_t *dst_rgb888, int num_pixels);

/* Fast RGB565LE -> ARGB8888 (for K230 ST7701 OSD0 framebuffer) */
void k230_rvv_rgb565_to_argb8888(const uint16_t *src_rgb565, uint32_t *dst_argb, int num_pixels);

/* Fast 2x upscale 320x240 RGB565 -> 640x480 RGB565 (OpenMP parallel) */
void k230_rvv_upscale2x_rgb565(const uint16_t *src320x240, uint16_t *dst640x480, int sw, int sh);

/* Fast 2x downscale 640x480 RGB888 -> 320x240 RGB565 (box filter, OpenMP parallel) */
void k230_rvv_downscale2x_rgb888_to_rgb565(const uint8_t *src_rgb888, int sw, int sh,
                                            uint16_t *dst_rgb565);

/* Fast neighbor-pixel XOR contrast enhancement on RGB565 (RVV 1.0 + OpenMP) */
void k230_rvv_xor_contrast_rgb565(uint16_t *fb, int w, int h);

/* Fast parallel letterbox RGB565 -> NCHW uint8 (fallback when hardware AI2D unavailable) */
void k230_rvv_letterbox_rgb565_to_nchw_u8(const uint16_t *src, int sw, int sh,
                                          int dw, int dh, uint8_t pad_val, bool bgr,
                                          uint8_t *dst_nchw,
                                          float *out_scale, int *out_pad_x, int *out_pad_y);

/* Fast L2-normalized cosine similarity for 512-D face/feature embeddings (RVV 1.0) */
float k230_rvv_cosine_similarity_f32(const float *a, const float *b, int dim);

/* Fast L2 normalization in-place (RVV 1.0) */
void k230_rvv_l2_normalize_f32(float *v, int dim);

/* Fast argmax + softmax max confidence (RVV 1.0) */
int k230_rvv_argmax_softmax_f32(const float *logits, int n, float *out_prob);

#ifdef __cplusplus
}
#endif
