#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fast, self-contained baseline JFIF JPEG encoder (RGB565LE -> JPEG bytes).
 * Produces standard SOI..EOI JFIF images compatible with browsers, MaixVision, and glTF 2.0. */
bool k230_jpeg_encode_rgb565(const uint16_t *rgb565, int w, int h, int quality,
                             uint8_t *dst, size_t dst_cap, size_t *out_len);

bool k230_jpeg_encode_rgb888(const uint8_t *rgb888, int w, int h, int quality,
                             uint8_t *dst, size_t dst_cap, size_t *out_len);

#ifdef __cplusplus
}
#endif
