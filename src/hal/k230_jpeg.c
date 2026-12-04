#include "k230_jpeg.h"

#include <math.h>
#include <string.h>

/* Compact, standards-compliant Baseline DCT JFIF JPEG encoder (4:4:4 YCbCr) */

static const uint8_t k_zigzag[64] = {
     0,  1,  5,  6, 14, 15, 27, 28,
     2,  4,  7, 13, 16, 26, 29, 42,
     3,  8, 12, 17, 25, 30, 41, 43,
     9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
};

static const uint8_t k_std_luma_qt[64] = {
    16,11,10,16,24,40,51,61, 12,12,14,19,26,58,60,55,
    14,13,16,24,40,57,69,56, 14,17,22,29,51,87,80,62,
    18,22,37,56,68,109,103,77, 24,35,55,64,81,104,113,92,
    49,64,78,87,103,121,120,101, 72,92,95,98,112,100,103,99
};

static const uint8_t k_std_chroma_qt[64] = {
    17,18,24,47,99,99,99,99, 18,21,26,66,99,99,99,99,
    24,26,56,99,99,99,99,99, 47,66,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99
};

static const uint8_t k_dc_luma_bits[16] = {0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0};
static const uint8_t k_dc_luma_val[12]  = {0,1,2,3,4,5,6,7,8,9,10,11};
static const uint8_t k_dc_chroma_bits[16] = {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0};
static const uint8_t k_dc_chroma_val[12]  = {0,1,2,3,4,5,6,7,8,9,10,11};

static const uint8_t k_ac_luma_bits[16] = {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d};
static const uint8_t k_ac_luma_val[162] = {
    0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
    0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
    0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
    0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
    0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
    0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
    0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
    0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
    0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
    0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa
};

static const uint8_t k_ac_chroma_bits[16] = {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77};
static const uint8_t k_ac_chroma_val[162] = {
    0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
    0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
    0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
    0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
    0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
    0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
    0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
    0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
    0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
    0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa
};

typedef struct {
    uint16_t code[256];
    uint8_t  size[256];
} huff_lut_t;

static huff_lut_t s_dc_y, s_dc_c, s_ac_y, s_ac_c;
static bool s_huff_ready = false;

static void build_huff_lut(const uint8_t bits[16], const uint8_t *vals, huff_lut_t *lut) {
    memset(lut, 0, sizeof(*lut));
    uint16_t code = 0;
    int idx = 0;
    for (int len = 1; len <= 16; ++len) {
        for (int j = 0; j < bits[len - 1]; ++j) {
            uint8_t sym = vals[idx++];
            lut->code[sym] = code++;
            lut->size[sym] = (uint8_t)len;
        }
        code <<= 1;
    }
}

static void init_huff(void) {
    if (s_huff_ready) return;
    build_huff_lut(k_dc_luma_bits, k_dc_luma_val, &s_dc_y);
    build_huff_lut(k_dc_chroma_bits, k_dc_chroma_val, &s_dc_c);
    build_huff_lut(k_ac_luma_bits, k_ac_luma_val, &s_ac_y);
    build_huff_lut(k_ac_chroma_bits, k_ac_chroma_val, &s_ac_c);
    s_huff_ready = true;
}

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    uint32_t bitbuf;
    int bitcnt;
    bool overflow;
} bitw_t;

static inline void bw_byte(bitw_t *w, uint8_t b) {
    if (w->pos < w->cap) w->buf[w->pos++] = b;
    else w->overflow = true;
}

static inline void bw_bytes(bitw_t *w, const uint8_t *data, size_t n) {
    if (w->pos + n <= w->cap) {
        memcpy(w->buf + w->pos, data, n);
        w->pos += n;
    } else {
        w->overflow = true;
    }
}

static inline void bw_bits(bitw_t *w, uint16_t bits, int count) {
    w->bitbuf = (w->bitbuf << count) | (uint32_t)(bits & ((1u << count) - 1u));
    w->bitcnt += count;
    while (w->bitcnt >= 8) {
        w->bitcnt -= 8;
        uint8_t b = (uint8_t)((w->bitbuf >> w->bitcnt) & 0xFFu);
        bw_byte(w, b);
        if (b == 0xFF) bw_byte(w, 0x00);
    }
}

static void bw_flush(bitw_t *w) {
    if (w->bitcnt > 0) {
        bw_bits(w, 0x7F, 8 - w->bitcnt);
    }
}

/* Fast AAN 8x8 FDCT */
static void fdct_8x8(float *data) {
    for (int i = 0; i < 8; ++i) {
        float *r = data + i * 8;
        float t0 = r[0] + r[7], t7 = r[0] - r[7];
        float t1 = r[1] + r[6], t6 = r[1] - r[6];
        float t2 = r[2] + r[5], t5 = r[2] - r[5];
        float t3 = r[3] + r[4], t4 = r[3] - r[4];

        float t10 = t0 + t3, t13 = t0 - t3;
        float t11 = t1 + t2, t12 = t1 - t2;

        r[0] = t10 + t11;
        r[4] = t10 - t11;
        float z1 = (t12 + t13) * 0.707106781f;
        r[2] = t13 + z1;
        r[6] = t13 - z1;

        t10 = t4 + t5; t11 = t5 + t6; t12 = t6 + t7;
        float z5 = (t10 - t12) * 0.382683433f;
        float z2 = 0.541196100f * t10 + z5;
        float z4 = 1.306562965f * t12 + z5;
        float z3 = t11 * 0.707106781f;
        float z11 = t7 + z3, z13 = t7 - z3;
        r[5] = z13 + z2; r[3] = z13 - z2;
        r[1] = z11 + z4; r[7] = z11 - z4;
    }
    for (int i = 0; i < 8; ++i) {
        float *c = data + i;
        float t0 = c[0] + c[56], t7 = c[0] - c[56];
        float t1 = c[8] + c[48], t6 = c[8] - c[48];
        float t2 = c[16] + c[40], t5 = c[16] - c[40];
        float t3 = c[24] + c[32], t4 = c[24] - c[32];

        float t10 = t0 + t3, t13 = t0 - t3;
        float t11 = t1 + t2, t12 = t1 - t2;

        c[0]  = t10 + t11;
        c[32] = t10 - t11;
        float z1 = (t12 + t13) * 0.707106781f;
        c[16] = t13 + z1;
        c[48] = t13 - z1;

        t10 = t4 + t5; t11 = t5 + t6; t12 = t6 + t7;
        float z5 = (t10 - t12) * 0.382683433f;
        float z2 = 0.541196100f * t10 + z5;
        float z4 = 1.306562965f * t12 + z5;
        float z3 = t11 * 0.707106781f;
        float z11 = t7 + z3, z13 = t7 - z3;
        c[40] = z13 + z2; c[24] = z13 - z2;
        c[8]  = z11 + z4; c[56] = z11 - z4;
    }
}

static void encode_block(bitw_t *w, float block[64], const float fqt[64],
                         int *prev_dc, const huff_lut_t *dc_h, const huff_lut_t *ac_h) {
    fdct_8x8(block);
    int zz[64];
    for (int i = 0; i < 64; ++i) {
        float v = block[i] * fqt[i];
        zz[k_zigzag[i]] = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    }

    int diff = zz[0] - *prev_dc;
    *prev_dc = zz[0];
    if (diff == 0) {
        bw_bits(w, dc_h->code[0], dc_h->size[0]);
    } else {
        int a = diff < 0 ? -diff : diff;
        int nbits = 0;
        while (a > 0) { a >>= 1; nbits++; }
        if (nbits > 11) nbits = 11;
        uint16_t val = (uint16_t)(diff < 0 ? (diff - 1) : diff);
        bw_bits(w, dc_h->code[nbits], dc_h->size[nbits]);
        bw_bits(w, val, nbits);
    }

    int last_nz = 63;
    while (last_nz > 0 && zz[last_nz] == 0) last_nz--;
    for (int i = 1; i <= last_nz; ++i) {
        int run = 0;
        while (i <= last_nz && zz[i] == 0) {
            run++;
            i++;
            if (run == 16) {
                bw_bits(w, ac_h->code[0xF0], ac_h->size[0xF0]);
                run = 0;
            }
        }
        int v = zz[i];
        int a = v < 0 ? -v : v;
        int nbits = 0;
        while (a > 0) { a >>= 1; nbits++; }
        if (nbits > 10) nbits = 10;
        uint8_t sym = (uint8_t)((run << 4) | nbits);
        uint16_t code_val = (uint16_t)(v < 0 ? (v - 1) : v);
        bw_bits(w, ac_h->code[sym], ac_h->size[sym]);
        bw_bits(w, code_val, nbits);
    }
    if (last_nz < 63) {
        bw_bits(w, ac_h->code[0x00], ac_h->size[0x00]);
    }
}

static void write_dht(bitw_t *w, uint8_t tc_th, const uint8_t bits[16], const uint8_t *vals, int nvals) {
    uint16_t len = (uint16_t)(2 + 1 + 16 + nvals);
    bw_byte(w, 0xFF); bw_byte(w, 0xC4);
    bw_byte(w, (uint8_t)(len >> 8)); bw_byte(w, (uint8_t)(len & 0xFF));
    bw_byte(w, tc_th);
    bw_bytes(w, bits, 16);
    bw_bytes(w, vals, (size_t)nvals);
}

static bool encode_core(const uint16_t *rgb565, const uint8_t *rgb888,
                        int width, int height, int quality,
                        uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if ((!rgb565 && !rgb888) || !dst || dst_cap < 1024 || width <= 0 || height <= 0) return false;
    init_huff();

    if (quality < 10) quality = 10;
    if (quality > 95) quality = 95;
    int scale = (quality < 50) ? (5000 / quality) : (200 - quality * 2);

    static const float aan_sf[8] = {
        1.0f, 1.387039845f, 1.306562965f, 1.175875602f,
        1.0f, 0.785694958f, 0.541196100f, 0.275899379f
    };

    uint8_t qt_y[64], qt_c[64];
    float fqt_y[64], fqt_c[64];
    for (int i = 0; i < 64; ++i) {
        int qy = (k_std_luma_qt[i] * scale + 50) / 100;
        int qc = (k_std_chroma_qt[i] * scale + 50) / 100;
        if (qy < 1) qy = 1;
        if (qy > 255) qy = 255;
        if (qc < 1) qc = 1;
        if (qc > 255) qc = 255;
        qt_y[k_zigzag[i]] = (uint8_t)qy;
        qt_c[k_zigzag[i]] = (uint8_t)qc;
        int row = i >> 3, col = i & 7;
        float denom = 8.0f * aan_sf[row] * aan_sf[col];
        fqt_y[i] = 1.0f / (denom * (float)qy);
        fqt_c[i] = 1.0f / (denom * (float)qc);
    }

    bitw_t w;
    memset(&w, 0, sizeof(w));
    w.buf = dst;
    w.cap = dst_cap;

    /* SOI + APP0 JFIF */
    static const uint8_t hdr[] = {
        0xFF,0xD8,
        0xFF,0xE0,0x00,0x10,'J','F','I','F',0x00,0x01,0x01,0x00,0x00,0x01,0x00,0x01,0x00,0x00
    };
    bw_bytes(&w, hdr, sizeof(hdr));

    /* DQT Y & C */
    bw_byte(&w, 0xFF); bw_byte(&w, 0xDB); bw_byte(&w, 0x00); bw_byte(&w, 0x43); bw_byte(&w, 0x00);
    bw_bytes(&w, qt_y, 64);
    bw_byte(&w, 0xFF); bw_byte(&w, 0xDB); bw_byte(&w, 0x00); bw_byte(&w, 0x43); bw_byte(&w, 0x01);
    bw_bytes(&w, qt_c, 64);

    /* SOF0 (Baseline DCT, 3 components, 4:4:4) */
    uint8_t sof0[] = {
        0xFF,0xC0,0x00,0x11, 0x08,
        (uint8_t)((height >> 8) & 0xFF), (uint8_t)(height & 0xFF),
        (uint8_t)((width >> 8) & 0xFF),  (uint8_t)(width & 0xFF),
        0x03,
        0x01,0x11,0x00,
        0x02,0x11,0x01,
        0x03,0x11,0x01
    };
    bw_bytes(&w, sof0, sizeof(sof0));

    /* DHT */
    write_dht(&w, 0x00, k_dc_luma_bits, k_dc_luma_val, 12);
    write_dht(&w, 0x10, k_ac_luma_bits, k_ac_luma_val, 162);
    write_dht(&w, 0x01, k_dc_chroma_bits, k_dc_chroma_val, 12);
    write_dht(&w, 0x11, k_ac_chroma_bits, k_ac_chroma_val, 162);

    /* SOS */
    static const uint8_t sos[] = {
        0xFF,0xDA,0x00,0x0C, 0x03,
        0x01,0x00, 0x02,0x11, 0x03,0x11,
        0x00,0x3F,0x00
    };
    bw_bytes(&w, sos, sizeof(sos));

    int dc_y = 0, dc_cb = 0, dc_cr = 0;
    float Y[64], Cb[64], Cr[64];

    for (int by = 0; by < height && !w.overflow; by += 8) {
        for (int bx = 0; bx < width && !w.overflow; bx += 8) {
            for (int dy = 0; dy < 8; ++dy) {
                int y = (by + dy < height) ? (by + dy) : (height - 1);
                for (int dx = 0; dx < 8; ++dx) {
                    int x = (bx + dx < width) ? (bx + dx) : (width - 1);
                    float r, g, b;
                    if (rgb565) {
                        uint16_t p = rgb565[y * width + x];
                        r = (float)(((p >> 8) & 0xF8u) | ((p >> 13) & 0x07u));
                        g = (float)(((p >> 3) & 0xFCu) | ((p >> 9) & 0x03u));
                        b = (float)(((p << 3) & 0xF8u) | ((p >> 2) & 0x07u));
                    } else {
                        const uint8_t *px = rgb888 + (y * width + x) * 3;
                        r = (float)px[0]; g = (float)px[1]; b = (float)px[2];
                    }
                    int idx = dy * 8 + dx;
                    Y[idx]  =  0.299f * r + 0.587f * g + 0.114f * b - 128.0f;
                    Cb[idx] = -0.168736f * r - 0.331264f * g + 0.5f * b;
                    Cr[idx] =  0.5f * r - 0.418688f * g - 0.081312f * b;
                }
            }
            encode_block(&w, Y,  fqt_y, &dc_y,  &s_dc_y, &s_ac_y);
            encode_block(&w, Cb, fqt_c, &dc_cb, &s_dc_c, &s_ac_c);
            encode_block(&w, Cr, fqt_c, &dc_cr, &s_dc_c, &s_ac_c);
        }
    }

    bw_flush(&w);
    bw_byte(&w, 0xFF); bw_byte(&w, 0xD9); /* EOI */
    if (w.overflow) return false;
    if (out_len) *out_len = w.pos;
    return true;
}

bool k230_jpeg_encode_rgb565(const uint16_t *rgb565, int w, int h, int quality,
                             uint8_t *dst, size_t dst_cap, size_t *out_len) {
    return encode_core(rgb565, NULL, w, h, quality, dst, dst_cap, out_len);
}

bool k230_jpeg_encode_rgb888(const uint8_t *rgb888, int w, int h, int quality,
                             uint8_t *dst, size_t dst_cap, size_t *out_len) {
    return encode_core(NULL, rgb888, w, h, quality, dst, dst_cap, out_len);
}
