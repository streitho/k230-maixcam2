#include "maix_camera.h"
#include "maix_cv.h"
#include "maix_hw.h"
#include "../hal/k230_hal.h"
#include "../hal/k230_jpeg.h"
#include "../hal/k230_rvv_kernels.h"
#include "../net/maixvision_server.h"

#include "esp_timer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

std::mutex g_cam_mu;
std::mutex g_jpg_mu;

maix_cam_status_t g_st = {
    false, false, false,
    640, 480, 30.0f, 1.0f,
    16667, false, false,
    MAIX_CAM_SR_NONE, false, false, false,
    0, 0, 0,
    "Initializing", ""
};

static const float k_zoom_steps[] = {
    1.0f, 1.25f, 1.5f, 2.0f, 2.5f, 3.2f, 4.0f, 5.0f, 6.4f, 8.0f, 10.0f, 12.8f, 16.0f, 20.0f
};
static const int k_zoom_count = (int)(sizeof(k_zoom_steps) / sizeof(k_zoom_steps[0]));
int g_zoom_idx = 0;

static const uint32_t k_exp_steps_us[] = {
    250, 500, 1000, 2000, 4000, 8000, 10000, 16667, 20000, 33333, 50000, 100000, 200000, 500000
};
static const int k_exp_count = (int)(sizeof(k_exp_steps_us) / sizeof(k_exp_steps_us[0]));
int g_exp_idx = 7;

std::vector<uint8_t> g_raw640_rgb888;
std::vector<uint16_t> g_raw320_rgb565;
std::vector<uint8_t> g_latest_jpg;
int64_t g_last_fps_us = 0;
int g_fps_frames = 0;
FILE *g_rec_fp = nullptr;

int16_t g_cubic_lut[32][4];
bool g_cubic_ready = false;

void init_cubic_lut() {
    if (g_cubic_ready) return;
    for (int i = 0; i < 32; ++i) {
        float t = (float)i / 32.0f;
        float t2 = t * t, t3 = t2 * t;
        float w0 = -0.5f * t3 + t2 - 0.5f * t;
        float w1 =  1.5f * t3 - 2.5f * t2 + 1.0f;
        float w2 = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
        float w3 =  0.5f * t3 - 0.5f * t2;
        g_cubic_lut[i][0] = (int16_t)std::round(w0 * 256.0f);
        g_cubic_lut[i][1] = (int16_t)std::round(w1 * 256.0f);
        g_cubic_lut[i][2] = (int16_t)std::round(w2 * 256.0f);
        g_cubic_lut[i][3] = (int16_t)std::round(w3 * 256.0f);
    }
    g_cubic_ready = true;
}

static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* 2-Step AI Zoom Super-Resolution from full 640x480 GC2093 RGB888 -> 320x240 RGB565 */
void crop_zoom_sr_rgb888_to_rgb565(
    const uint8_t *src, int sw, int sh,
    uint16_t *dst, int dw, int dh,
    float zoom, maix_cam_sr_mode_t sr, bool hflip, bool vflip)
{
    if (zoom < 1.0f) zoom = 1.0f;
    if (zoom > 20.0f) zoom = 20.0f;

    if (zoom <= 1.01f && sw == dw * 2 && sh == dh * 2 && !hflip && !vflip && sr == MAIX_CAM_SR_NONE) {
        k230_rvv_downscale2x_rgb888_to_rgb565(src, sw, sh, dst);
        return;
    }

    init_cubic_lut();
    float cw = (float)sw / zoom;
    float ch = (float)sh / zoom;
    float ox = ((float)sw - cw) * 0.5f;
    float oy = ((float)sh - ch) * 0.5f;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < dh; ++y) {
        float sy = oy + ((float)(vflip ? (dh - 1 - y) : y) + 0.5f) * ch / (float)dh - 0.5f;
        int y0 = clampi((int)std::floor(sy), 0, sh - 1);
        float fy = sy - (float)y0;
        int iy = clampi((int)(fy * 32.0f), 0, 31);
        uint16_t *drow = dst + y * dw;

        for (int x = 0; x < dw; ++x) {
            float sx = ox + ((float)(hflip ? (dw - 1 - x) : x) + 0.5f) * cw / (float)dw - 0.5f;
            int x0 = clampi((int)std::floor(sx), 0, sw - 1);

            int r = 0, g = 0, b = 0;
            if (sr == MAIX_CAM_SR_HQ && zoom > 1.2f) {
                /* Step 2: Catmull-Rom 4x4 bicubic + edge-directed residual detail */
                float fx = sx - (float)x0;
                int ix = clampi((int)(fx * 32.0f), 0, 31);
                int acc_r = 0, acc_g = 0, acc_b = 0;
                for (int ky = -1; ky <= 2; ++ky) {
                    int py = clampi(y0 + ky, 0, sh - 1);
                    int wy = g_cubic_lut[iy][ky + 1];
                    const uint8_t *srow = src + py * sw * 3;
                    int rr = 0, gg = 0, bb = 0;
                    for (int kx = -1; kx <= 2; ++kx) {
                        int px = clampi(x0 + kx, 0, sw - 1);
                        int wx = g_cubic_lut[ix][kx + 1];
                        rr += srow[px * 3 + 0] * wx;
                        gg += srow[px * 3 + 1] * wx;
                        bb += srow[px * 3 + 2] * wx;
                    }
                    acc_r += (rr >> 8) * wy;
                    acc_g += (gg >> 8) * wy;
                    acc_b += (bb >> 8) * wy;
                }
                r = clampi(acc_r >> 8, 0, 255);
                g = clampi(acc_g >> 8, 0, 255);
                b = clampi(acc_b >> 8, 0, 255);
            } else if (sr == MAIX_CAM_SR_FAST && zoom > 1.05f) {
                /* Step 1: Bilinear interpolation */
                int x1 = clampi(x0 + 1, 0, sw - 1);
                int y1 = clampi(y0 + 1, 0, sh - 1);
                int fx = clampi((int)((sx - (float)x0) * 256.0f), 0, 256);
                int fy_i = clampi((int)(fy * 256.0f), 0, 256);
                const uint8_t *p00 = src + (y0 * sw + x0) * 3;
                const uint8_t *p10 = src + (y0 * sw + x1) * 3;
                const uint8_t *p01 = src + (y1 * sw + x0) * 3;
                const uint8_t *p11 = src + (y1 * sw + x1) * 3;
                int w00 = (256 - fx) * (256 - fy_i);
                int w10 = fx * (256 - fy_i);
                int w01 = (256 - fx) * fy_i;
                int w11 = fx * fy_i;
                r = (p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) >> 16;
                g = (p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) >> 16;
                b = (p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) >> 16;
            } else {
                const uint8_t *p = src + (y0 * sw + x0) * 3;
                r = p[0]; g = p[1]; b = p[2];
            }
            drow[x] = (uint16_t)(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
        }
    }

    /* Inline unsharp edge-residual boost for FAST & HQ AI SR */
    if (sr != MAIX_CAM_SR_NONE && zoom > 1.2f) {
        std::vector<uint16_t> tmp(dst, dst + dw * dh);
        const int gain = (sr == MAIX_CAM_SR_HQ) ? 3 : 2;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int y = 1; y < dh - 1; ++y) {
            for (int x = 1; x < dw - 1; ++x) {
                uint16_t c = tmp[y * dw + x];
                uint16_t l = tmp[y * dw + x - 1], r = tmp[y * dw + x + 1];
                uint16_t u = tmp[(y - 1) * dw + x], d = tmp[(y + 1) * dw + x];
                int cr = (c >> 11) & 31, cg = (c >> 5) & 63, cb = c & 31;
                int ar = (((l >> 11) & 31) + ((r >> 11) & 31) + ((u >> 11) & 31) + ((d >> 11) & 31)) >> 2;
                int ag = (((l >> 5) & 63) + ((r >> 5) & 63) + ((u >> 5) & 63) + ((d >> 5) & 63)) >> 2;
                int ab = ((l & 31) + (r & 31) + (u & 31) + (d & 31)) >> 2;
                int nr = clampi(cr + ((cr - ar) * gain) / 4, 0, 31);
                int ng = clampi(cg + ((cg - ag) * gain) / 4, 0, 63);
                int nb = clampi(cb + ((cb - ab) * gain) / 4, 0, 31);
                dst[y * dw + x] = (uint16_t)((nr << 11) | (ng << 5) | nb);
            }
        }
    }
}

} // namespace

extern "C" {

esp_err_t maix_cam_init(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_raw320_rgb565.assign(MAIX_CAM_W * MAIX_CAM_H, 0);
    g_latest_jpg.reserve(128 * 1024);
    g_st.initialized = true;
    g_st.streaming = true;
    g_st.sensor_w = 640;
    g_st.sensor_h = 480;
    std::snprintf(g_st.status, sizeof(g_st.status), "GC2093 MIPI-CSI2 Active");
    g_last_fps_us = esp_timer_get_time();
    return ESP_OK;
}

void maix_cam_get_status(maix_cam_status_t *out) {
    if (!out) return;
    std::lock_guard<std::mutex> lk(g_cam_mu);
    *out = g_st;
}

void maix_cam_set_zoom(float zoom) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    if (zoom < 1.0f) zoom = 1.0f;
    if (zoom > 20.0f) zoom = 20.0f;
    g_st.zoom = zoom;
    int best = 0;
    float bd = 999.0f;
    for (int i = 0; i < k_zoom_count; ++i) {
        float d = std::fabs(k_zoom_steps[i] - zoom);
        if (d < bd) { bd = d; best = i; }
    }
    g_zoom_idx = best;
}

void maix_cam_zoom_step(int delta) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_zoom_idx = clampi(g_zoom_idx + delta, 0, k_zoom_count - 1);
    g_st.zoom = k_zoom_steps[g_zoom_idx];
}

float maix_cam_get_zoom(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    return g_st.zoom;
}

void maix_cam_exposure_step(int delta) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_exp_idx = clampi(g_exp_idx + delta, 0, k_exp_count - 1);
    g_st.exposure_us = k_exp_steps_us[g_exp_idx];
    g_st.exp_manual = true;
}

void maix_cam_exposure_auto_eval(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_st.exp_manual = false;
    g_st.exp_evaluating = false;
    g_st.exposure_us = 16667;
    g_exp_idx = 7;
}

uint32_t maix_cam_get_exposure_us(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    return g_st.exposure_us;
}

bool maix_cam_is_exposure_evaluating(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    return g_st.exp_evaluating;
}

void maix_cam_format_exposure(uint32_t us, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    if (us == 0) us = 16667;
    if (us < 500000u) {
        uint32_t denom = (1000000u + us / 2u) / us;
        std::snprintf(out, out_cap, "1/%us", denom);
    } else {
        std::snprintf(out, out_cap, "%.2fs", (float)us / 1e6f);
    }
}

void maix_cam_set_sr_mode(maix_cam_sr_mode_t mode) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_st.sr_mode = (maix_cam_sr_mode_t)((int)mode % MAIX_CAM_SR_COUNT);
}

maix_cam_sr_mode_t maix_cam_get_sr_mode(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    return g_st.sr_mode;
}

const char *maix_cam_sr_mode_name(maix_cam_sr_mode_t mode) {
    switch (mode) {
        case MAIX_CAM_SR_FAST: return "FAST";
        case MAIX_CAM_SR_HQ:   return "HQ";
        default:               return "OFF";
    }
}

void maix_cam_set_xor_contrast(bool enable) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_st.xor_contrast = enable;
}

bool maix_cam_get_xor_contrast(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    return g_st.xor_contrast;
}

void maix_cam_set_flip(bool hflip, bool vflip) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    g_st.hflip = hflip;
    g_st.vflip = vflip;
}

bool maix_cam_read_rgb565(uint16_t *dst, uint16_t w, uint16_t h, uint32_t timeout_ms) {
    (void)timeout_ms;
    if (!dst || w == 0 || h == 0) return false;
    auto *hal = k230m2::get_global_k230_hal();
    if (!hal) return false;

    int sw = 0, sh = 0;
    std::vector<uint8_t> rgb;
    if (!hal->capture_rgb888(rgb, sw, sh)) return false;

    float zoom;
    maix_cam_sr_mode_t sr;
    bool xor_c, hf, vf;
    {
        std::lock_guard<std::mutex> lk(g_cam_mu);
        zoom = g_st.zoom;
        sr = g_st.sr_mode;
        xor_c = g_st.xor_contrast;
        hf = g_st.hflip;
        vf = g_st.vflip;
        g_st.sensor_w = (uint16_t)sw;
        g_st.sensor_h = (uint16_t)sh;
        g_st.frame_count++;
        g_fps_frames++;
        int64_t now = esp_timer_get_time();
        if (now - g_last_fps_us >= 500000LL) {
            g_st.fps = (float)g_fps_frames * 1e6f / (float)(now - g_last_fps_us);
            g_fps_frames = 0;
            g_last_fps_us = now;
        }
    }

    crop_zoom_sr_rgb888_to_rgb565(rgb.data(), sw, sh, dst, w, h, zoom, sr, hf, vf);
    if (xor_c) {
        k230_rvv_xor_contrast_rgb565(dst, w, h);
    }
    return true;
}

bool maix_cam_encode_jpeg_buf(const uint16_t *rgb565, uint16_t w, uint16_t h,
                              uint8_t quality, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    return k230_jpeg_encode_rgb565(rgb565, w, h, quality, dst, dst_cap, out_len);
}

void maix_cam_publish_display_frame(const uint16_t *rgb565, uint16_t w, uint16_t h) {
    if (!rgb565 || w == 0 || h == 0) return;
    std::vector<uint8_t> jpg(192 * 1024);
    size_t jlen = 0;
    if (!k230_jpeg_encode_rgb565(rgb565, w, h, 75, jpg.data(), jpg.size(), &jlen) || jlen == 0) {
        return;
    }
    jpg.resize(jlen);

    {
        std::lock_guard<std::mutex> lk(g_jpg_mu);
        g_latest_jpg = jpg;
        if (g_rec_fp) {
            std::fwrite(jpg.data(), 1, jpg.size(), g_rec_fp);
            std::lock_guard<std::mutex> clk(g_cam_mu);
            g_st.rec_frames++;
        }
    }

    /* Stream live JPEG directly to any connected Sipeed MaixVision Desktop IDE client */
    maixvision_broadcast_jpeg(jpg.data(), jpg.size());
}

bool maix_cam_get_latest_jpeg(uint8_t *dst, size_t dst_cap, size_t *out_len) {
    std::lock_guard<std::mutex> lk(g_jpg_mu);
    if (g_latest_jpg.empty() || !dst || dst_cap < g_latest_jpg.size()) return false;
    std::memcpy(dst, g_latest_jpg.data(), g_latest_jpg.size());
    if (out_len) *out_len = g_latest_jpg.size();
    return true;
}

esp_err_t maix_cam_capture_photo(char *out_path, size_t out_path_len) {
    std::vector<uint8_t> jpg;
    {
        std::lock_guard<std::mutex> lk(g_jpg_mu);
        jpg = g_latest_jpg;
    }
    if (jpg.empty()) return ESP_FAIL;

    char path[224];
    {
        std::lock_guard<std::mutex> lk(g_cam_mu);
        g_st.photo_count++;
        std::snprintf(path, sizeof(path), "%s/captures/pic_%04u.jpg",
                      maix_hw_storage_root(), g_st.photo_count);
        std::snprintf(g_st.last_file, sizeof(g_st.last_file), "%s", path);
    }
    FILE *f = std::fopen(path, "wb");
    if (!f) return ESP_FAIL;
    std::fwrite(jpg.data(), 1, jpg.size(), f);
    std::fclose(f);
    if (out_path && out_path_len > 0) std::snprintf(out_path, out_path_len, "%s", path);
    return ESP_OK;
}

esp_err_t maix_cam_record_toggle(char *out_path, size_t out_path_len) {
    std::lock_guard<std::mutex> lk(g_jpg_mu);
    std::lock_guard<std::mutex> clk(g_cam_mu);
    if (g_rec_fp) {
        std::fclose(g_rec_fp);
        g_rec_fp = nullptr;
        g_st.recording = false;
        if (out_path && out_path_len > 0) std::snprintf(out_path, out_path_len, "%s", g_st.last_file);
        return ESP_OK;
    }
    static uint32_t vid_idx = 0;
    ++vid_idx;
    char path[224];
    std::snprintf(path, sizeof(path), "%s/captures/rec_%04u.mjpeg", maix_hw_storage_root(), vid_idx);
    g_rec_fp = std::fopen(path, "wb");
    if (!g_rec_fp) return ESP_FAIL;
    g_st.recording = true;
    g_st.rec_frames = 0;
    std::snprintf(g_st.last_file, sizeof(g_st.last_file), "%s", path);
    if (out_path && out_path_len > 0) std::snprintf(out_path, out_path_len, "%s", path);
    return ESP_OK;
}

bool maix_cam_is_recording(void) {
    std::lock_guard<std::mutex> lk(g_cam_mu);
    return g_st.recording;
}

} // extern "C"
