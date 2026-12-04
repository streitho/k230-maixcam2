#ifndef K230_TARGET

#include "k230_hal.h"
#include "k230_rvv_kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace k230m2 {

static IK230Hal *g_hal_inst = nullptr;

IK230Hal *get_global_k230_hal() { return g_hal_inst; }
void set_global_k230_hal(IK230Hal *hal) { g_hal_inst = hal; }

uint64_t monotonic_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

bool save_rgb565_ppm(const uint16_t *fb, int w, int h, const std::string &path) {
    if (!fb || w <= 0 || h <= 0) return false;
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::vector<uint8_t> rgb((size_t)w * (size_t)h * 3u);
    k230_rvv_rgb565_to_rgb888(fb, rgb.data(), w * h);
    std::fwrite(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
    return true;
}

class K230HostSimHal final : public IK230Hal {
public:
    bool init(int cam_w, int cam_h, int disp_w, int disp_h) override {
        cam_w_ = cam_w;
        cam_h_ = cam_h;
        disp_w_ = disp_w;
        disp_h_ = disp_h;
        last_fb_.assign((size_t)disp_w_ * (size_t)disp_h_, 0);
        std::printf("[HOST-SIM] MaixCAM2-K230 simulator initialized (%dx%d -> %dx%d)\n",
                    cam_w_, cam_h_, disp_w_, disp_h_);
        return true;
    }

    void shutdown() override {}

    bool capture_rgb888(std::vector<uint8_t> &out_rgb888, int &out_w, int &out_h) override {
        out_w = cam_w_;
        out_h = cam_h_;
        out_rgb888.resize((size_t)cam_w_ * (size_t)cam_h_ * 3u);

        const float t = (float)tick_ * 0.08f;
        const int pan_x = (int)(std::sin(t) * 28.0f);
        const int pan_y = (int)(std::cos(t * 0.7f) * 14.0f);

        /* Render rich synthetic lab scene: grid + high-contrast 3D cube + colored blobs + face-like oval */
        for (int y = 0; y < cam_h_; ++y) {
            uint8_t *row = out_rgb888.data() + (size_t)y * (size_t)cam_w_ * 3u;
            for (int x = 0; x < cam_w_; ++x) {
                uint8_t r = (uint8_t)(18 + (x * 28) / cam_w_);
                uint8_t g = (uint8_t)(24 + (y * 36) / cam_h_);
                uint8_t b = (uint8_t)(38 + ((x + y) * 24) / (cam_w_ + cam_h_));

                /* High-contrast geometric grid for 3D Vec3D SfM & line detection */
                int gx = (x + pan_x) & 63;
                int gy = (y + pan_y) & 63;
                if (gx < 2 || gy < 2) {
                    r = 70; g = 110; b = 150;
                }

                /* Red LAB blob */
                int dx1 = x - (140 + pan_x), dy1 = y - (150 + pan_y);
                if (dx1 * dx1 + dy1 * dy1 < 38 * 38) {
                    r = 230; g = 35; b = 40;
                }
                /* Green LAB blob */
                int dx2 = x - (480 - pan_x), dy2 = y - (330 + pan_y);
                if (dx2 * dx2 + dy2 * dy2 < 34 * 34) {
                    r = 30; g = 225; b = 75;
                }
                /* Bright white-bordered geometric box for edge/corner & SfM nodes */
                int bx = x - (240 + pan_x), by = y - (140 + pan_y);
                if (bx >= 0 && bx < 160 && by >= 0 && by < 160) {
                    if (bx < 4 || bx >= 156 || by < 4 || by >= 156 ||
                        std::abs(bx - by) < 3 || std::abs(bx + by - 160) < 3) {
                        r = 245; g = 245; b = 250;
                    } else if (bx > 36 && bx < 124 && by > 36 && by < 124) {
                        /* Warm face-tone oval inside */
                        r = 218; g = 166; b = 132;
                    }
                }

                row[x * 3 + 0] = r;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = b;
            }
        }
        ++tick_;
        return true;
    }

    bool present_rgb565(const uint16_t *fb_640x480, int w, int h) override {
        if (!fb_640x480 || w != disp_w_ || h != disp_h_) return false;
        std::memcpy(last_fb_.data(), fb_640x480, (size_t)w * (size_t)h * sizeof(uint16_t));
        return true;
    }

    void set_backlight(int pct) override { (void)pct; }

    TouchSample poll_touch() override {
        TouchSample s{};
        s.ts_us = monotonic_us();
        return s;
    }

    bool read_key_pressed() override { return false; }

    bool load_kmodel(const std::string &kmodel_path, int expected_in_w, int expected_in_h) override {
        active_kmodel_ = kmodel_path;
        kmodel_loaded_ = true;
        in_w_ = expected_in_w;
        in_h_ = expected_in_h;
        return true;
    }

    void unload_kmodel() override {
        kmodel_loaded_ = false;
        active_kmodel_.clear();
    }

    bool run_kpu_rgb565(const uint16_t *src_rgb565, int sw, int sh,
                        int in_w, int in_h, uint8_t pad_val, bool bgr,
                        KpuLetterbox &out_lb,
                        std::vector<KpuTensor> &out_tensors,
                        float &out_ai2d_ms, float &out_kpu_ms) override {
        if (!src_rgb565 || sw <= 0 || sh <= 0) return false;
        const uint64_t t0 = monotonic_us();
        std::vector<uint8_t> nchw((size_t)in_w * (size_t)in_h * 3u);
        float scale = 1.0f;
        int px = 0, py = 0;
        k230_rvv_letterbox_rgb565_to_nchw_u8(src_rgb565, sw, sh, in_w, in_h,
                                             pad_val, bgr, nchw.data(), &scale, &px, &py);
        out_lb = {sw, sh, in_w, in_h, scale, px, py};
        const uint64_t t1 = monotonic_us();
        out_ai2d_ms = (float)(t1 - t0) / 1000.0f;

        /* Emit deterministic YOLO-style synthetic tensor [1, 84, 128] for host CI verification */
        out_tensors.clear();
        KpuTensor t;
        t.name = "sim_output_0";
        const int N = 128;
        t.shape = {1, 84, N};
        t.data.assign(84 * N, 0.0f);
        auto put_det = [&](int col, float cx, float cy, float bw, float bh, int cls, float conf) {
            t.data[0 * N + col] = cx;
            t.data[1 * N + col] = cy;
            t.data[2 * N + col] = bw;
            t.data[3 * N + col] = bh;
            if (cls >= 0 && cls < 80) t.data[(4 + cls) * N + col] = conf;
        };
        put_det(0, (float)in_w * 0.50f, (float)in_h * 0.45f, (float)in_w * 0.28f, (float)in_h * 0.36f, 0, 0.91f);
        put_det(1, (float)in_w * 0.24f, (float)in_h * 0.34f, (float)in_w * 0.16f, (float)in_h * 0.18f, 32, 0.84f);
        out_tensors.push_back(std::move(t));

        out_kpu_ms = 2.4f;
        last_ai2d_ms_ = out_ai2d_ms;
        last_kpu_ms_ = out_kpu_ms;
        return true;
    }

    int uart_write(const uint8_t *data, size_t len) override { (void)data; return (int)len; }
    int uart_read(uint8_t *out, size_t max_len) override { (void)out; (void)max_len; return 0; }

    K230HalStats stats() const override {
        K230HalStats s;
        s.is_k230_hw = false;
        s.camera_ready = true;
        s.display_ready = true;
        s.kpu_loaded = kmodel_loaded_;
        s.ai2d_hw_active = false;
        s.last_ai2d_ms = last_ai2d_ms_;
        s.last_kpu_ms = last_kpu_ms_;
        s.active_kmodel = active_kmodel_;
        return s;
    }

    bool launch_canmv(const std::string &script_path) override {
        std::printf("[HOST-SIM] launch_canmv(%s)\n", script_path.c_str());
        return true;
    }

private:
    int cam_w_ = K230_CAM_W, cam_h_ = K230_CAM_H;
    int disp_w_ = K230_DISP_W, disp_h_ = K230_DISP_H;
    uint32_t tick_ = 0;
    std::vector<uint16_t> last_fb_;
    bool kmodel_loaded_ = false;
    std::string active_kmodel_;
    int in_w_ = 320, in_h_ = 320;
    float last_ai2d_ms_ = 0.0f, last_kpu_ms_ = 0.0f;
};

IK230Hal *create_k230_hal() { return new K230HostSimHal(); }

} // namespace k230m2

#endif // !K230_TARGET
