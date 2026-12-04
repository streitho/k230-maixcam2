#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace k230m2 {

constexpr int K230_DISP_W = 640;
constexpr int K230_DISP_H = 480;
constexpr int K230_CAM_W  = 640;
constexpr int K230_CAM_H  = 480;

enum class TouchEvType : uint8_t {
    None = 0,
    Up   = 1,
    Down = 2,
    Move = 3
};

struct TouchSample {
    int x = 0;
    int y = 0;
    bool pressed = false;
    TouchEvType ev = TouchEvType::None;
    uint64_t ts_us = 0;
};

struct KpuTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct KpuLetterbox {
    int src_w = 0, src_h = 0;
    int dst_w = 0, dst_h = 0;
    float scale = 1.0f;
    int pad_x = 0, pad_y = 0;
};

struct K230HalStats {
    bool is_k230_hw = false;
    bool camera_ready = false;
    bool display_ready = false;
    bool kpu_loaded = false;
    bool ai2d_hw_active = false;
    float last_ai2d_ms = 0.0f;
    float last_kpu_ms = 0.0f;
    std::string active_kmodel;
};

class IK230Hal {
public:
    virtual ~IK230Hal() = default;

    virtual bool init(int cam_w, int cam_h, int disp_w, int disp_h) = 0;
    virtual void shutdown() = 0;

    /* GC2093 MIPI-CSI2 640x480 RGB888 capture */
    virtual bool capture_rgb888(std::vector<uint8_t> &out_rgb888, int &out_w, int &out_h) = 0;

    /* Present 640x480 RGB565 frame to ST7701 MIPI-DSI OSD0 (hardware 90-deg GDMA rotation) */
    virtual bool present_rgb565(const uint16_t *fb_640x480, int w, int h) = 0;

    /* Backlight (0..100%) */
    virtual void set_backlight(int pct) = 0;

    /* Capacitive Touch (CST816 / FT6336) */
    virtual TouchSample poll_touch() = 0;

    /* Top-Right KEY GPIO 61 state (true when pressed) */
    virtual bool read_key_pressed() = 0;

    /* 6 TOPS KPU + Hardware AI2D */
    virtual bool load_kmodel(const std::string &kmodel_path, int expected_in_w, int expected_in_h) = 0;
    virtual void unload_kmodel() = 0;
    virtual bool run_kpu_rgb565(const uint16_t *src_rgb565, int sw, int sh,
                                int in_w, int in_h, uint8_t pad_val, bool bgr,
                                KpuLetterbox &out_lb,
                                std::vector<KpuTensor> &out_tensors,
                                float &out_ai2d_ms, float &out_kpu_ms) = 0;

    /* UART1 + Telemetry + Hybrid CanMV handoff */
    virtual int uart_write(const uint8_t *data, size_t len) = 0;
    virtual int uart_read(uint8_t *out, size_t max_len) = 0;
    virtual K230HalStats stats() const = 0;
    virtual bool launch_canmv(const std::string &script_path) = 0;
};

IK230Hal *create_k230_hal();
IK230Hal *get_global_k230_hal();
void set_global_k230_hal(IK230Hal *hal);
uint64_t monotonic_us();

/* Host testing helper: save RGB565 framebuffer to PPM image */
bool save_rgb565_ppm(const uint16_t *fb, int w, int h, const std::string &path);

} // namespace k230m2
