#ifdef K230_TARGET

#include "k230_hal.h"
#include "k230_rvv_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <unistd.h>

/* Kendryte K230 RT-Smart MPP + Display Framework + nncase 2.11 KPU/AI2D */
#include <nncase/functional/ai2d/ai2d_builder.h>
#include <nncase/runtime/interpreter.h>
#include <nncase/runtime/runtime_op_utility.h>

#include "k_connector_comm.h"
#include "k_gsdma_comm.h"
#include "k_vb_comm.h"
#include "k_vicap_comm.h"
#include "k_vo_comm.h"
#include "kd_display.h"
#include "mpi_sys_api.h"
#include "mpi_vb_api.h"
#include "mpi_vicap_api.h"
#include "mpi_vo_api.h"

#define ALIGN_UP(x, a) (((x) + ((a) - 1)) & ~((a) - 1))

namespace k230m2 {

using namespace nncase;
using namespace nncase::runtime;
using namespace nncase::runtime::k230;
using namespace nncase::F::k230;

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

class K230TargetHal final : public IK230Hal {
public:
    bool init(int cam_w, int cam_h, int disp_w, int disp_h) override {
        cam_w_ = cam_w;
        cam_h_ = cam_h;
        disp_w_ = disp_w;
        disp_h_ = disp_h;

        /* 1. Initialize ST7701 480x640 MIPI-DSI with 90-degree hardware GDMA rotation -> 640x480 */
        if (kd_display_init_ex(ST7701_480_640_DSI_V1, 0, 0, GDMA_ROTATE_DEGREE_90, 60) == 0) {
            display_inited_ = true;
        } else {
            std::fprintf(stderr, "[K230HAL] kd_display_init_ex ST7701 failed (continuing headless)\n");
        }

        /* 2. Initialize Video Buffer (VB) pools in 1 GB LPDDR4 */
        k_vb_config vb_cfg{};
        vb_cfg.max_pool_cnt = 10;
        vb_cfg.comm_pool[0].blk_cnt  = 6;
        vb_cfg.comm_pool[0].blk_size = ALIGN_UP((k_u64)cam_w_ * cam_h_ * 3 + 4096, 0x1000);
        vb_cfg.comm_pool[0].mode     = VB_REMAP_MODE_NOCACHE;
        vb_cfg.comm_pool[1].blk_cnt  = 4;
        vb_cfg.comm_pool[1].blk_size = ALIGN_UP((k_u64)disp_w_ * disp_h_ * 2 + 4096, 0x1000);
        vb_cfg.comm_pool[1].mode     = VB_REMAP_MODE_NOCACHE;

        if (kd_mpi_vb_set_config(&vb_cfg) == 0 && kd_mpi_vb_init() == 0) {
            vb_inited_ = true;
        } else {
            std::fprintf(stderr, "[K230HAL] VB init failed\n");
        }

        /* 3. Allocate double-buffered 640x480 RGB565 OSD0 framebuffers for ST7701 */
        if (display_inited_ && vb_inited_) {
            bool ok = true;
            for (int i = 0; i < 2; ++i) {
                k_vb_pool_config pcfg{};
                pcfg.blk_cnt  = 1;
                pcfg.blk_size = ALIGN_UP((k_u32)disp_w_ * disp_h_ * 2 + 4096, 0x1000);
                pcfg.mode     = VB_REMAP_MODE_NOCACHE;
                osd_fb_[i].pool_id = kd_mpi_vb_create_pool(&pcfg);
                if (osd_fb_[i].pool_id < 0) { ok = false; break; }
                osd_fb_[i].size = pcfg.blk_size;
                osd_fb_[i].blk = kd_mpi_vb_get_block(osd_fb_[i].pool_id, osd_fb_[i].size, NULL);
                if (osd_fb_[i].blk == VB_INVALID_HANDLE) { ok = false; break; }
                osd_fb_[i].phys = kd_mpi_vb_handle_to_phyaddr(osd_fb_[i].blk);
                osd_fb_[i].vaddr = (uint16_t *)kd_mpi_sys_mmap(osd_fb_[i].phys, osd_fb_[i].size);
                if (!osd_fb_[i].vaddr) { ok = false; break; }
                std::memset(osd_fb_[i].vaddr, 0, (size_t)disp_w_ * disp_h_ * 2);
            }
            if (ok &&
                kd_display_layer_configure_ex(K_VO_LAYER_OSD0, PIXEL_FORMAT_RGB_565,
                                              (k_u32)disp_w_, (k_u32)disp_h_,
                                              0, 0, 255, GDMA_ROTATE_NONE, 2, 0) == 0 &&
                kd_display_layer_enable(K_VO_LAYER_OSD0) == 0) {
                display_ready_ = true;
            }
        }

        /* 4. Configure GC2093 MIPI-CSI2 camera (CSI2 / i2c4 / Reset GPIO 62) */
        if (vb_inited_) {
            k_vicap_dev_attr dev_attr{};
            k_vicap_sensor_info sensor_info{};
            sensor_info.sensor_type = GC2093_MIPI_CSI2_1920X1080_30FPS_10BIT_LINEAR;
            if (kd_mpi_vicap_get_sensor_info(sensor_info.sensor_type, &sensor_info) == 0) {
                dev_attr.acq_win.width  = sensor_info.width;
                dev_attr.acq_win.height = sensor_info.height;
                dev_attr.mode = VICAP_WORK_ONLINE_MODE;
                dev_attr.pipe_ctrl.bits.ae_enable = 1;
                dev_attr.pipe_ctrl.bits.awb_enable = 1;
                dev_attr.pipe_ctrl.bits.dnr3_enable = 1;
                dev_attr.sensor_info = sensor_info;
                kd_mpi_vicap_set_dev_attr(VICAP_DEV_ID_0, dev_attr);

                k_vicap_chn_attr chn_attr{};
                chn_attr.out_win.width  = (k_u32)cam_w_;
                chn_attr.out_win.height = (k_u32)cam_h_;
                chn_attr.crop_win       = dev_attr.acq_win;
                chn_attr.scale_win      = chn_attr.out_win;
                chn_attr.pix_format     = PIXEL_FORMAT_RGB_888;
                chn_attr.buffer_num     = 4;
                chn_attr.buffer_size    = (k_u32)(cam_w_ * cam_h_ * 3);
                kd_mpi_vicap_set_chn_attr(VICAP_DEV_ID_0, VICAP_CHN_ID_0, chn_attr);

                if (kd_mpi_vicap_init(VICAP_DEV_ID_0) == 0 &&
                    kd_mpi_vicap_start_stream(VICAP_DEV_ID_0) == 0) {
                    camera_ready_ = true;
                }
            }
        }

        /* 5. Open Touch & UART1 */
        touch_fd_ = ::open("/dev/touch0", O_RDONLY | O_NONBLOCK);
        uart_fd_  = ::open("/dev/uart1", O_RDWR | O_NOCTTY | O_NONBLOCK);

        std::printf("[K230HAL] MaixCAM2-K230 ready: cam=%dx%d(%d) disp=%dx%d(%d) touch_fd=%d\n",
                    cam_w_, cam_h_, camera_ready_ ? 1 : 0,
                    disp_w_, disp_h_, display_ready_ ? 1 : 0, touch_fd_);
        return true;
    }

    void shutdown() override {
        unload_kmodel();
        if (camera_ready_) {
            kd_mpi_vicap_stop_stream(VICAP_DEV_ID_0);
            kd_mpi_vicap_deinit(VICAP_DEV_ID_0);
            camera_ready_ = false;
        }
        if (display_ready_) {
            kd_display_layer_disable(K_VO_LAYER_OSD0);
            display_ready_ = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (osd_fb_[i].vaddr) {
                kd_mpi_sys_munmap(osd_fb_[i].vaddr, osd_fb_[i].size);
                osd_fb_[i].vaddr = nullptr;
            }
            if (osd_fb_[i].blk != VB_INVALID_HANDLE) {
                kd_mpi_vb_release_block(osd_fb_[i].blk);
                osd_fb_[i].blk = VB_INVALID_HANDLE;
            }
            if (osd_fb_[i].pool_id >= 0) {
                kd_mpi_vb_destory_pool(osd_fb_[i].pool_id);
                osd_fb_[i].pool_id = -1;
            }
        }
        if (touch_fd_ >= 0) { ::close(touch_fd_); touch_fd_ = -1; }
        if (uart_fd_ >= 0)  { ::close(uart_fd_);  uart_fd_ = -1; }
        if (vb_inited_) { kd_mpi_vb_exit(); vb_inited_ = false; }
        if (display_inited_) { kd_display_deinit(); display_inited_ = false; }
    }

    bool capture_rgb888(std::vector<uint8_t> &out_rgb888, int &out_w, int &out_h) override {
        if (!camera_ready_) return false;
        k_video_frame_info vf{};
        if (kd_mpi_vicap_dump_frame(VICAP_DEV_ID_0, VICAP_CHN_ID_0,
                                    VICAP_DUMP_RGB, &vf, 1000) != 0) {
            return false;
        }
        const size_t nbytes = (size_t)cam_w_ * (size_t)cam_h_ * 3u;
        void *vaddr = kd_mpi_sys_mmap_cached(vf.v_frame.phys_addr[0], nbytes);
        if (!vaddr) {
            kd_mpi_vicap_dump_release(VICAP_DEV_ID_0, VICAP_CHN_ID_0, &vf);
            return false;
        }
        out_w = cam_w_;
        out_h = cam_h_;
        out_rgb888.resize(nbytes);
        std::memcpy(out_rgb888.data(), vaddr, nbytes);
        kd_mpi_sys_munmap(vaddr, nbytes);
        kd_mpi_vicap_dump_release(VICAP_DEV_ID_0, VICAP_CHN_ID_0, &vf);
        return true;
    }

    bool present_rgb565(const uint16_t *fb_640x480, int w, int h) override {
        if (!display_ready_ || !fb_640x480 || w != disp_w_ || h != disp_h_) return false;
        OsdBuf &buf = osd_fb_[osd_idx_];
        std::memcpy(buf.vaddr, fb_640x480, (size_t)w * (size_t)h * 2u);

        k_video_frame_info vf{};
        vf.mod_id               = K_ID_VO;
        vf.pool_id              = buf.pool_id;
        vf.v_frame.width        = (k_u32)w;
        vf.v_frame.height       = (k_u32)h;
        vf.v_frame.pixel_format = PIXEL_FORMAT_RGB_565;
        vf.v_frame.stride[0]    = (k_u32)(w * 2);
        vf.v_frame.phys_addr[0] = buf.phys;
        kd_display_layer_push_frame(K_VO_LAYER_OSD0, &vf);
        osd_idx_ ^= 1;
        return true;
    }

    void set_backlight(int pct) override {
        if (!display_inited_) return;
        if (pct < 0) pct = 0;
        if (pct > 100) pct = 100;
        kd_display_control_backlight(0, pct);
    }

    TouchSample poll_touch() override {
        TouchSample ev{};
        ev.ts_us = monotonic_us();
        if (touch_fd_ < 0) return ev;

        struct RtTouchData {
            uint8_t  event;
            uint8_t  track_id;
            uint8_t  width;
            uint16_t x_coordinate;
            uint16_t y_coordinate;
            uint64_t timestamp;
        } raw{};

        bool got_down = false, got_move = false, got_up = false;
        for (int i = 0; i < 32; ++i) {
            if (::read(touch_fd_, &raw, sizeof(raw)) != (ssize_t)sizeof(raw)) break;
            if (raw.event == (uint8_t)TouchEvType::Down) {
                touch_down_ = true; got_down = true;
                last_tx_ = raw.x_coordinate; last_ty_ = raw.y_coordinate;
            } else if (raw.event == (uint8_t)TouchEvType::Move) {
                touch_down_ = true; got_move = true;
                last_tx_ = raw.x_coordinate; last_ty_ = raw.y_coordinate;
            } else if (raw.event == (uint8_t)TouchEvType::Up) {
                touch_down_ = false; got_up = true;
            }
        }
        ev.x = last_tx_; ev.y = last_ty_;
        if (got_down) { ev.ev = TouchEvType::Down; ev.pressed = true; }
        else if (got_up && !touch_down_) { ev.ev = TouchEvType::Up; ev.pressed = false; }
        else if (touch_down_ || got_move) { ev.ev = TouchEvType::Move; ev.pressed = true; }
        return ev;
    }

    bool read_key_pressed() override {
        return false;
    }

    bool load_kmodel(const std::string &kmodel_path, int expected_in_w, int expected_in_h) override {
        std::lock_guard<std::mutex> lk(kpu_mu_);
        unload_kmodel_locked();
        std::ifstream ifs(kmodel_path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "[K230KPU] Cannot open %s\n", kmodel_path.c_str());
            return false;
        }
        auto res = interp_.load_model(ifs);
        if (res.is_err()) {
            std::fprintf(stderr, "[K230KPU] nncase load_model failed: %s\n", kmodel_path.c_str());
            return false;
        }
        kmodel_loaded_ = true;
        active_kmodel_ = kmodel_path;
        model_in_w_ = expected_in_w;
        model_in_h_ = expected_in_h;
        ai2d_configured_ = false;
        std::printf("[K230KPU] Loaded %s (in=%zu out=%zu)\n",
                    kmodel_path.c_str(), interp_.inputs_size(), interp_.outputs_size());
        return true;
    }

    void unload_kmodel() override {
        std::lock_guard<std::mutex> lk(kpu_mu_);
        unload_kmodel_locked();
    }

    bool run_kpu_rgb565(const uint16_t *src_rgb565, int sw, int sh,
                        int in_w, int in_h, uint8_t pad_val, bool bgr,
                        KpuLetterbox &out_lb,
                        std::vector<KpuTensor> &out_tensors,
                        float &out_ai2d_ms, float &out_kpu_ms) override {
        std::lock_guard<std::mutex> lk(kpu_mu_);
        if (!kmodel_loaded_ || !src_rgb565 || sw <= 0 || sh <= 0) return false;

        const uint64_t t0 = monotonic_us();
        auto input_desc  = interp_.input_desc(0);
        auto input_shape = interp_.input_shape(0);

        int target_h = in_h;
        int target_w = in_w;
        if (input_shape.size() == 4) {
            if (input_shape[1] == 3) {
                target_h = (int)input_shape[2];
                target_w = (int)input_shape[3];
            } else if (input_shape[3] == 3) {
                target_h = (int)input_shape[1];
                target_w = (int)input_shape[2];
            }
        }
        if (target_w <= 0) target_w = in_w;
        if (target_h <= 0) target_h = in_h;

        auto in_tensor = host_runtime_tensor::create(
            input_desc.datatype, input_shape, hrt::pool_shared).expect("create input tensor");

        /* Hardware AI2D path for standard NCHW uint8 models */
        bool used_hw_ai2d = false;
        if (input_shape.size() == 4 && input_shape[1] == 3 &&
            input_desc.datatype == dt_uint8 && !bgr) {
            float sx = (float)target_w / (float)sw;
            float sy = (float)target_h / (float)sh;
            float scale = (sx < sy) ? sx : sy;
            int nw = (int)std::round((float)sw * scale);
            int nh = (int)std::round((float)sh * scale);
            int px = (target_w - nw) / 2;
            int py = (target_h - nh) / 2;
            out_lb = {sw, sh, target_w, target_h, scale, px, py};

            if (!ai2d_configured_ || ai2d_sw_ != sw || ai2d_sh_ != sh ||
                ai2d_dw_ != target_w || ai2d_dh_ != target_h || ai2d_pad_ != pad_val) {
                ai2d_datatype_t dtype{ai2d_format::NCHW_FMT, ai2d_format::NCHW_FMT, dt_uint8, dt_uint8};
                ai2d_crop_param_t crop{false, 0, 0, 0, 0};
                ai2d_shift_param_t shift{false, 0};
                ai2d_pad_param_t pad{true, {{0, 0}, {0, 0}, {py, target_h - nh - py}, {px, target_w - nw - px}},
                                     ai2d_pad_mode::constant, {pad_val, pad_val, pad_val}};
                ai2d_resize_param_t resize{true, ai2d_interp_method::tf_bilinear, ai2d_interp_mode::half_pixel};
                ai2d_affine_param_t affine{false, ai2d_interp_method::cv2_bilinear, 0, 0, 127, 1, {0.5f,0.1f,0,0.1f,0.5f,0}};

                dims_t in_dims{1, 3, (size_t)sh, (size_t)sw};
                dims_t out_dims{1, 3, (size_t)target_h, (size_t)target_w};
                ai2d_builder_.reset(new ai2d_builder(in_dims, out_dims, dtype, crop, shift, pad, resize, affine));
                if (!ai2d_builder_->build_schedule().is_err()) {
                    ai2d_in_tensor_ = host_runtime_tensor::create(dt_uint8, in_dims, hrt::pool_shared).expect("ai2d in");
                    ai2d_configured_ = true;
                    ai2d_sw_ = sw; ai2d_sh_ = sh; ai2d_dw_ = target_w; ai2d_dh_ = target_h; ai2d_pad_ = pad_val;
                } else {
                    ai2d_builder_.reset();
                    ai2d_configured_ = false;
                }
            }

            if (ai2d_configured_ && ai2d_builder_) {
                auto mapped = hrt::map(ai2d_in_tensor_, map_write).expect("map ai2d in");
                uint8_t *dst_p = reinterpret_cast<uint8_t *>(mapped.buffer().data());
                const size_t plane = (size_t)sw * (size_t)sh;
                uint8_t *r_p = dst_p;
                uint8_t *g_p = dst_p + plane;
                uint8_t *b_p = dst_p + plane * 2u;
                for (size_t i = 0; i < plane; ++i) {
                    uint16_t p = src_rgb565[i];
                    r_p[i] = (uint8_t)(((p >> 8) & 0xF8u) | ((p >> 13) & 0x07u));
                    g_p[i] = (uint8_t)(((p >> 3) & 0xFCu) | ((p >> 9) & 0x03u));
                    b_p[i] = (uint8_t)(((p << 3) & 0xF8u) | ((p >> 2) & 0x07u));
                }
                hrt::sync(ai2d_in_tensor_, sync_op_t::sync_write_back, true).expect("sync ai2d in");
                if (!ai2d_builder_->invoke(ai2d_in_tensor_, in_tensor).is_err()) {
                    used_hw_ai2d = true;
                    ai2d_hw_active_ = true;
                }
            }
        }

        /* Fallback: RVV + OpenMP parallel letterbox into KPU shared tensor */
        if (!used_hw_ai2d) {
            ai2d_hw_active_ = false;
            std::vector<uint8_t> nchw((size_t)target_w * (size_t)target_h * 3u);
            float scale = 1.0f;
            int px = 0, py = 0;
            k230_rvv_letterbox_rgb565_to_nchw_u8(src_rgb565, sw, sh, target_w, target_h,
                                                 pad_val, bgr, nchw.data(), &scale, &px, &py);
            out_lb = {sw, sh, target_w, target_h, scale, px, py};
            auto mapped = hrt::map(in_tensor, map_write).expect("map input");
            std::memcpy(mapped.buffer().data(), nchw.data(),
                        std::min(mapped.buffer().size_bytes(), nchw.size()));
            hrt::sync(in_tensor, sync_op_t::sync_write_back, true).expect("sync input");
        }

        interp_.input_tensor(0, in_tensor).expect("set input tensor");
        const uint64_t t1 = monotonic_us();
        out_ai2d_ms = (float)(t1 - t0) / 1000.0f;

        auto run_res = interp_.run();
        const uint64_t t2 = monotonic_us();
        out_kpu_ms = (float)(t2 - t1) / 1000.0f;
        if (run_res.is_err()) return false;

        out_tensors.clear();
        for (size_t i = 0; i < interp_.outputs_size(); ++i) {
            auto out_t = interp_.output_tensor(i).expect("get output tensor");
            hrt::sync(out_t, sync_op_t::sync_invalidate, true).expect("sync output");
            auto mapped = hrt::map(out_t, map_read).expect("map output");
            const auto &shp = interp_.output_shape(i);
            KpuTensor tb;
            tb.name = "output_" + std::to_string(i);
            tb.shape.assign(shp.begin(), shp.end());
            const size_t cnt = mapped.buffer().size_bytes() / sizeof(float);
            tb.data.resize(cnt);
            std::memcpy(tb.data.data(), mapped.buffer().data(), cnt * sizeof(float));
            out_tensors.push_back(std::move(tb));
        }

        last_ai2d_ms_ = out_ai2d_ms;
        last_kpu_ms_ = out_kpu_ms;
        return true;
    }

    int uart_write(const uint8_t *data, size_t len) override {
        if (uart_fd_ < 0 || !data || len == 0) return -1;
        return (int)::write(uart_fd_, data, len);
    }

    int uart_read(uint8_t *out, size_t max_len) override {
        if (uart_fd_ < 0 || !out || max_len == 0) return 0;
        ssize_t n = ::read(uart_fd_, out, max_len);
        return n > 0 ? (int)n : 0;
    }

    K230HalStats stats() const override {
        K230HalStats s;
        s.is_k230_hw = true;
        s.camera_ready = camera_ready_;
        s.display_ready = display_ready_;
        s.kpu_loaded = kmodel_loaded_;
        s.ai2d_hw_active = ai2d_hw_active_;
        s.last_ai2d_ms = last_ai2d_ms_;
        s.last_kpu_ms = last_kpu_ms_;
        s.active_kmodel = active_kmodel_;
        return s;
    }

    bool launch_canmv(const std::string &script_path) override {
        std::string cmd = script_path.empty() ? "micropython" : ("micropython " + script_path);
        return std::system(cmd.c_str()) == 0;
    }

private:
    struct OsdBuf {
        k_s32 pool_id = -1;
        k_vb_blk_handle blk = VB_INVALID_HANDLE;
        k_u64 phys = 0;
        k_u32 size = 0;
        uint16_t *vaddr = nullptr;
    };

    void unload_kmodel_locked() {
        ai2d_builder_.reset();
        ai2d_configured_ = false;
        kmodel_loaded_ = false;
        active_kmodel_.clear();
    }

    int cam_w_ = K230_CAM_W, cam_h_ = K230_CAM_H;
    int disp_w_ = K230_DISP_W, disp_h_ = K230_DISP_H;
    bool display_inited_ = false, display_ready_ = false;
    bool vb_inited_ = false, camera_ready_ = false;
    OsdBuf osd_fb_[2];
    int osd_idx_ = 0;

    int touch_fd_ = -1, uart_fd_ = -1;
    bool touch_down_ = false;
    int last_tx_ = 0, last_ty_ = 0;

    std::mutex kpu_mu_;
    interpreter interp_;
    std::unique_ptr<ai2d_builder> ai2d_builder_;
    runtime_tensor ai2d_in_tensor_;
    bool ai2d_configured_ = false;
    int ai2d_sw_ = 0, ai2d_sh_ = 0, ai2d_dw_ = 0, ai2d_dh_ = 0;
    uint8_t ai2d_pad_ = 114;

    bool kmodel_loaded_ = false;
    bool ai2d_hw_active_ = false;
    std::string active_kmodel_;
    int model_in_w_ = 320, model_in_h_ = 320;
    float last_ai2d_ms_ = 0.0f, last_kpu_ms_ = 0.0f;
};

IK230Hal *create_k230_hal() { return new K230TargetHal(); }

} // namespace k230m2

#endif // K230_TARGET
