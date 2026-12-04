#include "compat/esp_http_server.h"
#include "hal/k230_hal.h"
#include "hal/k230_rvv_kernels.h"
#include "maix/maix_ai.h"
#include "maix/maix_ble.h"
#include "maix/maix_camera.h"
#include "maix/maix_comm.h"
#include "maix/maix_hw.h"
#include "maix/maix_py.h"
#include "maix/maix_ui.h"
#include "maix/maix_vec3d.h"
#include "maix/maix_web.h"
#include "maix/maix_wifi.h"
#include "net/maixvision_server.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_running{true};
void on_signal(int) { g_running.store(false); }

class TouchDebouncer {
public:
    bool accept_tap(const k230m2::TouchSample &ev, uint64_t now_us) {
        if (ev.ev == k230m2::TouchEvType::Up) {
            finger_down_ = false;
            return false;
        }
        if (ev.ev == k230m2::TouchEvType::None || !ev.pressed) {
            if (finger_down_ && (now_us - last_contact_us_) >= 140000ULL) {
                finger_down_ = false;
            }
            return false;
        }
        last_contact_us_ = now_us;
        if (ev.ev == k230m2::TouchEvType::Down && !finger_down_) {
            finger_down_ = true;
            if ((now_us - last_tap_us_) >= 260000ULL) {
                last_tap_us_ = now_us;
                return true;
            }
        }
        return false;
    }
private:
    bool finger_down_ = false;
    uint64_t last_contact_us_ = 0;
    uint64_t last_tap_us_ = 0;
};

} // namespace

int main(int argc, char **argv) {
    using namespace k230m2;

    std::string models_dir;
    std::string dump_ppm;
    std::string start_app = "launcher";
#ifdef K230_TARGET
    uint16_t http_port = 80;
    uint16_t stream_port = 81;
#else
    uint16_t http_port = 8080;
    uint16_t stream_port = 8081;
#endif
    uint16_t ws_port = MAIXVISION_DEFAULT_PORT;
    int max_frames = 0;
    bool enable_net = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (a == "--http-port" && i + 1 < argc) {
            http_port = (uint16_t)std::stoi(argv[++i]);
            stream_port = (uint16_t)(http_port + 1);
        } else if (a == "--ws-port" && i + 1 < argc) {
            ws_port = (uint16_t)std::stoi(argv[++i]);
        } else if (a == "--frames" && i + 1 < argc) {
            max_frames = std::stoi(argv[++i]);
        } else if (a == "--dump-ppm" && i + 1 < argc) {
            dump_ppm = argv[++i];
        } else if (a == "--app" && i + 1 < argc) {
            start_app = argv[++i];
        } else if (a == "--no-net") {
            enable_net = false;
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "MaixCAM 2 Full Clone for CanMV-K230 (RV64GC + RVV 1.0 + 6 TOPS KPU + AI2D)\n"
                "Usage: k230_maixcam2 [--models-dir DIR] [--http-port 80] [--ws-port 7899]\n"
                "                     [--app launcher|camera|yolo11|pose|seg|face|vec3d|bench]\n"
                "                     [--frames N] [--dump-ppm out.ppm] [--no-net]\n");
            return 0;
        }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    std::unique_ptr<IK230Hal> hal(create_k230_hal());
    set_global_k230_hal(hal.get());
    if (!hal->init(K230_CAM_W, K230_CAM_H, K230_DISP_W, K230_DISP_H)) {
        std::fprintf(stderr, "[FATAL] Failed to initialize K230 HAL\n");
        return 1;
    }

    maix_hw_init(nullptr);
    maix_wifi_start_async();
    maix_ai_init(models_dir.empty() ? nullptr : models_dir.c_str());
    maix_cam_init();
    maix_py_init();
    maix_py_set_frame_cb(maix_ui_push_py_frame);
    maix_ui_init(nullptr);

    if (start_app == "camera") maix_ui_set_app(MAIX_APP_CAMERA);
    else if (start_app == "yolo11") maix_ui_set_app(MAIX_APP_YOLO11);
    else if (start_app == "pose") maix_ui_set_app(MAIX_APP_POSE);
    else if (start_app == "seg") maix_ui_set_app(MAIX_APP_SEG_OBB);
    else if (start_app == "face") maix_ui_set_app(MAIX_APP_FACE_AI);
    else if (start_app == "vec3d") maix_ui_set_app(MAIX_APP_VEC3D);
    else if (start_app == "bench") maix_ui_set_app(MAIX_APP_BENCHMARK);

    if (enable_net) {
        httpd_set_port_offset(http_port, stream_port);
        maix_web_start();
        maixvision_server_start(ws_port);
        maix_comm_start();
    }

    std::printf(
        "\n===================================================================\n"
        "  MaixCAM 2 Full Clone for CanMV-K230 READY!\n"
        "  - Web IDE       : http://%s:%u/ide  (3D Viewer: /3d)\n"
        "  - MJPEG Stream  : http://%s:%u/stream\n"
        "  - MaixVision IDE: ws://%s:%u  (UDP Discovery active)\n"
        "  - CommProtocol  : tcp://%s:%d\n"
        "===================================================================\n\n",
        maix_wifi_best_ip(), (unsigned)httpd_get_effective_http_port(),
        maix_wifi_best_ip(), (unsigned)httpd_get_effective_stream_port(),
        maix_wifi_best_ip(), (unsigned)maixvision_get_port(),
        maix_wifi_best_ip(), MAIX_COMM_TCP_PORT);

    std::vector<uint16_t> disp_fb((size_t)K230_DISP_W * (size_t)K230_DISP_H, 0);
    TouchDebouncer debouncer;
    int frames = 0;

    while (g_running.load()) {
        maix_ui_tick(disp_fb.data());
        hal->present_rgb565(disp_fb.data(), K230_DISP_W, K230_DISP_H);

        uint64_t now = monotonic_us();
        TouchSample tv = hal->poll_touch();
        bool is_tap = debouncer.accept_tap(tv, now);
        if (is_tap || tv.pressed) {
            maix_ui_handle_touch(tv.x, tv.y, tv.pressed, is_tap);
        }

        if (!dump_ppm.empty() && frames == 2) {
            save_rgb565_ppm(disp_fb.data(), K230_DISP_W, K230_DISP_H, dump_ppm);
            std::printf("[MAIN] Saved 640x480 MaixCAM 2 preview to %s\n", dump_ppm.c_str());
        }

        ++frames;
        if (max_frames > 0 && frames >= max_frames) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }

    maix_py_stop();
    if (enable_net) maixvision_server_stop();
    maix_ai_shutdown();
    hal->shutdown();
    set_global_k230_hal(nullptr);
    std::printf("[MAIN] k230_maixcam2 exited cleanly after %d frames.\n", frames);
    return 0;
}
