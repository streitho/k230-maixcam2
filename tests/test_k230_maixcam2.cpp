#include "compat/esp_http_server.h"
#include "hal/k230_hal.h"
#include "hal/k230_jpeg.h"
#include "hal/k230_rvv_kernels.h"
#include "maix/maix_ai.h"
#include "maix/maix_camera.h"
#include "maix/maix_comm.h"
#include "maix/maix_cv.h"
#include "maix/maix_hw.h"
#include "maix/maix_py.h"
#include "maix/maix_ui.h"
#include "maix/maix_vec3d.h"
#include "maix/maix_web.h"
#include "maix/maix_wifi.h"
#include "net/maixvision_server.h"

#include <arpa/inet.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

static std::string http_get(uint16_t port, const std::string &path) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    assert(rc == 0);
    std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    send(fd, req.data(), req.size(), 0);
    std::string resp;
    char buf[4096];
    ssize_t n;
    while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, (size_t)n);
    close(fd);
    return resp;
}

int main() {
    std::printf("=== k230-maixcam2 Full Verification Suite ===\n");

    /* 1. RVV 1.0 / OpenMP Acceleration Kernels */
    {
        k230_accel_info_t bi{};
        k230_accel_benchmark(&bi);
        assert(bi.rgb_conv_mpix_s > 0.0f);
        assert(bi.xor_mpix_s > 0.0f);
        assert(bi.upscale_mpix_s > 0.0f);
        assert(bi.cosine_mops_s > 0.0f);

        float a[4] = {1, 0, 0, 0}, b[4] = {1, 0, 0, 0}, c[4] = {0, 1, 0, 0};
        assert(std::fabs(k230_rvv_cosine_similarity_f32(a, b, 4) - 1.0f) < 1e-4f);
        assert(std::fabs(k230_rvv_cosine_similarity_f32(a, c, 4)) < 1e-4f);
        std::printf("[PASS] RVV/OMP kernels & benchmark (RGB=%.1f Mpix/s, Cos=%.1f Mops/s)\n",
                    bi.rgb_conv_mpix_s, bi.cosine_mops_s);
    }

    /* 2. Pure-C JFIF JPEG Encoder */
    {
        std::vector<uint16_t> img(320 * 240, MAIX_RGB565(64, 180, 240));
        maix_draw_rect(img.data(), 320, 240, 40, 40, 120, 90, MAIX_COL_RED, 3);
        std::vector<uint8_t> jpg(128 * 1024);
        size_t jlen = 0;
        bool ok = k230_jpeg_encode_rgb565(img.data(), 320, 240, 75, jpg.data(), jpg.size(), &jlen);
        assert(ok && jlen > 1000);
        assert(jpg[0] == 0xFF && jpg[1] == 0xD8);
        assert(jpg[jlen - 2] == 0xFF && jpg[jlen - 1] == 0xD9);
        std::printf("[PASS] Baseline JFIF JPEG encoder (%zu bytes)\n", jlen);
    }

    /* 3. HAL + MaixOS Subsystems + Model Zoo */
    std::unique_ptr<k230m2::IK230Hal> hal(k230m2::create_k230_hal());
    k230m2::set_global_k230_hal(hal.get());
    assert(hal->init(640, 480, 640, 480));
    assert(maix_hw_init(nullptr) == ESP_OK);
    maix_wifi_start_async();
    maix_ai_init("./models");
    assert(maix_cam_init() == ESP_OK);
    assert(maix_py_init() == ESP_OK);
    maix_ui_init(nullptr);

    /* Verify all 16 MaixCAM 2 models registered + .mud manifest parsing */
    {
        maix_mud_info_t list[32];
        int n = maix_ai_list_models(list, 32);
        assert(n >= 16);
        maix_mud_info_t mi{};
        assert(maix_ai_parse_mud("./models/yolo11n.mud", &mi) && mi.valid);
        assert(mi.family == MAIX_AI_MODEL_YOLO11);

        std::vector<uint16_t> fb(320 * 240);
        assert(maix_cam_read_rgb565(fb.data(), 320, 240, 100));

        /* Test YOLO11, Face, SelfLearn, FaceRec, NanoTrack */
        maix_ai_det_t dets[8];
        float ms = 0.0f;
        int nd = maix_ai_detect(MAIX_AI_MODEL_YOLO11, fb.data(), 320, 240, 0.4f, dets, 8, &ms);
        assert(nd >= 1);

        int sl_id = maix_ai_selflearn_add_class("K230Board", fb.data(), 320, 240);
        assert(sl_id == 0);
        char cname[48] = {0};
        float cscore = 0.0f;
        assert(maix_ai_selflearn_classify(fb.data(), 320, 240, cname, sizeof(cname), &cscore) == 0);
        assert(std::strcmp(cname, "K230Board") == 0 && cscore > 0.95f);

        int fid = maix_ai_face_enroll("Alice", fb.data(), 320, 240);
        assert(fid == 0 && maix_ai_face_db_count() == 1);

        maix_ai_nanotrack_init(fb.data(), 320, 240, 100, 60, 80, 80);
        int nt = maix_ai_detect(MAIX_AI_MODEL_NANOTRACK, fb.data(), 320, 240, 0.1f, dets, 4, &ms);
        assert(nt == 1 && dets[0].score > 0.8f);
        std::printf("[PASS] MaixCAM 2 Model Zoo (%d models, YOLO11=%d dets, SelfLearn=%.2f, FaceRec, NanoTrack)\n",
                    n, nd, cscore);
    }

    /* 4. Camera 20x Zoom + 2-Step AI SR + XOR Contrast + Snapshot */
    {
        std::vector<uint16_t> fb(320 * 240);
        maix_cam_set_zoom(4.0f);
        maix_cam_set_sr_mode(MAIX_CAM_SR_HQ);
        maix_cam_set_xor_contrast(true);
        assert(maix_cam_read_rgb565(fb.data(), 320, 240, 100));
        maix_cam_publish_display_frame(fb.data(), 320, 240);
        char snap[160] = {0};
        assert(maix_cam_capture_photo(snap, sizeof(snap)) == ESP_OK);
        maix_cam_set_zoom(1.0f);
        maix_cam_set_sr_mode(MAIX_CAM_SR_NONE);
        maix_cam_set_xor_contrast(false);
        std::printf("[PASS] Camera Pro (4x HQ Catmull-Rom AI SR + XOR + JPEG snapshot: %s)\n", snap);
    }

    /* 5. Classical CV + 3D Vector SfM (Double Neighbor-XOR + LoG + KLT + glTF/Three.js) */
    {
        std::vector<uint16_t> fb(320 * 240);
        for (int i = 0; i < 6; ++i) {
            assert(maix_cam_read_rgb565(fb.data(), 320, 240, 100));
            maix_vec3d_process_and_render(fb.data());
        }
        maix_vec3d_status_t vst{};
        maix_vec3d_get_status(&vst);
        assert(vst.node_count > 0);
        char *tj = maix_vec3d_export_threejs_json();
        assert(tj != nullptr && std::strstr(tj, "nodes") != nullptr);
        std::free(tj);
        char *gl = maix_vec3d_export_gltf_json();
        assert(gl != nullptr && std::strstr(gl, "asset") != nullptr);
        std::free(gl);
        std::printf("[PASS] 3D Vector SfM (nodes=%d edges=%d tris=%d, Three.js + glTF 2.0 exported)\n",
                    vst.node_count, vst.edge_count, vst.tri_count);
    }

    /* 6. Full MaixPy v4 PocketPy Runtime */
    {
        maix_py_console_clear();
        const char *script =
            "from maix import camera, display, image, nn, sys, touchscreen\n"
            "cam = camera.Camera(320, 240)\n"
            "disp = display.Display()\n"
            "det = nn.YOLO11(model='yolo11n', dual_buff=True)\n"
            "img = cam.read()\n"
            "objs = det.detect(img, conf_th=0.4)\n"
            "disp.show(img)\n"
            "display.send_to_maixvision(img)\n"
            "print('MAIXPY_OK', sys.device_name(), len(objs))\n";
        assert(maix_py_run_code(script, "test_maixpy.py") == ESP_OK);
        for (int i = 0; i < 100 && maix_py_is_running(); ++i) usleep(20000);
        char con[2048] = {0};
        maix_py_console_read(con, sizeof(con));
        assert(std::strstr(con, "MAIXPY_OK") != nullptr);
        assert(std::strstr(con, "MaixCAM2-K230") != nullptr);
        std::printf("[PASS] MaixPy v4 PocketPy script execution & nn.YOLO11 + display.send_to_maixvision\n");
    }

    /* 7. CommProtocol Binary CRC16-IBM + MaixVision Binary WebSocket Protocol */
    {
        uint8_t comm_pkt[64];
        size_t clen = maix_comm_encode(0x20, 0x01, (const uint8_t *)"OK", 2, comm_pkt, sizeof(comm_pkt));
        assert(clen == 14 && comm_pkt[0] == 0xAA && comm_pkt[1] == 0xCA && comm_pkt[2] == 0xAC && comm_pkt[3] == 0xBB);

        uint8_t mv_pkt[64];
        uint8_t one = 1;
        size_t mlen = maixvision_encode_packet(MV_MSG_CONN_ACK, &one, 1, mv_pkt, sizeof(mv_pkt));
        assert(mlen == 12 && mv_pkt[0] == 0xAC && mv_pkt[1] == 0xBE && mv_pkt[2] == 0xCB && mv_pkt[3] == 0xCA);

        assert(maixvision_server_start(0));
        uint16_t ws_port = maixvision_get_port();
        assert(ws_port > 0);

        /* Verify live RFC 6455 WebSocket upgrade handshake */
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(ws_port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        assert(connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        const char *ws_req =
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n";
        send(fd, ws_req, std::strlen(ws_req), 0);
        char ws_resp[512] = {0};
        ssize_t rn = recv(fd, ws_resp, sizeof(ws_resp) - 1, 0);
        assert(rn > 0 && std::strstr(ws_resp, "101 Switching Protocols") != nullptr);
        assert(std::strstr(ws_resp, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") != nullptr);
        close(fd);
        maixvision_server_stop();
        std::printf("[PASS] MaixVision IDE WebSocket (RFC 6455 SHA-1 verified) & CommProtocol CRC16-IBM\n");
    }

    /* 8. Live Web IDE HTTP Endpoints (/ide, /3d, /api/models, /api/bench) */
    {
        httpd_set_port_offset(0, 0);
        assert(maix_web_start() == ESP_OK);
        uint16_t hp = httpd_get_effective_http_port();
        assert(hp > 0);
        std::string r_models = http_get(hp, "/api/models");
        assert(r_models.find("200 OK") != std::string::npos);
        assert(r_models.find("yolo11n") != std::string::npos);
        assert(r_models.find("Kendryte K230") != std::string::npos);

        std::string r_bench = http_get(hp, "/api/bench");
        assert(r_bench.find("rgb_conv_mpix_s") != std::string::npos);

        std::string r_3d = http_get(hp, "/3d");
        assert(r_3d.find("200 OK") != std::string::npos);
        std::printf("[PASS] Web IDE HTTP Server (/api/models, /api/bench, /3d verified on :%u)\n", (unsigned)hp);
    }

    /* 9. 640x480 Touch UI Rendering Verification */
    {
        std::vector<uint16_t> disp(640 * 480, 0);
        maix_ui_set_app(MAIX_APP_LAUNCHER);
        maix_ui_tick(disp.data());
        assert(k230m2::save_rgb565_ppm(disp.data(), 640, 480, "build/launcher_preview.ppm"));

        maix_ui_set_app(MAIX_APP_YOLO11);
        maix_ui_tick(disp.data());
        assert(k230m2::save_rgb565_ppm(disp.data(), 640, 480, "build/yolo11_preview.ppm"));
        std::printf("[PASS] 640x480 ST7701 Touch UI rendered (launcher_preview.ppm & yolo11_preview.ppm)\n");
    }

    maix_ai_shutdown();
    hal->shutdown();
    std::printf("=== ALL 9 MAIXCAM2-K230 TEST SUITES PASSED! ===\n");
    return 0;
}
