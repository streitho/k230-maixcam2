#include "maix_ui.h"
#include "maix_ai.h"
#include "maix_camera.h"
#include "maix_comm.h"
#include "maix_cv.h"
#include "maix_hw.h"
#include "maix_py.h"
#include "maix_vec3d.h"
#include "maix_wifi.h"
#include "../hal/k230_hal.h"
#include "../hal/k230_rvv_kernels.h"
#include "../net/maixvision_server.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int W = k230m2::K230_DISP_W; /* 640 */
constexpr int H = k230m2::K230_DISP_H; /* 480 */

/* MaixCAM 2 Dark Industrial Palette (RGB565) */
constexpr uint16_t C_BG      = MAIX_RGB565(10, 14, 22);
constexpr uint16_t C_BAR     = MAIX_RGB565(16, 23, 36);
constexpr uint16_t C_TILE    = MAIX_RGB565(22, 32, 50);
constexpr uint16_t C_BORDER  = MAIX_RGB565(48, 74, 112);
constexpr uint16_t C_CYAN    = MAIX_RGB565(56, 189, 248);
constexpr uint16_t C_GREEN   = MAIX_RGB565(34, 197, 94);
constexpr uint16_t C_AMBER   = MAIX_RGB565(245, 158, 11);
constexpr uint16_t C_MAGENTA = MAIX_RGB565(217, 70, 239);
constexpr uint16_t C_RED     = MAIX_RGB565(239, 68, 68);
constexpr uint16_t C_TEXT    = MAIX_RGB565(232, 238, 248);
constexpr uint16_t C_MUTED   = MAIX_RGB565(148, 163, 184);

struct LauncherTile {
    maix_app_id_t app;
    const char *title;
    const char *sub;
    uint16_t accent;
};

/* 4x4 Touch Launcher Grid (16 MaixCAM 2 Apps!) */
static const LauncherTile k_tiles[16] = {
    {MAIX_APP_CAMERA,     "CAMERA PRO",  "20x+SR+XOR", C_CYAN},
    {MAIX_APP_YOLO11,     "YOLO11/26",   "6T KPU Det", C_RED},
    {MAIX_APP_POSE,       "YOLO POSE",   "17-KP Skel", C_GREEN},
    {MAIX_APP_SEG_OBB,    "SEG & OBB",   "Mask+Angle", C_MAGENTA},
    {MAIX_APP_FACE_AI,    "FACE AI",     "RetinaFace", C_AMBER},
    {MAIX_APP_FACE_REC,   "FACE ID",     "512D RVV",   C_CYAN},
    {MAIX_APP_HAND_AI,    "HAND 21KP",   "Gesture AI", C_GREEN},
    {MAIX_APP_PP_OCR,     "PP-OCR",      "Text/Plate", C_AMBER},
    {MAIX_APP_NANOTRACK,  "NANOTRACK",   "Tap Track",  C_MAGENTA},
    {MAIX_APP_SELF_LEARN, "SELF LEARN",  "Few-Shot",   C_GREEN},
    {MAIX_APP_BLOBS,      "FIND BLOBS",  "CIE-LAB",    C_RED},
    {MAIX_APP_QR,         "QR SCAN",     "Finder Box", C_CYAN},
    {MAIX_APP_LINE_EDGE,  "LINE/EDGE",   "RVV Sobel",  C_AMBER},
    {MAIX_APP_VEC3D,      "3D VEC SFM",  "LoG+KLT+3D", C_MAGENTA},
    {MAIX_APP_PY_APPS,    "MAIXPY/IDE",  "WS:7899",    C_CYAN},
    {MAIX_APP_BENCHMARK,  "K230 BENCH",  "RVV+OMP+KP", C_GREEN},
};

/* COCO-17 skeleton limb pairs */
static const int k_pose_limbs[][2] = {
    {0,1},{0,2},{1,3},{2,4},{5,6},{5,7},{7,9},{6,8},{8,10},
    {5,11},{6,12},{11,12},{11,13},{13,15},{12,14},{14,16}
};

std::atomic<maix_app_id_t> g_cur_app{MAIX_APP_LAUNCHER};
std::mutex g_py_fb_mu;
uint16_t g_py_fb[MAIX_CAM_W * MAIX_CAM_H];
bool g_has_py_fb = false;

uint16_t g_work320[MAIX_CAM_W * MAIX_CAM_H];
int g_blob_preset = 0;
int g_line_mode = 0;     /* 0=Line, 1=Sobel Edge, 2=Motion */
int g_yolo_variant = 0;  /* 0=YOLO11, 1=YOLO26, 2=YOLOv8, 3=YOLOv5 */
int g_seg_variant = 0;   /* 0=SEG, 1=OBB */
bool g_bench_ready = false;
k230_accel_info_t g_bench{};
char g_toast[96] = {0};
uint64_t g_toast_until_us = 0;

void show_toast(const char *msg) {
    std::snprintf(g_toast, sizeof(g_toast), "%s", msg ? msg : "");
    g_toast_until_us = k230m2::monotonic_us() + 1800000ULL;
}

void draw_toolbar_btn(uint16_t *fb, int idx, int total, const char *label, uint16_t accent) {
    const int bar_y = H - 50;
    const int bw = W / total;
    const int x = idx * bw + 4;
    const int rw = bw - 8;
    maix_draw_filled_rect(fb, W, H, x, bar_y + 4, rw, 42, C_TILE);
    maix_draw_rect(fb, W, H, x, bar_y + 4, rw, 42, accent, 2);
    maix_draw_string(fb, W, H, x + 8, bar_y + 17, label, C_TEXT, 2);
}

void draw_top_bar(uint16_t *fb, const char *title, const char *right_info) {
    maix_draw_filled_rect(fb, W, H, 0, 0, W, 38, C_BAR);
    maix_draw_line(fb, W, H, 0, 38, W - 1, 38, C_BORDER, 2);
    maix_draw_string(fb, W, H, 10, 11, title, C_CYAN, 2);
    if (right_info && right_info[0]) {
        int rlen = (int)std::strlen(right_info) * 12;
        maix_draw_string(fb, W, H, std::max(260, W - rlen - 10), 11, right_info, C_GREEN, 2);
    }
}

void draw_ai_overlays(uint16_t *fb320, const maix_ai_det_t *dets, int n, maix_app_id_t app) {
    for (int i = 0; i < n; ++i) {
        const auto &d = dets[i];
        uint16_t col = (app == MAIX_APP_FACE_AI || app == MAIX_APP_FACE_REC) ? C_GREEN
                     : (app == MAIX_APP_POSE) ? C_CYAN
                     : (app == MAIX_APP_SEG_OBB) ? C_MAGENTA
                     : (app == MAIX_APP_NANOTRACK) ? C_AMBER
                     : C_RED;
        maix_draw_rect(fb320, MAIX_CAM_W, MAIX_CAM_H, d.x, d.y, d.w, d.h, col, 2);
        char tag[64];
        std::snprintf(tag, sizeof(tag), "%s %.0f%%", d.label, d.score * 100.0f);
        maix_draw_filled_rect(fb320, MAIX_CAM_W, MAIX_CAM_H, d.x, std::max(0, d.y - 12),
                              (int)std::strlen(tag) * 6 + 4, 11, C_BAR);
        maix_draw_string(fb320, MAIX_CAM_W, MAIX_CAM_H, d.x + 2, std::max(1, d.y - 11), tag, col, 1);

        if (d.num_keypoints == 17) {
            for (size_t l = 0; l < sizeof(k_pose_limbs) / sizeof(k_pose_limbs[0]); ++l) {
                int a = k_pose_limbs[l][0], b = k_pose_limbs[l][1];
                maix_draw_line(fb320, MAIX_CAM_W, MAIX_CAM_H,
                               d.keypoints[a * 2], d.keypoints[a * 2 + 1],
                               d.keypoints[b * 2], d.keypoints[b * 2 + 1], C_AMBER, 1);
            }
        }
        for (int k = 0; k < d.num_keypoints; ++k) {
            maix_draw_circle(fb320, MAIX_CAM_W, MAIX_CAM_H,
                             d.keypoints[k * 2], d.keypoints[k * 2 + 1], 2, C_CYAN, 1);
        }
    }
}

void render_launcher(uint16_t *fb) {
    maix_draw_filled_rect(fb, W, H, 0, 0, W, H, C_BG);
    maix_ai_status_t ast{};
    maix_ai_get_status(&ast);
    char info[64];
    std::snprintf(info, sizeof(info), "IP:%s | %d MOD", maix_wifi_best_ip(), ast.catalog_count);
    draw_top_bar(fb, "MAIXCAM 2 K230 (6T KPU+RVV)", info);

    const int margin_x = 12, margin_y = 46;
    const int cols = 4, rows = 4;
    const int cell_w = (W - margin_x * 2) / cols;
    const int cell_h = (H - margin_y - 12) / rows;

    for (int i = 0; i < 16; ++i) {
        int c = i % cols, r = i / cols;
        int x = margin_x + c * cell_w + 4;
        int y = margin_y + r * cell_h + 4;
        int tw = cell_w - 8;
        int th = cell_h - 8;

        maix_draw_filled_rect(fb, W, H, x, y, tw, th, C_TILE);
        maix_draw_rect(fb, W, H, x, y, tw, th, k_tiles[i].accent, 2);
        maix_draw_filled_rect(fb, W, H, x + 2, y + 2, tw - 4, 8, k_tiles[i].accent);
        maix_draw_string(fb, W, H, x + 8, y + 24, k_tiles[i].title, C_TEXT, 2);
        maix_draw_string(fb, W, H, x + 8, y + 54, k_tiles[i].sub, C_MUTED, 1);
    }
}

void render_benchmark(uint16_t *fb) {
    if (!g_bench_ready) {
        k230_accel_benchmark(&g_bench);
        g_bench_ready = true;
    }
    maix_draw_filled_rect(fb, W, H, 0, 0, W, H, C_BG);
    draw_top_bar(fb, "K230 SOC ACCELERATION BENCH", "RV64GC+RVV1.0+KPU");

    maix_ai_status_t ast{};
    maix_ai_get_status(&ast);
    char line[96];

    int y = 58;
    std::snprintf(line, sizeof(line), "RVV 1.0 SIMD : %s | OpenMP: %d thr",
                  g_bench.has_rvv ? "ACTIVE" : "HOST", g_bench.omp_threads);
    maix_draw_string(fb, W, H, 20, y, line, C_CYAN, 2); y += 34;

    std::snprintf(line, sizeof(line), "RGB888->565  : %.1f Mpix/s", g_bench.rgb_conv_mpix_s);
    maix_draw_string(fb, W, H, 20, y, line, C_GREEN, 2); y += 34;

    std::snprintf(line, sizeof(line), "XOR Contrast : %.1f Mpix/s", g_bench.xor_mpix_s);
    maix_draw_string(fb, W, H, 20, y, line, C_GREEN, 2); y += 34;

    std::snprintf(line, sizeof(line), "2x ST7701 Up : %.1f Mpix/s", g_bench.upscale_mpix_s);
    maix_draw_string(fb, W, H, 20, y, line, C_GREEN, 2); y += 34;

    std::snprintf(line, sizeof(line), "512D Cosine  : %.1f Mops/s", g_bench.cosine_mops_s);
    maix_draw_string(fb, W, H, 20, y, line, C_AMBER, 2); y += 34;

    std::snprintf(line, sizeof(line), "6T KPU Zoo   : %d models (%d .kmodel)",
                  ast.catalog_count, ast.installed_kmodels);
    maix_draw_string(fb, W, H, 20, y, line, C_TEXT, 2); y += 34;

    std::snprintf(line, sizeof(line), "MaixVision WS: ws://%s:%u (clients:%d)",
                  maix_wifi_best_ip(), (unsigned)maixvision_get_port(), maixvision_client_count());
    maix_draw_string(fb, W, H, 20, y, line, C_MAGENTA, 2); y += 34;

    std::snprintf(line, sizeof(line), "CommProtocol : tcp://%s:5555 (clients:%d)",
                  maix_wifi_best_ip(), maix_comm_client_count());
    maix_draw_string(fb, W, H, 20, y, line, C_CYAN, 2);

    draw_toolbar_btn(fb, 0, 3, "BACK", C_RED);
    draw_toolbar_btn(fb, 1, 3, "RE-BENCH", C_GREEN);
    draw_toolbar_btn(fb, 2, 3, "CANMV PY", C_AMBER);
}

} // namespace

extern "C" {

void maix_ui_init(lv_display_t *disp) {
    (void)disp;
    g_cur_app.store(MAIX_APP_LAUNCHER);
    maix_vec3d_init();
}

void maix_ui_set_app(maix_app_id_t app) {
    if (app < MAIX_APP_LAUNCHER || app >= MAIX_APP_COUNT) return;
    if (g_cur_app.load() == MAIX_APP_PY_LIVE && app != MAIX_APP_PY_LIVE) {
        maix_py_stop();
    }
    g_cur_app.store(app);
}

maix_app_id_t maix_ui_get_app(void) { return g_cur_app.load(); }

const char *maix_ui_app_name(maix_app_id_t app) {
    switch (app) {
        case MAIX_APP_LAUNCHER:   return "Launcher";
        case MAIX_APP_CAMERA:     return "Camera Pro";
        case MAIX_APP_YOLO11:     return "YOLO11/26/v8";
        case MAIX_APP_POSE:       return "YOLO Pose";
        case MAIX_APP_SEG_OBB:    return "YOLO Seg/OBB";
        case MAIX_APP_FACE_AI:    return "Face AI";
        case MAIX_APP_FACE_REC:   return "Face Recognizer";
        case MAIX_APP_HAND_AI:    return "Hand 21-KP";
        case MAIX_APP_PP_OCR:     return "PP-OCR";
        case MAIX_APP_NANOTRACK:  return "NanoTrack";
        case MAIX_APP_SELF_LEARN: return "Self-Learn";
        case MAIX_APP_BLOBS:      return "Find Blobs";
        case MAIX_APP_QR:         return "QR Scanner";
        case MAIX_APP_LINE_EDGE:  return "Line/Edge/Motion";
        case MAIX_APP_VEC3D:      return "3D Vector SfM";
        case MAIX_APP_PY_APPS:    return "Py Apps & IDE";
        case MAIX_APP_PY_LIVE:    return "MaixPy Live";
        case MAIX_APP_AUDIO:      return "Audio Mic";
        case MAIX_APP_PERSON_AI:  return "Person AI";
        case MAIX_APP_BLE:        return "BLE/Net";
        case MAIX_APP_WEB_INFO:   return "Web IDE Info";
        case MAIX_APP_BENCHMARK:  return "K230 Bench";
        default:                  return "Unknown";
    }
}

void maix_ui_push_py_frame(const uint16_t *rgb565_320x240) {
    if (!rgb565_320x240) return;
    std::lock_guard<std::mutex> lk(g_py_fb_mu);
    std::memcpy(g_py_fb, rgb565_320x240, sizeof(g_py_fb));
    g_has_py_fb = true;
}

void maix_ui_enter_py_live(void) {
    g_cur_app.store(MAIX_APP_PY_LIVE);
}

void maix_ui_tick(uint16_t *disp_fb_640x480) {
    if (!disp_fb_640x480) return;
    const maix_app_id_t app = g_cur_app.load();

    if (app == MAIX_APP_LAUNCHER) {
        /* Keep camera warm & streaming for Web IDE / MaixVision even on Launcher */
        if (maix_cam_read_rgb565(g_work320, MAIX_CAM_W, MAIX_CAM_H, 50)) {
            maix_cam_publish_display_frame(g_work320, MAIX_CAM_W, MAIX_CAM_H);
        }
        render_launcher(disp_fb_640x480);
        return;
    }

    if (app == MAIX_APP_BENCHMARK || app == MAIX_APP_WEB_INFO || app == MAIX_APP_PY_APPS) {
        render_benchmark(disp_fb_640x480);
        return;
    }

    if (app == MAIX_APP_PY_LIVE) {
        std::lock_guard<std::mutex> lk(g_py_fb_mu);
        if (g_has_py_fb) {
            k230_rvv_upscale2x_rgb565(g_py_fb, disp_fb_640x480, MAIX_CAM_W, MAIX_CAM_H);
        } else {
            maix_draw_filled_rect(disp_fb_640x480, W, H, 0, 0, W, H, C_BG);
        }
        draw_top_bar(disp_fb_640x480, "MAIXPY LIVE", maix_py_running_name());
        draw_toolbar_btn(disp_fb_640x480, 0, 2, "STOP & BACK", C_RED);
        draw_toolbar_btn(disp_fb_640x480, 1, 2, maix_py_is_running() ? "RUNNING" : "IDLE", C_GREEN);
        return;
    }

    /* All live vision apps operate on 320x240 RGB565 work buffer and 2x-upscale via RVV/OMP to 640x480 */
    if (!maix_cam_read_rgb565(g_work320, MAIX_CAM_W, MAIX_CAM_H, 100)) {
        return;
    }

    char top_right[64] = {0};
    maix_cam_status_t cst{};
    maix_cam_get_status(&cst);

    switch (app) {
        case MAIX_APP_CAMERA: {
            char exp_s[16];
            maix_cam_format_exposure(cst.exposure_us, exp_s, sizeof(exp_s));
            std::snprintf(top_right, sizeof(top_right), "%.1fx SR:%s %s %.0fFPS",
                          cst.zoom, maix_cam_sr_mode_name(cst.sr_mode),
                          cst.xor_contrast ? "XOR" : exp_s, cst.fps);
            break;
        }
        case MAIX_APP_YOLO11:
        case MAIX_APP_PERSON_AI:
        case MAIX_APP_POSE:
        case MAIX_APP_SEG_OBB:
        case MAIX_APP_FACE_AI:
        case MAIX_APP_FACE_REC:
        case MAIX_APP_HAND_AI:
        case MAIX_APP_PP_OCR:
        case MAIX_APP_NANOTRACK:
        case MAIX_APP_SELF_LEARN: {
            maix_ai_model_t m = MAIX_AI_MODEL_YOLO11;
            if (app == MAIX_APP_YOLO11) {
                static const maix_ai_model_t vars[4] = {
                    MAIX_AI_MODEL_YOLO11, MAIX_AI_MODEL_YOLO26, MAIX_AI_MODEL_YOLOV8, MAIX_AI_MODEL_YOLOV5
                };
                m = vars[g_yolo_variant % 4];
            } else if (app == MAIX_APP_PERSON_AI) m = MAIX_AI_MODEL_PEDESTRIAN;
            else if (app == MAIX_APP_POSE)        m = MAIX_AI_MODEL_POSE;
            else if (app == MAIX_APP_SEG_OBB)     m = (g_seg_variant & 1) ? MAIX_AI_MODEL_OBB : MAIX_AI_MODEL_SEG;
            else if (app == MAIX_APP_FACE_AI)     m = MAIX_AI_MODEL_FACE;
            else if (app == MAIX_APP_FACE_REC)    m = MAIX_AI_MODEL_FACE_RECOGNIZER;
            else if (app == MAIX_APP_HAND_AI)     m = MAIX_AI_MODEL_HAND_LANDMARKS;
            else if (app == MAIX_APP_PP_OCR)      m = MAIX_AI_MODEL_PP_OCR;
            else if (app == MAIX_APP_NANOTRACK)   m = MAIX_AI_MODEL_NANOTRACK;
            else if (app == MAIX_APP_SELF_LEARN)  m = MAIX_AI_MODEL_SELF_LEARN;

            maix_ai_det_t dets[12];
            float ms = 0.0f;
            int nd = maix_ai_detect(m, g_work320, MAIX_CAM_W, MAIX_CAM_H, 0.45f, dets, 12, &ms);
            draw_ai_overlays(g_work320, dets, nd, app);
            if (nd > 0) {
                char msg[96];
                std::snprintf(msg, sizeof(msg), "%s:%d:%d,%d,%d,%d",
                              dets[0].label, nd, dets[0].x, dets[0].y, dets[0].w, dets[0].h);
                maix_comm_report_text(0x01, msg);
            }
            std::snprintf(top_right, sizeof(top_right), "%s %.1fms (%d)",
                          maix_ai_model_name(m), ms, nd);
            break;
        }
        case MAIX_APP_BLOBS: {
            maix_lab_thresh_t th = maix_cv_preset_thresh(g_blob_preset);
            uint16_t col = maix_cv_preset_color(g_blob_preset);
            maix_blob_t blobs[8];
            int nb = maix_cv_find_blobs(g_work320, MAIX_CAM_W, MAIX_CAM_H, &th, 1, 60, 40, blobs, 8);
            for (int i = 0; i < nb; ++i) {
                maix_draw_rect(g_work320, MAIX_CAM_W, MAIX_CAM_H, blobs[i].x, blobs[i].y, blobs[i].w, blobs[i].h, col, 2);
                maix_draw_cross(g_work320, MAIX_CAM_W, MAIX_CAM_H, blobs[i].cx, blobs[i].cy, C_TEXT, 5);
            }
            std::snprintf(top_right, sizeof(top_right), "LAB:%s (%d)", maix_cv_preset_name(g_blob_preset), nb);
            break;
        }
        case MAIX_APP_QR: {
            maix_qrcode_t qrs[4];
            int nq = maix_cv_find_qrcodes(g_work320, MAIX_CAM_W, MAIX_CAM_H, qrs, 4);
            for (int i = 0; i < nq; ++i) {
                maix_draw_rect(g_work320, MAIX_CAM_W, MAIX_CAM_H, qrs[i].x, qrs[i].y, qrs[i].w, qrs[i].h, C_CYAN, 2);
            }
            std::snprintf(top_right, sizeof(top_right), "QR Found: %d", nq);
            break;
        }
        case MAIX_APP_LINE_EDGE: {
            if (g_line_mode == 0) {
                maix_line_t lines[8];
                int nl = maix_cv_find_lines(g_work320, MAIX_CAM_W, MAIX_CAM_H, 1000, lines, 8);
                for (int i = 0; i < nl; ++i) {
                    maix_draw_line(g_work320, MAIX_CAM_W, MAIX_CAM_H,
                                   lines[i].x1, lines[i].y1, lines[i].x2, lines[i].y2, C_AMBER, 2);
                }
                std::snprintf(top_right, sizeof(top_right), "Lines: %d", nl);
            } else if (g_line_mode == 1) {
                maix_cv_find_edges(g_work320, MAIX_CAM_W, MAIX_CAM_H, 45, true);
                std::snprintf(top_right, sizeof(top_right), "Sobel Edge");
            } else {
                maix_motion_t mot{};
                maix_cv_detect_motion(g_work320, MAIX_CAM_W, MAIX_CAM_H, 24, &mot);
                if (mot.detected) {
                    maix_draw_rect(g_work320, MAIX_CAM_W, MAIX_CAM_H, mot.x, mot.y, mot.w, mot.h, C_RED, 2);
                }
                std::snprintf(top_right, sizeof(top_right), "Motion: %.1f%%", mot.energy * 100.0f);
            }
            break;
        }
        case MAIX_APP_VEC3D: {
            maix_vec3d_process_and_render(g_work320);
            maix_vec3d_status_t vst{};
            maix_vec3d_get_status(&vst);
            std::snprintf(top_right, sizeof(top_right), "%s N:%d E:%d T:%d",
                          vst.mode == MAIX_VEC3D_MODE_VIEW ? "3D-VIEW" : "SCAN",
                          vst.node_count, vst.edge_count, vst.tri_count);
            break;
        }
        default:
            break;
    }

    /* Publish annotated 320x240 frame to Web IDE MJPEG + MaixVision IDE WebSocket */
    maix_cam_publish_display_frame(g_work320, MAIX_CAM_W, MAIX_CAM_H);

    /* Fast RVV/OMP 2x upscale -> 640x480 ST7701 display */
    k230_rvv_upscale2x_rgb565(g_work320, disp_fb_640x480, MAIX_CAM_W, MAIX_CAM_H);
    draw_top_bar(disp_fb_640x480, maix_ui_app_name(app), top_right);

    /* Context-sensitive 640x480 touch toolbar */
    if (app == MAIX_APP_CAMERA) {
        draw_toolbar_btn(disp_fb_640x480, 0, 5, "BACK", C_RED);
        draw_toolbar_btn(disp_fb_640x480, 1, 5, "ZOOM+", C_CYAN);
        draw_toolbar_btn(disp_fb_640x480, 2, 5, "AI SR", C_AMBER);
        draw_toolbar_btn(disp_fb_640x480, 3, 5, "XOR", C_MAGENTA);
        draw_toolbar_btn(disp_fb_640x480, 4, 5, "SNAP", C_GREEN);
    } else if (app == MAIX_APP_VEC3D) {
        draw_toolbar_btn(disp_fb_640x480, 0, 5, "BACK", C_RED);
        draw_toolbar_btn(disp_fb_640x480, 1, 5, "SCAN/3D", C_CYAN);
        draw_toolbar_btn(disp_fb_640x480, 2, 5, "NODES+", C_AMBER);
        draw_toolbar_btn(disp_fb_640x480, 3, 5, "SAVE", C_GREEN);
        draw_toolbar_btn(disp_fb_640x480, 4, 5, "RESET", C_MAGENTA);
    } else if (app == MAIX_APP_SELF_LEARN || app == MAIX_APP_FACE_REC) {
        draw_toolbar_btn(disp_fb_640x480, 0, 4, "BACK", C_RED);
        draw_toolbar_btn(disp_fb_640x480, 1, 4, "LEARN+", C_GREEN);
        draw_toolbar_btn(disp_fb_640x480, 2, 4, "CLEAR", C_AMBER);
        draw_toolbar_btn(disp_fb_640x480, 3, 4, "SNAP", C_CYAN);
    } else {
        draw_toolbar_btn(disp_fb_640x480, 0, 4, "BACK", C_RED);
        draw_toolbar_btn(disp_fb_640x480, 1, 4, "NEXT MODE", C_CYAN);
        draw_toolbar_btn(disp_fb_640x480, 2, 4, "REC", cst.recording ? C_RED : C_AMBER);
        draw_toolbar_btn(disp_fb_640x480, 3, 4, "SNAP", C_GREEN);
    }

    if (g_toast[0] && k230m2::monotonic_us() < g_toast_until_us) {
        maix_draw_filled_rect(disp_fb_640x480, W, H, 120, 48, 400, 32, C_BAR);
        maix_draw_rect(disp_fb_640x480, W, H, 120, 48, 400, 32, C_GREEN, 2);
        maix_draw_string(disp_fb_640x480, W, H, 134, 57, g_toast, C_TEXT, 2);
    }
}

void maix_ui_handle_touch(int x, int y, bool pressed, bool is_tap) {
    const maix_app_id_t app = g_cur_app.load();

    /* Touch-drag orbit in 3D Vector SfM VIEW mode */
    if (app == MAIX_APP_VEC3D && pressed && !is_tap && y > 40 && y < H - 56 &&
        maix_vec3d_get_mode() == MAIX_VEC3D_MODE_VIEW) {
        maix_vec3d_orbit_delta((x > W / 2) ? 4.0f : -4.0f, (y > H / 2) ? 2.5f : -2.5f);
        return;
    }

    if (!is_tap) return;

    if (app == MAIX_APP_LAUNCHER) {
        if (y >= 46) {
            int col = std::max(0, std::min(3, (x - 12) * 4 / (W - 24)));
            int row = std::max(0, std::min(3, (y - 46) * 4 / (H - 58)));
            int idx = row * 4 + col;
            if (idx >= 0 && idx < 16) {
                maix_ui_set_app(k_tiles[idx].app);
            }
        }
        return;
    }

    /* Tap inside viewport for NanoTrack target lock */
    if (app == MAIX_APP_NANOTRACK && y > 40 && y < H - 55) {
        int tx = std::max(0, std::min(MAIX_CAM_W - 64, x / 2 - 32));
        int ty = std::max(0, std::min(MAIX_CAM_H - 64, y / 2 - 32));
        maix_ai_nanotrack_init(g_work320, MAIX_CAM_W, MAIX_CAM_H, tx, ty, 64, 64);
        show_toast("NanoTrack Target Locked!");
        return;
    }

    /* Bottom toolbar hits */
    if (y >= H - 52) {
        if (app == MAIX_APP_BENCHMARK || app == MAIX_APP_WEB_INFO || app == MAIX_APP_PY_APPS) {
            int btn = (x * 3) / W;
            if (btn == 0) maix_ui_set_app(MAIX_APP_LAUNCHER);
            else if (btn == 1) { g_bench_ready = false; show_toast("Benchmarking K230..."); }
            else if (btn == 2) {
                auto *hal = k230m2::get_global_k230_hal();
                if (hal) hal->launch_canmv("/sdcard/scripts/boot_maixos.py");
            }
            return;
        }
        if (app == MAIX_APP_PY_LIVE) {
            if (x < W / 2) maix_ui_set_app(MAIX_APP_LAUNCHER);
            return;
        }
        if (app == MAIX_APP_CAMERA) {
            int btn = (x * 5) / W;
            if (btn == 0) maix_ui_set_app(MAIX_APP_LAUNCHER);
            else if (btn == 1) {
                if (maix_cam_get_zoom() >= 19.5f) maix_cam_set_zoom(1.0f);
                else maix_cam_zoom_step(1);
            } else if (btn == 2) {
                maix_cam_set_sr_mode((maix_cam_sr_mode_t)((maix_cam_get_sr_mode() + 1) % MAIX_CAM_SR_COUNT));
            } else if (btn == 3) {
                maix_cam_set_xor_contrast(!maix_cam_get_xor_contrast());
            } else {
                char p[128] = {0};
                if (maix_cam_capture_photo(p, sizeof(p)) == ESP_OK) show_toast("Saved JPEG Snapshot!");
            }
            return;
        }
        if (app == MAIX_APP_VEC3D) {
            int btn = (x * 5) / W;
            if (btn == 0) maix_ui_set_app(MAIX_APP_LAUNCHER);
            else if (btn == 1) {
                maix_vec3d_set_mode(maix_vec3d_get_mode() == MAIX_VEC3D_MODE_SCAN ? MAIX_VEC3D_MODE_VIEW : MAIX_VEC3D_MODE_SCAN);
            } else if (btn == 2) {
                maix_vec3d_step_target_nodes(1);
            } else if (btn == 3) {
                char p[128] = {0};
                if (maix_vec3d_save_files(p, sizeof(p)) == ESP_OK) show_toast("Saved 3D glTF + Three.js!");
            } else {
                maix_vec3d_reset();
                show_toast("3D SfM Reset");
            }
            return;
        }
        if (app == MAIX_APP_SELF_LEARN || app == MAIX_APP_FACE_REC) {
            int btn = (x * 4) / W;
            if (btn == 0) maix_ui_set_app(MAIX_APP_LAUNCHER);
            else if (btn == 1) {
                if (app == MAIX_APP_SELF_LEARN) {
                    int id = maix_ai_selflearn_add_class(nullptr, g_work320, MAIX_CAM_W, MAIX_CAM_H);
                    char msg[64]; std::snprintf(msg, sizeof(msg), "Learned Class #%d!", id + 1);
                    show_toast(msg);
                } else {
                    int id = maix_ai_face_enroll(nullptr, g_work320, MAIX_CAM_W, MAIX_CAM_H);
                    char msg[64]; std::snprintf(msg, sizeof(msg), "Enrolled Face #%d!", id + 1);
                    show_toast(msg);
                }
            } else if (btn == 2) {
                if (app == MAIX_APP_SELF_LEARN) maix_ai_selflearn_clear();
                else maix_ai_face_clear_db();
                show_toast("Cleared DB");
            } else {
                char p[128] = {0};
                if (maix_cam_capture_photo(p, sizeof(p)) == ESP_OK) show_toast("Saved JPEG!");
            }
            return;
        }
        int btn = (x * 4) / W;
        if (btn == 0) maix_ui_set_app(MAIX_APP_LAUNCHER);
        else if (btn == 1) {
            if (app == MAIX_APP_YOLO11) g_yolo_variant = (g_yolo_variant + 1) % 4;
            else if (app == MAIX_APP_SEG_OBB) g_seg_variant ^= 1;
            else if (app == MAIX_APP_BLOBS) g_blob_preset = (g_blob_preset + 1) % 4;
            else if (app == MAIX_APP_LINE_EDGE) g_line_mode = (g_line_mode + 1) % 3;
        } else if (btn == 2) {
            char p[128] = {0};
            maix_cam_record_toggle(p, sizeof(p));
            show_toast(maix_cam_is_recording() ? "REC Started" : "REC Stopped");
        } else {
            char p[128] = {0};
            if (maix_cam_capture_photo(p, sizeof(p)) == ESP_OK) show_toast("Saved Snapshot!");
        }
    }
}

void maix_ui_handle_key(bool long_press) {
    if (long_press) {
        char p[128] = {0};
        maix_cam_record_toggle(p, sizeof(p));
        show_toast(maix_cam_is_recording() ? "KEY: REC ON" : "KEY: REC OFF");
    } else if (g_cur_app.load() != MAIX_APP_LAUNCHER) {
        char p[128] = {0};
        if (maix_cam_capture_photo(p, sizeof(p)) == ESP_OK) show_toast("KEY: Snapshot Saved!");
    } else {
        maix_ui_set_app(MAIX_APP_YOLO11);
    }
}

} // extern "C"
