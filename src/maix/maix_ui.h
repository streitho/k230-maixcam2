#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "lvgl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MAIX_APP_LAUNCHER = 0,
    MAIX_APP_CAMERA,
    MAIX_APP_YOLO11,
    MAIX_APP_POSE,
    MAIX_APP_SEG_OBB,
    MAIX_APP_FACE_AI,
    MAIX_APP_FACE_REC,
    MAIX_APP_HAND_AI,
    MAIX_APP_PP_OCR,
    MAIX_APP_NANOTRACK,
    MAIX_APP_SELF_LEARN,
    MAIX_APP_BLOBS,
    MAIX_APP_QR,
    MAIX_APP_LINE_EDGE,
    MAIX_APP_VEC3D,
    MAIX_APP_PY_APPS,
    MAIX_APP_PY_LIVE,
    MAIX_APP_AUDIO,
    MAIX_APP_PERSON_AI,
    MAIX_APP_BLE,
    MAIX_APP_WEB_INFO,
    MAIX_APP_BENCHMARK,
    MAIX_APP_COUNT
} maix_app_id_t;

void maix_ui_init(lv_display_t *disp);
void maix_ui_set_app(maix_app_id_t app);
maix_app_id_t maix_ui_get_app(void);
const char *maix_ui_app_name(maix_app_id_t app);

/* Called by maix_py when a Python script calls disp.show(img) */
void maix_ui_push_py_frame(const uint16_t *rgb565_320x240);

/* Triggered remotely by Web IDE or MaixVision IDE when running a script */
void maix_ui_enter_py_live(void);

/* Execute one frame of active MaixCAM 2 app and render to 640x480 RGB565 framebuffer */
void maix_ui_tick(uint16_t *disp_fb_640x480);

/* Deliver a debounced capacitive touch event (x in 0..639, y in 0..479) */
void maix_ui_handle_touch(int x, int y, bool pressed, bool is_tap);

/* Deliver Top-Right KEY GPIO 61 press */
void maix_ui_handle_key(bool long_press);

#ifdef __cplusplus
}
#endif
