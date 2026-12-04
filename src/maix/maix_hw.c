#include "maix_hw.h"
#include "cJSON.h"
#include "esp_log.h"
#include "esp_timer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *TAG = "maix_hw";

static maix_cfg_t s_cfg = {
    .wifi_ssid = "",
    .wifi_pass = "",
    .ap_ssid = "MaixCAM2-K230",
    .ap_pass = "maixcam2",
    .brightness = 85,
    .led_on = false,
    .hflip = false,
    .vflip = false,
    .blob_preset = 0,
};

static int s_led_pct = 0;
static maix_back_btn_cb_t s_back_cb = NULL;
static char s_storage_root[128] = "/sdcard";

static void ensure_dir(const char *path) {
    mkdir(path, 0755);
}

static bool dir_writable(const char *path) {
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        char probe[192];
        snprintf(probe, sizeof(probe), "%s/.k230_probe", path);
        FILE *f = fopen(probe, "wb");
        if (f) {
            fclose(f);
            remove(probe);
            return true;
        }
    }
    return false;
}

esp_err_t maix_hw_init(lv_display_t **out_disp) {
    if (out_disp) *out_disp = NULL;

#ifdef K230_TARGET
    if (dir_writable("/sdcard")) {
        snprintf(s_storage_root, sizeof(s_storage_root), "/sdcard");
    } else {
        snprintf(s_storage_root, sizeof(s_storage_root), "./k230_sdcard");
        ensure_dir(s_storage_root);
    }
#else
    snprintf(s_storage_root, sizeof(s_storage_root), "./k230_sdcard");
    ensure_dir(s_storage_root);
#endif

    char sub[192];
    snprintf(sub, sizeof(sub), "%s/scripts", s_storage_root);  ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/models", s_storage_root);   ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/captures", s_storage_root); ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/3d", s_storage_root);       ensure_dir(sub);

    maix_cfg_load(&s_cfg);
    maix_hw_seed_default_scripts();
    ESP_LOGI(TAG, "Storage root: %s", s_storage_root);
    return ESP_OK;
}

void maix_hw_register_back_btn_cb(maix_back_btn_cb_t cb) { s_back_cb = cb; }

bool maix_hw_sd_mounted(void) { return true; }
bool maix_hw_spiffs_mounted(void) { return false; }
const char *maix_hw_storage_root(void) { return s_storage_root; }

esp_err_t maix_hw_set_brightness(int percent) {
    if (percent < 5) percent = 5;
    if (percent > 100) percent = 100;
    s_cfg.brightness = (uint8_t)percent;
    return ESP_OK;
}
int maix_hw_get_brightness(void) { return s_cfg.brightness; }

esp_err_t maix_hw_set_led(bool on) {
    s_cfg.led_on = on;
    s_led_pct = on ? 100 : 0;
    return ESP_OK;
}
bool maix_hw_get_led(void) { return s_cfg.led_on; }

esp_err_t maix_hw_set_led_pct(int percent) {
    if (percent < 0) percent = 0;
    if (percent > 100) percent = 100;
    s_led_pct = percent;
    s_cfg.led_on = (percent > 0);
    return ESP_OK;
}
int maix_hw_get_led_pct(void) { return s_led_pct; }

int maix_hw_cycle_led_pct(void) {
    if (s_led_pct == 0) s_led_pct = 100;
    else if (s_led_pct >= 90) s_led_pct = 60;
    else if (s_led_pct >= 50) s_led_pct = 30;
    else s_led_pct = 0;
    s_cfg.led_on = (s_led_pct > 0);
    return s_led_pct;
}

int maix_hw_battery_mv(void) { return 4120; }
int maix_hw_battery_pct(void) { return 96; }

esp_err_t maix_hw_mic_init(void) { return ESP_OK; }
bool maix_hw_mic_ready(void) { return true; }

int maix_hw_mic_read(int16_t *samples, size_t max_samples) {
    if (!samples || max_samples == 0) return 0;
    double t = (double)esp_timer_get_time() * 1e-6;
    for (size_t i = 0; i < max_samples; ++i) {
        double s = sin(2.0 * 3.14159265 * 440.0 * (t + (double)i / 16000.0)) * 2800.0;
        samples[i] = (int16_t)s;
    }
    return (int)max_samples;
}

float maix_hw_mic_rms(int16_t *waveform_out, size_t waveform_len) {
    int16_t tmp[256];
    size_t n = (waveform_out && waveform_len > 0 && waveform_len <= 256) ? waveform_len : 128;
    int16_t *dst = waveform_out ? waveform_out : tmp;
    maix_hw_mic_read(dst, n);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += (double)dst[i] * (double)dst[i];
    return (float)(sqrt(acc / (double)n) / 32768.0);
}

esp_err_t maix_hw_mic_record_wav(const char *path, uint32_t duration_ms) {
    if (!path) return ESP_ERR_INVALID_ARG;
    FILE *f = fopen(path, "wb");
    if (!f) return ESP_FAIL;
    uint32_t sr = 16000;
    uint32_t nsamples = (sr * (duration_ms ? duration_ms : 1000u)) / 1000u;
    uint32_t data_bytes = nsamples * 2u;
    uint32_t riff_sz = 36u + data_bytes;
    uint8_t hdr[44] = {
        'R','I','F','F', (uint8_t)riff_sz, (uint8_t)(riff_sz>>8), (uint8_t)(riff_sz>>16), (uint8_t)(riff_sz>>24),
        'W','A','V','E','f','m','t',' ', 16,0,0,0, 1,0, 1,0,
        (uint8_t)sr, (uint8_t)(sr>>8), 0,0,
        (uint8_t)(sr*2), (uint8_t)((sr*2)>>8), (uint8_t)((sr*2)>>16), 0,
        2,0, 16,0,
        'd','a','t','a', (uint8_t)data_bytes, (uint8_t)(data_bytes>>8), (uint8_t)(data_bytes>>16), (uint8_t)(data_bytes>>24)
    };
    fwrite(hdr, 1, 44, f);
    int16_t buf[256];
    uint32_t rem = nsamples;
    while (rem > 0) {
        uint32_t chunk = rem > 256 ? 256 : rem;
        maix_hw_mic_read(buf, chunk);
        fwrite(buf, sizeof(int16_t), chunk, f);
        rem -= chunk;
    }
    fclose(f);
    return ESP_OK;
}

void maix_cfg_load(maix_cfg_t *cfg) {
    if (!cfg) return;
    char path[192];
    snprintf(path, sizeof(path), "%s/maixcam2_cfg.json", s_storage_root);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz > 0 && sz < 16384) {
        char *buf = (char *)malloc((size_t)sz + 1);
        if (buf) {
            size_t r = fread(buf, 1, (size_t)sz, f);
            buf[r] = '\0';
            cJSON *j = cJSON_Parse(buf);
            if (j) {
                cJSON *s = cJSON_GetObjectItem(j, "wifi_ssid");
                cJSON *p = cJSON_GetObjectItem(j, "wifi_pass");
                cJSON *br = cJSON_GetObjectItem(j, "brightness");
                if (cJSON_IsString(s)) snprintf(cfg->wifi_ssid, sizeof(cfg->wifi_ssid), "%s", s->valuestring);
                if (cJSON_IsString(p)) snprintf(cfg->wifi_pass, sizeof(cfg->wifi_pass), "%s", p->valuestring);
                if (cJSON_IsNumber(br)) cfg->brightness = (uint8_t)br->valueint;
                cJSON_Delete(j);
            }
            free(buf);
        }
    }
    fclose(f);
}

esp_err_t maix_cfg_save(const maix_cfg_t *cfg) {
    if (!cfg) return ESP_ERR_INVALID_ARG;
    s_cfg = *cfg;
    char path[192];
    snprintf(path, sizeof(path), "%s/maixcam2_cfg.json", s_storage_root);
    cJSON *j = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "wifi_ssid", cfg->wifi_ssid);
    cJSON_AddStringToObject(j, "wifi_pass", cfg->wifi_pass);
    cJSON_AddNumberToObject(j, "brightness", cfg->brightness);
    char *txt = cJSON_Print(j);
    cJSON_Delete(j);
    if (!txt) return ESP_ERR_NO_MEM;
    FILE *f = fopen(path, "wb");
    if (!f) { free(txt); return ESP_FAIL; }
    fwrite(txt, 1, strlen(txt), f);
    fclose(f);
    free(txt);
    return ESP_OK;
}

maix_cfg_t *maix_cfg_get(void) { return &s_cfg; }

static void write_if_missing(const char *path, const char *content) {
    struct stat st;
    if (stat(path, &st) == 0) return;
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(content, 1, strlen(content), f);
        fclose(f);
    }
}

void maix_hw_seed_default_scripts(void) {
    char path[224];

    snprintf(path, sizeof(path), "%s/scripts/yolo11_detect.py", s_storage_root);
    write_if_missing(path,
        "from maix import camera, display, image, nn, app\n"
        "detector = nn.YOLO11(model='/sdcard/models/yolo11n.mud', dual_buff=True)\n"
        "cam = camera.Camera(320, 240)\n"
        "disp = display.Display()\n"
        "while not app.need_exit():\n"
        "    img = cam.read()\n"
        "    objs = detector.detect(img, conf_th=0.45, iou_th=0.45)\n"
        "    for o in objs:\n"
        "        img.draw_rect(o.x, o.y, o.w, o.h, image.COLOR_RED, 2)\n"
        "        img.draw_string(o.x, max(0, o.y-12), f'{o.label} {o.score:.2f}', image.COLOR_YELLOW)\n"
        "    disp.show(img)\n");

    snprintf(path, sizeof(path), "%s/scripts/pose_skeleton.py", s_storage_root);
    write_if_missing(path,
        "from maix import camera, display, image, nn, app\n"
        "pose = nn.YOLO11(model='/sdcard/models/yolo11n_pose.mud', dual_buff=True)\n"
        "cam = camera.Camera(320, 240)\n"
        "disp = display.Display()\n"
        "while not app.need_exit():\n"
        "    img = cam.read()\n"
        "    for o in pose.detect(img, conf_th=0.4):\n"
        "        img.draw_rect(o.x, o.y, o.w, o.h, image.COLOR_CYAN, 2)\n"
        "    disp.show(img)\n");

    snprintf(path, sizeof(path), "%s/scripts/face_ai.py", s_storage_root);
    write_if_missing(path,
        "from maix import camera, display, image, nn, app\n"
        "det = nn.Retinaface(model='/sdcard/models/retinaface.mud')\n"
        "cam = camera.Camera(320, 240)\n"
        "disp = display.Display()\n"
        "while not app.need_exit():\n"
        "    img = cam.read()\n"
        "    for f in det.detect(img, conf_th=0.5):\n"
        "        img.draw_rect(f.x, f.y, f.w, f.h, image.COLOR_GREEN, 2)\n"
        "        img.draw_string(f.x, max(0, f.y-12), f'{f.label} {f.score:.2f}', image.COLOR_GREEN)\n"
        "    disp.show(img)\n");

    snprintf(path, sizeof(path), "%s/scripts/blobs_tracker.py", s_storage_root);
    write_if_missing(path,
        "from maix import camera, display, image, app\n"
        "cam = camera.Camera(320, 240)\n"
        "disp = display.Display()\n"
        "while not app.need_exit():\n"
        "    img = cam.read()\n"
        "    blobs = img.find_blobs([[20, 80, 20, 85, 5, 70]], pixels_threshold=80)\n"
        "    for b in blobs:\n"
        "        img.draw_rect(b.x, b.y, b.w, b.h, image.COLOR_CYAN, 2)\n"
        "        img.draw_cross(b.cx, b.cy, image.COLOR_YELLOW, 6)\n"
        "    disp.show(img)\n");
}
