#include "maix_wifi.h"
#include "maix_hw.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static maix_wifi_status_t s_wst = {
    .initialized = true,
    .sta_connected = true,
    .ap_active = false,
    .ap_enabled = false,
    .sta_ip = "127.0.0.1",
    .ap_ip = "192.168.4.1",
    .ssid = "K230-LAN",
    .ap_ssid = "MaixCAM2-K230",
    .rssi = -45,
    .status = "K230 Network Ready"
};

static void detect_local_ip(char *out, size_t cap) {
    /* UDP connect trick works on Linux, Android Termux, and RT-Smart lwIP without getifaddrs */
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd >= 0) {
        struct sockaddr_in dst;
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(53);
        inet_pton(AF_INET, "8.8.8.8", &dst.sin_addr);
        if (connect(fd, (struct sockaddr *)&dst, sizeof(dst)) == 0) {
            struct sockaddr_in loc;
            socklen_t len = sizeof(loc);
            if (getsockname(fd, (struct sockaddr *)&loc, &len) == 0) {
                const char *ip = inet_ntoa(loc.sin_addr);
                if (ip && strcmp(ip, "0.0.0.0") != 0) {
                    snprintf(out, cap, "%s", ip);
                    close(fd);
                    return;
                }
            }
        }
        close(fd);
    }
    snprintf(out, cap, "127.0.0.1");
}

void maix_wifi_start_async(void) {
    detect_local_ip(s_wst.sta_ip, sizeof(s_wst.sta_ip));
    s_wst.initialized = true;
    s_wst.sta_connected = (strcmp(s_wst.sta_ip, "0.0.0.0") != 0);
    snprintf(s_wst.status, sizeof(s_wst.status), "IP %s", s_wst.sta_ip);
}

void maix_wifi_get_status(maix_wifi_status_t *out) {
    if (!out) return;
    detect_local_ip(s_wst.sta_ip, sizeof(s_wst.sta_ip));
    *out = s_wst;
}

const char *maix_wifi_best_ip(void) {
    detect_local_ip(s_wst.sta_ip, sizeof(s_wst.sta_ip));
    return s_wst.sta_ip;
}

esp_err_t maix_wifi_connect(const char *ssid, const char *pass, bool save_nvs) {
    if (!ssid || !ssid[0]) return ESP_ERR_INVALID_ARG;
    snprintf(s_wst.ssid, sizeof(s_wst.ssid), "%s", ssid);
    if (save_nvs) {
        maix_cfg_t *cfg = maix_cfg_get();
        snprintf(cfg->wifi_ssid, sizeof(cfg->wifi_ssid), "%s", ssid);
        snprintf(cfg->wifi_pass, sizeof(cfg->wifi_pass), "%s", pass ? pass : "");
        maix_cfg_save(cfg);
        /* Also write /sdcard/wifi.json for CanMV hybrid compatibility */
        char wf[192];
        snprintf(wf, sizeof(wf), "%s/wifi.json", maix_hw_storage_root());
        FILE *f = fopen(wf, "wb");
        if (f) {
            fprintf(f, "{\"ssid\":\"%s\",\"password\":\"%s\"}\n", ssid, pass ? pass : "");
            fclose(f);
        }
    }
    snprintf(s_wst.status, sizeof(s_wst.status), "Saved SSID %s", ssid);
    return ESP_OK;
}

int maix_wifi_scan(maix_wifi_ap_t *out_aps, int max_aps) {
    (void)out_aps; (void)max_aps;
    return 0;
}

esp_err_t maix_wifi_set_ap_enabled(bool enable) {
    s_wst.ap_enabled = enable;
    s_wst.ap_active = enable;
    return ESP_OK;
}

bool maix_wifi_is_ap_enabled(void) { return s_wst.ap_enabled; }
