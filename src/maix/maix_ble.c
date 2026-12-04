#include "maix_ble.h"
#include <string.h>

static maix_ble_status_t s_ble = {
    .initialized = true,
    .synced = false,
    .battery_pct = -1,
    .vcs_volume = -1,
    .own_addr = "00:00:00:00:00:00",
    .status = "K230 Mode (Wi-Fi/USB-CDC Active)"
};

void maix_ble_start_async(void) {}
void maix_ble_get_status(maix_ble_status_t *out) { if (out) *out = s_ble; }
int maix_ble_get_devices(maix_ble_dev_t *out_devs, int max_devs) { (void)out_devs; (void)max_devs; return 0; }
esp_err_t maix_ble_scan_start(uint32_t duration_ms) { (void)duration_ms; return ESP_OK; }
esp_err_t maix_ble_scan_stop(void) { return ESP_OK; }
esp_err_t maix_ble_connect(const char *addr_str, uint8_t addr_type) { (void)addr_str; (void)addr_type; return ESP_ERR_NOT_SUPPORTED; }
esp_err_t maix_ble_connect_index(int index) { (void)index; return ESP_ERR_NOT_SUPPORTED; }
esp_err_t maix_ble_disconnect(void) { return ESP_OK; }
esp_err_t maix_ble_set_volume(uint8_t vol_0_255) { (void)vol_0_255; return ESP_ERR_NOT_SUPPORTED; }
esp_err_t maix_ble_volume_step(int delta) { (void)delta; return ESP_ERR_NOT_SUPPORTED; }
esp_err_t maix_ble_toggle_mute(void) { return ESP_ERR_NOT_SUPPORTED; }
