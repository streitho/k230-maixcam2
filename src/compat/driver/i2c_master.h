#pragma once

#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *i2c_master_bus_handle_t;
typedef void *i2c_master_dev_handle_t;

typedef enum {
    I2C_ADDR_BIT_LEN_7 = 0,
} i2c_addr_bit_len_t;

typedef struct {
    i2c_addr_bit_len_t dev_addr_length;
    uint16_t device_address;
    uint32_t scl_speed_hz;
} i2c_device_config_t;

static inline esp_err_t i2c_master_bus_add_device(
    i2c_master_bus_handle_t bus, const i2c_device_config_t *cfg, i2c_master_dev_handle_t *out)
{
    (void)bus; (void)cfg;
    if (out) *out = NULL;
    return ESP_ERR_NOT_FOUND;
}

static inline esp_err_t i2c_master_bus_rm_device(i2c_master_dev_handle_t dev) {
    (void)dev;
    return ESP_OK;
}

static inline esp_err_t i2c_master_transmit(
    i2c_master_dev_handle_t dev, const uint8_t *buf, size_t len, int timeout_ms)
{
    (void)dev; (void)buf; (void)len; (void)timeout_ms;
    return ESP_ERR_NOT_FOUND;
}

static inline esp_err_t i2c_master_transmit_receive(
    i2c_master_dev_handle_t dev, const uint8_t *tx, size_t tx_len,
    uint8_t *rx, size_t rx_len, int timeout_ms)
{
    (void)dev; (void)tx; (void)tx_len; (void)rx; (void)rx_len; (void)timeout_ms;
    return ESP_ERR_NOT_FOUND;
}

#ifdef __cplusplus
}
#endif
