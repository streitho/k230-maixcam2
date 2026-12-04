#pragma once

#include "driver/i2c_master.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline i2c_master_bus_handle_t bsp_i2c_get_handle(void) {
    return NULL;
}

#ifdef __cplusplus
}
#endif
