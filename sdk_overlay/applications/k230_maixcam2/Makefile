# Kendryte k230_rtos_sdk Application Makefile for k230_maixcam2
# Compiles with full RV64GC + RVV 1.0 SIMD + OpenMP + 6 TOPS nncase KPU + Hardware AI2D + MPP Display
include ../mkenv.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/toolchain_riscv64_musl.mk

DIR   := $(shell basename `pwd`)
BUILD := $(SDK_APPS_BUILD_DIR)/$(DIR)
BIN   := $(SDK_APPS_IMAGE_DIR)/$(DIR)

C_SRCS := \
	compat/cJSON.c \
	compat/esp_http_server.c \
	hal/k230_jpeg.c \
	maix/maix_cv.c \
	maix/maix_vec3d.c \
	maix/maix_comm.c \
	maix/maix_hw.c \
	maix/maix_wifi.c \
	maix/maix_ble.c \
	maix/maix_py.c \
	maix/maix_web.c \
	maix/pocketpy.c

CXX_SRCS := \
	main.cpp \
	hal/k230_rvv_kernels.cpp \
	hal/k230_hal_target.cpp \
	nn/maix_ai.cpp \
	maix/maix_camera.cpp \
	maix/maix_ui.cpp \
	net/maixvision_server.cpp

C_OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(C_SRCS))
CXX_OBJS := $(patsubst %.cpp,$(BUILD)/%.o,$(CXX_SRCS))
OBJS     := $(C_OBJS) $(CXX_OBJS)
DEPS     := $(OBJS:.o=.d)
OBJ_DIRS := $(sort $(dir $(OBJS) $(BIN)))

include $(SDK_RTSMART_SRC_DIR)/libs/mk/libmpp.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/libnncase.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/librtsmart_hal.mk
include $(SDK_RTSMART_SRC_DIR)/libs/mk/lib3rdparty.mk

C_CXX_FLAGS := -fopenmp -march=rv64imafdcv -mabi=lp64d -mcmodel=medany -O3 -ftree-vectorize -DK230_TARGET
C_CXX_FLAGS += -I. -Icompat -Ihal -Imaix -Inn -Inet $(LIB_CFLAGS) -I$(SDK_SRC_ROOT_DIR)/include -include "generated/autoconf.h"
C_CXX_FLAGS += -ffunction-sections -fdata-sections

C_FLAGS   := $(C_CXX_FLAGS) -std=gnu11 -Wno-unused-function -Wno-unused-variable
CXX_FLAGS := $(C_CXX_FLAGS) -std=c++17 -Wall -Wno-unused-parameter
LDFLAGS   := -T $(SDK_RTSMART_SRC_DIR)/libs/mk/link.lds --static -Wl,--gc-sections $(LIB_LDFLAGS) -lm

.PHONY: all clean distclean .FORCE

all: $(BIN)
	@$(ECHO) [BUILD] applications $(DIR) done.

.FORCE:

$(BIN): $(OBJS) .FORCE | $(OBJ_DIRS)
	@echo "[LD] $@"
	$(Q)$(CXX) $(CXX_FLAGS) $(OBJS) $(LDFLAGS) -o $@
	$(Q)$(STRIP) $@
	$(Q)cp -f $@ $(BUILD)/k230_maixcam2.elf

$(BUILD)/maix/pocketpy.o: maix/pocketpy.c | $(OBJ_DIRS)
	@echo "[CC] $<"
	$(Q)$(CC) $(C_CXX_FLAGS) -std=gnu11 -w -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD)/%.o: %.c | $(OBJ_DIRS)
	@echo "[CC] $<"
	$(Q)$(CC) $(C_FLAGS) -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD)/%.o: %.cpp | $(OBJ_DIRS)
	@echo "[CXX] $<"
	$(Q)$(CXX) $(CXX_FLAGS) -MD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJ_DIRS):
	$(Q)mkdir -p $@

clean:
	@rm -rf $(BIN)

distclean: clean
	@rm -rf $(BUILD)

-include $(DEPS)
