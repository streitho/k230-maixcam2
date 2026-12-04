CC  ?= clang
CXX ?= clang++

COMMON_INC := -Isrc -Isrc/compat -Isrc/hal -Isrc/maix -Isrc/nn -Isrc/net
CFLAGS     := -std=gnu11 -O2 -Wall -Wno-unused-function -Wno-unused-variable -pthread $(COMMON_INC)
CXXFLAGS   := -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -pthread $(COMMON_INC)
LDFLAGS    := -pthread -lm

BUILD_DIR  := build

C_SRCS := \
	src/compat/cJSON.c \
	src/compat/esp_http_server.c \
	src/hal/k230_jpeg.c \
	src/maix/maix_cv.c \
	src/maix/maix_vec3d.c \
	src/maix/maix_comm.c \
	src/maix/maix_hw.c \
	src/maix/maix_wifi.c \
	src/maix/maix_ble.c \
	src/maix/maix_py.c \
	src/maix/maix_web.c \
	src/maix/pocketpy.c

CXX_SRCS := \
	src/hal/k230_rvv_kernels.cpp \
	src/hal/k230_hal_host.cpp \
	src/nn/maix_ai.cpp \
	src/maix/maix_camera.cpp \
	src/maix/maix_ui.cpp \
	src/net/maixvision_server.cpp

C_OBJS   := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(C_SRCS))
CXX_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CXX_SRCS))
CORE_OBJS := $(C_OBJS) $(CXX_OBJS)

.PHONY: all test clean run-sim

all: $(BUILD_DIR)/k230_maixcam2

$(BUILD_DIR)/maix/pocketpy.o: src/maix/pocketpy.c
	@mkdir -p $(dir $@)
	$(CC) -std=gnu11 -O2 -w -pthread $(COMMON_INC) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/k230_maixcam2: $(CORE_OBJS) $(BUILD_DIR)/main.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/test_k230_maixcam2: $(CORE_OBJS) tests/test_k230_maixcam2.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

test: $(BUILD_DIR)/test_k230_maixcam2 $(BUILD_DIR)/k230_maixcam2
	./$(BUILD_DIR)/test_k230_maixcam2

run-sim: $(BUILD_DIR)/k230_maixcam2
	./$(BUILD_DIR)/k230_maixcam2 --http-port 8080 --ws-port 7899

clean:
	rm -rf $(BUILD_DIR) k230_sdcard
