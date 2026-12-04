# k230-maixcam2 — Full MaixCAM 2 Clone for Kendryte CanMV-K230

A high-performance, native **RV64GC + RVV 1.0 SIMD + OpenMP + 6 TOPS KPU + Hardware AI2D** clone of **Sipeed MaixCAM 2** engineered for the **Kendryte CanMV-K230 / Yahboom K230** (`1.6 GHz C908 + RVV 1.0`, `6 TOPS KPU`, `1 GB LPDDR4`, `640×480 ST7701 MIPI-DSI touch LCD`, `GC2093 MIPI-CSI2 + AF camera`).

## Highlights

- **Maximum K230 Hardware Acceleration**:
  - **6 TOPS KPU (`nncase 2.11`) + Hardware AI2D (`ai2d_builder`)**: Hardware crop, letterbox pad, bilinear resize, and NCHW conversion directly in AI2D silicon + INT8/UINT8 KPU execution.
  - **RVV 1.0 128-bit Vector SIMD + OpenMP (`-march=rv64imafdcv -O3 -fopenmp -ftree-vectorize`)**: Accelerated RGB888↔RGB565, 2× ST7701 upscale, neighbor-pixel XOR contrast, 512-D cosine similarity (Face Recognizer & Self-Learn Classifier), and parallel AI post-processing.
  - **Hardware GDMA 90° Display Rotation**: Native `kd_display` double-buffered `K_VO_LAYER_OSD0` 640×480 RGB565 output on the ST7701 panel.
  - **Dual-Buffer Asynchronous Mode (`dual_buff=True`)** support for MaixPy v4 scripts.
- **All 16 MaixCAM 2 AI Models + Official K230 `.kmodel` Model Zoo (`models/*.mud`)**:
  - `nn.YOLO11`, `nn.YOLO26`, `nn.YOLOv8`, `nn.YOLOv5` (Detect, 17-KP Pose, Instance/Body Seg, Oriented Bounding Box OBB)
  - `nn.Retinaface` / `nn.FaceDetector`, `nn.FaceLandmarks`, `nn.FaceRecognizer` (512-D RVV cosine DB with live enrollment)
  - `nn.HandLandmarks` (21-KP hand skeleton & gesture), `nn.PP_OCR` / `nn.OCR` (text & license plate)
  - `nn.NanoTrack` (tap-to-track), `nn.Classifier`, `nn.SelfLearnClassifier` (on-device few-shot RVV learning), `nn.Speech` (KWS)
  - Plus **Camera Pro** (1×–20× exponential zoom, 2-step Catmull-Rom AI SR, neighbor-XOR contrast), **Find Blobs**, **QR Scanner**, **Line/Edge/Motion**, and **3D Vector SfM** (double neighbor-XOR LoG + 1024-node Hessian + KLT parallax 3D + Gaussian triangle textures + Three.js & glTF 2.0 export).
- **Full MaixPy v4 Runtime (`PocketPy 2.2`)**:
  - `from maix import camera, display, image, nn, comm, app, time, sys, gpio, audio, touchscreen, ble`
- **Full MaixVision / MaixIDE Compatibility**:
  - **Native MaixVision Desktop IDE Protocol**: RFC 6455 WebSocket on `:7899` (`[0xAC 0xBE 0xCB 0xCA]` binary framing: `RUN`, `STOP`, live JPEG `IMG`, live stdout `OUTPUT`, `SET_FMT`, `SET_QUALITY`, `HEARTBEAT`) + UDP LAN/USB discovery beacon.
  - **Built-In Browser Web IDE**: `http://<ip>/ide` (live preview, Python editor, `Ctrl+Enter` Run/Stop, file manager, KPU Model Zoo `/api/models`, K230 Benchmark `/api/bench`, and interactive `/3d` Three.js viewer) + dedicated MJPEG `/stream` on `:81`.
  - **MaixCAM 2 Binary `CommProtocol`**: TCP `:5555` (`0xAA 0xCA 0xAC 0xBB` + CRC16-IBM, supporting `CMD_APP_LIST`, `CMD_START_APP`, `CMD_EXIT_APP`, `CMD_CUR_APP_INFO`, and live telemetry).

## Quick Start

### 1. Build & Run Full 9-Suite Host Verification Locally
```bash
make -j$(nproc) test
./build/k230_maixcam2 --http-port 8080 --ws-port 7899
```

### 2. Sync Official Pre-Compiled K230 `.kmodel` Binaries to SD Card
```bash
python3 tools/sync_k230_models.py --out-dir /path/to/sdcard/models --download
```

### 3. Build Real K230 `riscv64` ELF & Bootable SD-Card Image
Triggered automatically via GitHub Actions (`.github/workflows/build_k230_maixcam2.yml`), or locally against a synced `canmv-k230` SDK:
```bash
./scripts/apply_sdk_overlay.sh /path/to/k230_sdk
cd /path/to/k230_sdk
make dl_toolchain
make k230_canmv_yahboom_maixcam2_defconfig
make -j$(nproc)
```
