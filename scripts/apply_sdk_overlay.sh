#!/usr/bin/env bash
# Applies k230-maixcam2 into a synced canmv-k230 / k230_rtos_sdk workspace,
# including all 16 MaixCAM 2 .mud manifests and precompiled K230 nncase v2.11 .kmodel files!
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <path-to-k230_rtos_sdk>"
    exit 1
fi

SDK_DIR="$(cd "$1" && pwd)"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "[overlay] Applying k230-maixcam2 into $SDK_DIR ..."

# 1. Install Yahboom K230 MaixCAM 2 board defconfig
cp "$PROJECT_DIR/sdk_overlay/configs/k230_canmv_yahboom_maixcam2_defconfig" \
   "$SDK_DIR/configs/k230_canmv_yahboom_maixcam2_defconfig"

# 2. Install native RV64GC+RVV1.0+OpenMP application under src/applications/k230_maixcam2
APP_DST="$SDK_DIR/src/applications/k230_maixcam2"
rm -rf "$APP_DST"
mkdir -p "$APP_DST"
cp -r "$PROJECT_DIR/src/"* "$APP_DST/"
cp "$PROJECT_DIR/sdk_overlay/applications/k230_maixcam2/Makefile" "$APP_DST/Makefile"
cp "$PROJECT_DIR/sdk_overlay/applications/k230_maixcam2/Kconfig" "$APP_DST/Kconfig"

# 3. Register application in src/applications/apps.mk and Kconfig
if ! grep -q "CONFIG_APP_ENABLE_K230_MAIXCAM2" "$SDK_DIR/src/applications/apps.mk"; then
    echo 'subdirs-$(CONFIG_APP_ENABLE_K230_MAIXCAM2) += k230_maixcam2' >> "$SDK_DIR/src/applications/apps.mk"
fi
if [ -f "$SDK_DIR/src/applications/Kconfig" ] && ! grep -q "k230_maixcam2/Kconfig" "$SDK_DIR/src/applications/Kconfig"; then
    echo 'source "src/applications/k230_maixcam2/Kconfig"' >> "$SDK_DIR/src/applications/Kconfig"
fi

# 4. Stage MaixCAM 2 .mud manifests + precompiled K230 .kmodel zoo + CanMV hybrid boot scripts
SD_OVERLAY="$SDK_DIR/output/sdcard_overlay"
mkdir -p "$SD_OVERLAY/models" "$SD_OVERLAY/scripts"
cp "$PROJECT_DIR/canmv_scripts/"*.py "$SD_OVERLAY/scripts/"

SDK_KMODEL_DIR="$SDK_DIR/src/rtsmart/libs/kmodel/ai_poc/kmodel"
if [ -d "$SDK_KMODEL_DIR" ]; then
    python3 "$PROJECT_DIR/tools/sync_k230_models.py" \
        --out-dir "$SD_OVERLAY/models" \
        --copy-from "$SDK_KMODEL_DIR"
else
    cp "$PROJECT_DIR/models/"*.mud "$SD_OVERLAY/models/"
fi

echo "[overlay] Done! Build firmware inside $SDK_DIR with:"
echo "  make dl_toolchain"
echo "  make k230_canmv_yahboom_maixcam2_defconfig"
echo "  make -j\$(nproc)"
