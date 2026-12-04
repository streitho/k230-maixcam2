"""
MaixCAM 2 K230 — Hybrid CanMV MicroPython / Native RV64GC+RVV1.0 Boot Switcher.

Place as `/sdcard/main.py` (or `/sdcard/scripts/boot_maixos.py`) on your Yahboom K230.
Lets you launch the native 6 TOPS KPU + RVV 1.0 MaixCAM 2 Clone (`/sdcard/app/k230_maixcam2`),
check Wi-Fi IP for MaixVision IDE (`ws://<ip>:7899`), or drop into CanMV REPL.
"""
import os
import time

try:
    import image
    import network
    from media.display import Display
    from media.media import MediaManager
    from machine import TOUCH
    ON_K230 = True
except ImportError:
    ON_K230 = False

DISPLAY_W = 640
DISPLAY_H = 480
NATIVE_ELF = "/sdcard/app/k230_maixcam2"


def get_ip():
    if not ON_K230:
        return "127.0.0.1"
    try:
        sta = network.WLAN(network.STA_IF)
        if sta.active() and sta.isconnected():
            return sta.ifconfig()[0]
    except Exception:
        pass
    return "0.0.0.0"


def launch_native():
    if ON_K230:
        try:
            Display.deinit()
            MediaManager.deinit()
        except Exception:
            pass
    print("[BOOT] Launching MaixCAM 2 K230 Native ELF:", NATIVE_ELF)
    if hasattr(os, "system"):
        os.system(NATIVE_ELF)


def main():
    if not ON_K230:
        print("[HOST] boot_maixos.py syntax/host check OK")
        return

    Display.init(Display.ST7701, width=DISPLAY_W, height=DISPLAY_H, to_ide=True)
    MediaManager.init()
    tp = TOUCH(0)
    canvas = image.Image(DISPLAY_W, DISPLAY_H, image.ARGB8888)

    canvas.draw_rectangle(0, 0, DISPLAY_W, DISPLAY_H, color=(10, 14, 22), fill=True)
    canvas.draw_rectangle(0, 0, DISPLAY_W, 54, color=(16, 23, 36), fill=True)
    canvas.draw_string_advanced(18, 14, 24, "MAIXCAM 2 CLONE | CANMV-K230", color=(56, 189, 248))
    canvas.draw_string_advanced(24, 80, 20, f"IP: {get_ip()} | MaixVision WS :7899 | Web IDE :80", color=(34, 197, 94))
    canvas.draw_rectangle(24, 130, 592, 120, color=(22, 32, 50), fill=True)
    canvas.draw_rectangle(24, 130, 592, 120, color=(56, 189, 248), thickness=2)
    canvas.draw_string_advanced(44, 160, 24, "1. LAUNCH MAIXCAM 2 NATIVE OS (6T KPU+RVV)", color=(232, 238, 248))
    canvas.draw_string_advanced(44, 200, 16, "All 16 AI Models + MaixPy v4 + MaixVision IDE + 3D SfM", color=(148, 163, 184))

    canvas.draw_rectangle(24, 280, 592, 110, color=(22, 32, 50), fill=True)
    canvas.draw_rectangle(24, 280, 592, 110, color=(245, 158, 11), thickness=2)
    canvas.draw_string_advanced(44, 310, 24, "2. CANMV MICROPYTHON REPL / IDE MODE", color=(232, 238, 248))
    Display.show_image(canvas)

    deadline = time.ticks_ms() + 3500
    while time.ticks_diff(deadline, time.ticks_ms()) > 0:
        pts = tp.read(1)
        if pts:
            y = pts[0].y
            if y >= 275:
                print("[BOOT] Staying in CanMV MicroPython REPL")
                return
            break
        time.sleep_ms(30)

    launch_native()


if __name__ == "__main__":
    main()
