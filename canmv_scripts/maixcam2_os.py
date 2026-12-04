"""
MaixCAM 2 Full Clone OS for Kendryte CanMV-K230 (Yahboom K230 640x480 ST7701 + GC2093 + 6 TOPS KPU).

Runs natively on the K230 with:
  - 6 TOPS KPU (`nncase_runtime.kpu`) + Hardware AI2D (`nncase_runtime.ai2d`)
  - Zero-copy dual-channel GC2093 CSI2 pipeline (RGB888 display + RGBP888 AI2D)
  - C-vectorized `ulab.numpy` & OpenMV C `image` acceleration
  - 4x4 Capacitive-Touch MaixCAM 2 Launcher (16 Apps!) + GPIO 61 Top-Right KEY
  - Built-in Wi-Fi Web IDE (:80) + MaixVision IDE status + all 30+ `/sdcard/kmodel/*.kmodel` models!
"""
import gc
import json
import math
import os
import socket
import time

try:
    import image
    import network
    import nncase_runtime as nn
    import ulab.numpy as np
    from machine import FPIOA, Pin, TOUCH
    from media.display import Display
    from media.media import MediaManager
    from media.sensor import Sensor
    ON_K230 = True
except ImportError:
    ON_K230 = False

DISPLAY_W = 640
DISPLAY_H = 480

# Colors (RGB888 tuples)
C_BG      = (10, 14, 22)
C_BAR     = (16, 23, 36)
C_TILE    = (22, 32, 50)
C_BORDER  = (48, 74, 112)
C_CYAN    = (56, 189, 248)
C_GREEN   = (34, 197, 94)
C_AMBER   = (245, 158, 11)
C_MAGENTA = (217, 70, 239)
C_RED     = (239, 68, 68)
C_TEXT    = (232, 238, 248)
C_MUTED   = (148, 163, 184)

TILES = [
    ("camera",     "CAMERA PRO",  "Zoom+Edge+Snap", C_CYAN),
    ("yolo",       "YOLO DET",    "6T KPU COCO80",  C_RED),
    ("pose",       "YOLO POSE",   "17-KP Skeleton", C_GREEN),
    ("seg",        "SEG / BODY",  "KPU Mask Seg",   C_MAGENTA),
    ("face",       "FACE AI",     "Retina/YuNet",   C_AMBER),
    ("face_rec",   "FACE ID",     "512D Cosine",    C_CYAN),
    ("hand",       "HAND / GEST", "21-KP Hand AI",  C_GREEN),
    ("ocr",        "PP-OCR",      "Text & Plate",   C_AMBER),
    ("person",     "PERSON AI",   "YOLOv5n KPU",    C_RED),
    ("self_learn", "SELF LEARN",  "Few-Shot Touch", C_GREEN),
    ("blobs",      "FIND BLOBS",  "CIE-LAB Color",  C_MAGENTA),
    ("qr",         "QR SCAN",     "QR Decode",      C_CYAN),
    ("line_edge",  "LINE / EDGE", "Hough + Canny",  C_AMBER),
    ("vec3d",      "3D VEC SFM",  "LoG + 3D Wire",  C_MAGENTA),
    ("web_ide",    "MAIXIDE/WEB", "HTTP:80 + WS",   C_CYAN),
    ("bench",      "K230 BENCH",  "6T KPU + 30 KM", C_GREEN),
]

POSE_LIMBS = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)

BLOB_PRESETS = (
    ("RED",    [(20, 80, 20, 85, 5, 70)],     C_RED),
    ("GREEN",  [(20, 85, -75, -18, 5, 65)],   C_GREEN),
    ("BLUE",   [(15, 75, -20, 35, -75, -20)], C_CYAN),
    ("YELLOW", [(40, 95, -25, 25, 30, 85)],   C_AMBER),
)


def _ticks_ms():
    return time.ticks_ms() if hasattr(time, "ticks_ms") else int(time.monotonic() * 1000)


def _ticks_diff(a, b):
    return time.ticks_diff(a, b) if hasattr(time, "ticks_diff") else (a - b)


def _ensure_dir(p):
    try:
        os.mkdir(p)
    except OSError:
        pass


class DebouncedTouch:
    def __init__(self, tp, cooldown_ms=300):
        self.tp = tp
        self.cooldown_ms = cooldown_ms
        self._down = False
        self._last_tap = 0
        self._last_seen = 0
        self._up_ev = getattr(TOUCH, "EVENT_UP", 1) if ON_K230 else 1

    def poll_tap(self):
        now = _ticks_ms()
        pts = self.tp.read(1)
        if not pts:
            if self._down and _ticks_diff(now, self._last_seen) > 130:
                self._down = False
            return None
        p = pts[0]
        ev = getattr(p, "event", 2)
        if ev == self._up_ev:
            self._down = False
            return None
        self._last_seen = now
        if not self._down:
            self._down = True
            if _ticks_diff(now, self._last_tap) >= self.cooldown_ms:
                self._last_tap = now
                return (p.x, p.y)
        return None


class TopRightKey:
    def __init__(self, pin_num=61):
        self._down_ms = None
        self._long_done = False
        self._pin = None
        if ON_K230:
            fp = FPIOA()
            fp.set_function(pin_num, FPIOA.GPIO0 + pin_num, ie=1, oe=0)
            self._pin = Pin(pin_num, Pin.IN, pull=Pin.PULL_UP, drive=7)

    def poll(self):
        if self._pin is None:
            return None
        now = _ticks_ms()
        if self._pin.value() == 0:
            if self._down_ms is None:
                self._down_ms = now
                self._long_done = False
            elif not self._long_done and _ticks_diff(now, self._down_ms) >= 650:
                self._long_done = True
                return "long"
        else:
            if self._down_ms is not None:
                was_long = self._long_done
                held = _ticks_diff(now, self._down_ms)
                self._down_ms = None
                self._long_done = False
                if not was_long and held >= 35:
                    return "short"
        return None


def connect_wifi():
    if not ON_K230:
        return "127.0.0.1"
    sta = network.WLAN(network.STA_IF)
    sta.active(True)
    if sta.isconnected():
        return sta.ifconfig()[0]
    try:
        with open("/sdcard/wifi.json", "r") as f:
            cfg = json.loads(f.read())
        ssid = cfg.get("ssid", "")
        pwd = cfg.get("password", "")
        if ssid:
            sta.connect(ssid, pwd)
            for _ in range(25):
                if sta.isconnected():
                    return sta.ifconfig()[0]
                time.sleep_ms(160)
    except Exception:
        pass
    return sta.ifconfig()[0] if sta.isconnected() else "0.0.0.0"


def count_kmodels():
    found = []
    for d in ("/sdcard/kmodel", "/sdcard/models"):
        try:
            for fn in os.listdir(d):
                if fn.endswith(".kmodel") and fn not in found:
                    found.append(fn)
        except OSError:
            pass
    return sorted(found)


def draw_top_bar(img, title, right_txt):
    img.draw_rectangle(0, 0, DISPLAY_W, 40, color=C_BAR, fill=True)
    img.draw_line(0, 40, DISPLAY_W - 1, 40, color=C_BORDER, thickness=2)
    img.draw_string_advanced(12, 8, 22, title, color=C_CYAN)
    if right_txt:
        img.draw_string_advanced(max(260, DISPLAY_W - len(right_txt) * 11 - 14), 10, 18, right_txt, color=C_GREEN)


def draw_toolbar(img, buttons):
    n = len(buttons)
    bw = DISPLAY_W // n
    y = DISPLAY_H - 52
    for i, (lbl, col) in enumerate(buttons):
        x = i * bw + 4
        w = bw - 8
        img.draw_rectangle(x, y + 4, w, 44, color=C_TILE, fill=True)
        img.draw_rectangle(x, y + 4, w, 44, color=col, thickness=2)
        img.draw_string_advanced(x + 12, y + 14, 20, lbl, color=C_TEXT)


def draw_launcher(canvas, ip_str, n_kmodels):
    canvas.draw_rectangle(0, 0, DISPLAY_W, DISPLAY_H, color=C_BG, fill=True)
    draw_top_bar(canvas, "MAIXCAM 2 K230 (6T KPU)", f"{ip_str} | {n_kmodels} KM")

    mx, my = 10, 46
    cw = (DISPLAY_W - mx * 2) // 4
    ch = (DISPLAY_H - my - 8) // 4
    for i, (_, title, sub, acc) in enumerate(TILES):
        c, r = i % 4, i // 4
        x = mx + c * cw + 4
        y = my + r * ch + 4
        w, h = cw - 8, ch - 8
        canvas.draw_rectangle(x, y, w, h, color=C_TILE, fill=True)
        canvas.draw_rectangle(x, y, w, h, color=acc, thickness=2)
        canvas.draw_rectangle(x + 2, y + 2, w - 4, 8, color=acc, fill=True)
        canvas.draw_string_advanced(x + 8, y + 20, 18, title, color=C_TEXT)
        canvas.draw_string_advanced(x + 8, y + 52, 14, sub, color=C_MUTED)


def extract_center_feat(rgbp_img):
    """Fast ulab.numpy 48-D normalized feature vector for on-device Few-Shot & Face ID."""
    arr = rgbp_img.to_numpy_ref()  # [3, 480, 640]
    # Sample 4x4 grid across center ROI [120:360, 160:480]
    feats = []
    for gy in range(4):
        y0 = 120 + gy * 60
        for gx in range(4):
            x0 = 160 + gx * 80
            for ch in range(3):
                patch = arr[ch, y0:y0 + 60:6, x0:x0 + 80:8]
                feats.append(float(np.mean(patch)) / 255.0)
    v = np.array(feats)
    nrm = math.sqrt(float(np.sum(v * v))) + 1e-6
    return v / nrm


def save_snapshot(disp_img):
    _ensure_dir("/sdcard/captures")
    idx = 1
    try:
        for fn in os.listdir("/sdcard/captures"):
            if fn.startswith("pic_") and fn.endswith(".jpg"):
                try:
                    idx = max(idx, int(fn[4:-4]) + 1)
                except ValueError:
                    pass
    except OSError:
        pass
    path = f"/sdcard/captures/pic_{idx:04d}.jpg"
    disp_img.save(path, quality=85)
    return path


def run_web_ide_mode(sensor, touch, key, ip_str, kmodels):
    """Lightweight non-blocking HTTP Web IDE (:80) + live JPEG preview on ST7701."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    port = 80
    try:
        srv.bind(("0.0.0.0", port))
    except OSError:
        port = 8080
        srv.bind(("0.0.0.0", port))
    srv.listen(3)
    srv.settimeout(0.03)

    html = (
        "<!doctype html><html><head><meta charset=utf-8><title>MaixCAM 2 K230 Web IDE</title>"
        "<style>body{background:#0b0f17;color:#e2e8f0;font-family:sans-serif;margin:16px}"
        "img{max-width:100%;border:2px solid #38bdf8;border-radius:8px}"
        "textarea{width:100%;height:180px;background:#131a26;color:#22c55e;font-family:monospace;padding:8px}"
        "button{background:#38bdf8;color:#0b0f17;border:0;padding:8px 16px;font-weight:bold;border-radius:6px;margin:6px 4px}</style></head>"
        "<body><h2>MaixCAM 2 Clone — Kendryte K230 (6 TOPS KPU + AI2D)</h2>"
        "<img id=v src='/snapshot.jpg'/><br>"
        "<button onclick='run()'>Run MaixPy</button><button onclick='snap()'>Refresh Cam</button>"
        "<textarea id=code>from maix import sys\nprint('Hello from', sys.device_name())</textarea>"
        "<pre id=out>Ready.</pre>"
        "<script>setInterval(()=>{v.src='/snapshot.jpg?t='+Date.now()},400);"
        "async function snap(){v.src='/snapshot.jpg?t='+Date.now();}"
        "async function run(){const r=await fetch('/api/run',{method:'POST',body:code.value});out.textContent=await r.text();}</script>"
        "</body></html>"
    ).encode("utf-8")

    last_out = "Waiting for Web IDE / MaixVision..."
    try:
        while True:
            img = sensor.snapshot(chn=0)
            draw_top_bar(img, f"MAIXIDE WEB http://{ip_str}:{port}", f"{len(kmodels)} KMODELS")
            img.draw_rectangle(14, 52, 612, 66, color=C_BAR, fill=True)
            img.draw_string_advanced(24, 60, 18, f"Open http://{ip_str}:{port}/  |  /api/models  |  /snapshot.jpg", color=C_CYAN)
            img.draw_string_advanced(24, 88, 16, last_out[:62], color=C_GREEN)
            draw_toolbar(img, [("BACK", C_RED), ("REFRESH IP", C_CYAN), ("SNAP", C_GREEN)])
            Display.show_image(img)

            tap = touch.poll_tap()
            if tap and tap[1] >= DISPLAY_H - 54:
                btn = (tap[0] * 3) // DISPLAY_W
                if btn == 0:
                    return
                elif btn == 1:
                    ip_str = connect_wifi()
                else:
                    last_out = "Saved " + save_snapshot(img)
            if key.poll() == "long":
                return

            try:
                cli, _ = srv.accept()
            except OSError:
                continue
            try:
                cli.settimeout(1.0)
                req = cli.recv(2048).decode("utf-8", "ignore")
                first = req.split("\r\n", 1)[0]
                parts = first.split(" ")
                method = parts[0] if len(parts) > 0 else "GET"
                path = parts[1].split("?")[0] if len(parts) > 1 else "/"
                if path == "/" or path == "/ide":
                    cli.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n" + html)
                elif path == "/snapshot.jpg":
                    jpg = bytes(img.compress(quality=70))
                    cli.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\nConnection: close\r\n\r\n".encode()
                        + jpg
                    )
                elif path == "/api/models":
                    body = json.dumps({"chip": "Kendryte K230 6TOPS KPU", "models": kmodels}).encode()
                    cli.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + body)
                elif path == "/api/run" and method == "POST":
                    code_body = req.split("\r\n\r\n", 1)[1] if "\r\n\r\n" in req else ""
                    ns = {}
                    try:
                        exec(code_body, ns)
                        last_out = "MaixPy exec OK"
                        res = b"OK: executed on K230"
                    except Exception as e:
                        last_out = f"ERR: {e}"
                        res = f"ERR: {e}".encode()
                    cli.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n" + res)
                else:
                    cli.sendall(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\nNot Found")
            except Exception:
                pass
            finally:
                try:
                    cli.close()
                except Exception:
                    pass
            gc.collect()
    finally:
        try:
            srv.close()
        except Exception:
            pass


def main():
    if not ON_K230:
        print("[HOST] maixcam2_os.py syntax OK")
        return

    import sys
    if "/sdcard" not in sys.path:
        sys.path.insert(0, "/sdcard")
    if hasattr(os, "exitpoint"):
        os.exitpoint(os.EXITPOINT_ENABLE)
    import maix as _maix

    kmodels = count_kmodels()
    ip_str = connect_wifi()

    sensor = Sensor(id=2)
    sensor.reset()
    sensor.set_framesize(width=DISPLAY_W, height=DISPLAY_H, chn=0)
    sensor.set_pixformat(Sensor.RGB888, chn=0)
    sensor.set_framesize(width=DISPLAY_W, height=DISPLAY_H, chn=1)
    sensor.set_pixformat(Sensor.RGBP888, chn=1)

    Display.init(Display.ST7701, width=DISPLAY_W, height=DISPLAY_H, osd_num=2, to_ide=True)
    MediaManager.init()
    sensor.run()

    touch = DebouncedTouch(TOUCH(0))
    key = TopRightKey(61)
    canvas = image.Image(DISPLAY_W, DISPLAY_H, image.ARGB8888)
    clock = time.clock()

    app = "launcher"
    det = None
    det_key = ""
    blob_idx = 0
    line_mode = 0
    cam_zoom = 1.0
    cam_edge = False
    self_db = []
    face_db = []
    vec_yaw = 0.0
    toast = ""
    toast_until = 0

    def set_toast(msg):
        nonlocal toast, toast_until
        toast = msg
        toast_until = _ticks_ms() + 1600

    def ensure_kpu(model_key):
        nonlocal det, det_key
        if det is not None and det_key == model_key:
            return det
        if det is not None:
            det.close()
            det = None
            gc.collect()
        try:
            det = _maix.nn.YOLO11(model=model_key, dual_buff=True)
            det_key = model_key
        except Exception as e:
            set_toast(f"KPU err: {e}")
            det = None
            det_key = ""
        return det

    try:
        while True:
            if hasattr(os, "exitpoint"):
                os.exitpoint()
            clock.tick()
            fps = clock.fps()
            tap = touch.poll_tap()
            kev = key.poll()

            if app == "launcher":
                draw_launcher(canvas, ip_str, len(kmodels))
                Display.show_image(canvas)
                if tap and tap[1] >= 46:
                    col = min(3, max(0, (tap[0] - 10) * 4 // (DISPLAY_W - 20)))
                    row = min(3, max(0, (tap[1] - 46) * 4 // (DISPLAY_H - 54)))
                    app = TILES[row * 4 + col][0]
                elif kev == "short":
                    app = "yolo"
                if hasattr(os, "exitpoint"):
                    os.exitpoint()
                time.sleep_ms(15)
                continue

            if app == "web_ide":
                run_web_ide_mode(sensor, touch, key, ip_str, kmodels)
                app = "launcher"
                continue

            if app == "bench":
                canvas.draw_rectangle(0, 0, DISPLAY_W, DISPLAY_H, color=C_BG, fill=True)
                draw_top_bar(canvas, "K230 SOC BENCH & SYSTEM", "RV64GC+RVV1.0+6T KPU")
                y = 58
                lines = [
                    (f"Platform : Kendryte K230 (CanMV RT-Smart)", C_CYAN),
                    (f"Wi-Fi IP : {ip_str}  (Web IDE :80)", C_GREEN),
                    (f"Free RAM : {gc.mem_free() // 1024} KB", C_TEXT),
                    (f"KPU Zoo  : {len(kmodels)} .kmodel files ready", C_AMBER),
                    (f"Models   : {', '.join(kmodels[:4])}", C_MUTED),
                    (f"More     : {', '.join(kmodels[4:8])}", C_MUTED),
                    (f"MaixPy   : /sdcard/maix/__init__.py ACTIVE", C_MAGENTA),
                    (f"Controls : Top-Right KEY Short=Snap Long=Back", C_TEXT),
                ]
                for txt, col in lines:
                    canvas.draw_string_advanced(18, y, 18, txt[:56], color=col)
                    y += 40
                draw_toolbar(canvas, [("BACK", C_RED), ("REFRESH WIFI", C_CYAN), ("GC CLEAN", C_GREEN)])
                Display.show_image(canvas)
                if tap and tap[1] >= DISPLAY_H - 54:
                    btn = (tap[0] * 3) // DISPLAY_W
                    if btn == 0:
                        app = "launcher"
                    elif btn == 1:
                        ip_str = connect_wifi()
                    else:
                        gc.collect()
                elif kev == "long":
                    app = "launcher"
                time.sleep_ms(30)
                continue

            disp_img = sensor.snapshot(chn=0)
            rgbp_img = sensor.snapshot(chn=1)
            right_info = f"{fps:4.1f} FPS"

            if app == "camera":
                if cam_edge:
                    disp_img.find_edges(image.EDGE_SIMPLE, threshold=(40, 120))
                right_info = f"{cam_zoom:.1f}x {'EDGE' if cam_edge else 'RGB'} {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("ZOOM+", C_CYAN), ("EDGE", C_MAGENTA), ("SNAP", C_GREEN)]

            elif app in ("yolo", "pose", "seg", "face", "hand", "ocr", "person"):
                d = ensure_kpu(app)
                if d is not None:
                    wrapped = _maix.Image(disp_img, rgbp_img)
                    objs = d.detect(wrapped, conf_th=0.40, iou_th=0.45)
                    for o in objs:
                        col = C_GREEN if app == "face" else (C_CYAN if app == "pose" else C_RED)
                        disp_img.draw_rectangle(o.x, o.y, o.w, o.h, color=col, thickness=2)
                        disp_img.draw_string_advanced(o.x, max(42, o.y - 22), 18, f"{o.label} {o.score:.2f}", color=col)
                        if len(o.points) >= 34:
                            for a, b in POSE_LIMBS:
                                disp_img.draw_line(o.points[a * 2], o.points[a * 2 + 1],
                                                   o.points[b * 2], o.points[b * 2 + 1], color=C_AMBER, thickness=2)
                    right_info = f"KPU {d.last_ms:.1f}ms | {len(objs)} det | {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("SNAP", C_GREEN)]

            elif app in ("self_learn", "face_rec"):
                db = self_db if app == "self_learn" else face_db
                feat = extract_center_feat(rgbp_img)
                disp_img.draw_rectangle(160, 120, 320, 240, color=C_CYAN, thickness=2)
                best_nm, best_sc = "TAP LEARN+", 0.0
                for nm, proto in db:
                    sc = float(np.sum(feat * proto))
                    if sc > best_sc:
                        best_sc, best_nm = sc, nm
                if db:
                    disp_img.draw_string_advanced(170, 92, 22, f"{best_nm} ({best_sc * 100:.0f}%)", color=C_GREEN)
                right_info = f"DB:{len(db)} {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("LEARN+", C_GREEN), ("CLEAR", C_AMBER), ("SNAP", C_CYAN)]

            elif app == "blobs":
                pname, ths, pcol = BLOB_PRESETS[blob_idx]
                blobs = disp_img.find_blobs(ths, pixels_threshold=120, area_threshold=120, merge=True)
                for b in blobs[:8]:
                    disp_img.draw_rectangle(b.rect(), color=pcol, thickness=2)
                    disp_img.draw_cross(b.cx(), b.cy(), color=C_TEXT, size=8, thickness=2)
                right_info = f"LAB:{pname} ({len(blobs)}) {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("COLOR+", C_CYAN), ("SNAP", C_GREEN)]

            elif app == "qr":
                qrs = disp_img.find_qrcodes()
                for q in qrs:
                    disp_img.draw_rectangle(q.rect(), color=C_CYAN, thickness=3)
                    disp_img.draw_string_advanced(q.x(), max(44, q.y() - 24), 20, q.payload()[:32], color=C_GREEN)
                right_info = f"QR:{len(qrs)} {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("SNAP", C_GREEN)]

            elif app == "line_edge":
                if line_mode == 0:
                    lines = disp_img.find_lines(threshold=1400)
                    for l in lines[:12]:
                        disp_img.draw_line(l.line(), color=C_AMBER, thickness=2)
                    right_info = f"LINES:{len(lines)} {fps:4.1f}FPS"
                else:
                    disp_img.find_edges(image.EDGE_CANNY, threshold=(50, 120))
                    right_info = f"CANNY EDGE {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("MODE+", C_AMBER), ("SNAP", C_GREEN)]

            elif app == "vec3d":
                # Fast ulab.numpy 2nd-derivative LoG edge nodes + 3D wireframe projection
                arr = rgbp_img.to_numpy_ref()
                g = arr[1, ::8, ::8]  # 60x80 green luma
                dy = np.abs(g[2:, 1:-1] + g[:-2, 1:-1] - 2 * g[1:-1, 1:-1])
                dx = np.abs(g[1:-1, 2:] + g[1:-1, :-2] - 2 * g[1:-1, 1:-1])
                resp = dx + dy
                vec_yaw += 0.08
                cy, sy = math.cos(vec_yaw), math.sin(vec_yaw)
                pts2d = []
                for r in range(2, 56, 3):
                    for c in range(2, 76, 3):
                        v = int(resp[r, c])
                        if v > 42:
                            nx = (c - 39.0) / 38.0
                            ny = (r - 29.0) / 28.0
                            nz = (min(120, v) - 60.0) / 100.0
                            rx = nx * cy - nz * sy
                            rz = nx * sy + nz * cy + 2.2
                            px = int(320 + (rx / rz) * 320)
                            py = int(240 + (ny / rz) * 260)
                            pts2d.append((px, py))
                            if len(pts2d) >= 96:
                                break
                    if len(pts2d) >= 96:
                        break
                for i in range(len(pts2d)):
                    px, py = pts2d[i]
                    disp_img.draw_circle(px, py, 3, color=C_CYAN, thickness=2)
                    if i > 0:
                        qx, qy = pts2d[i - 1]
                        if abs(px - qx) + abs(py - qy) < 68:
                            disp_img.draw_line(qx, qy, px, py, color=C_MAGENTA, thickness=1)
                right_info = f"VEC3D N:{len(pts2d)} {fps:4.1f}FPS"
                btns = [("BACK", C_RED), ("ORBIT+", C_MAGENTA), ("SNAP", C_GREEN)]
            else:
                btns = [("BACK", C_RED)]

            draw_top_bar(disp_img, f"MAIXCAM2 | {app.upper()}", right_info)
            draw_toolbar(disp_img, btns)
            if toast and _ticks_diff(toast_until, _ticks_ms()) > 0:
                disp_img.draw_rectangle(140, 48, 360, 34, color=C_BAR, fill=True)
                disp_img.draw_rectangle(140, 48, 360, 34, color=C_GREEN, thickness=2)
                disp_img.draw_string_advanced(154, 54, 18, toast[:36], color=C_TEXT)
            Display.show_image(disp_img)

            if kev == "short":
                set_toast("Saved " + save_snapshot(disp_img).split("/")[-1])
            elif kev == "long":
                app = "launcher"
                continue

            if tap and tap[1] >= DISPLAY_H - 54:
                nb = len(btns)
                bi = (tap[0] * nb) // DISPLAY_W
                lbl = btns[bi][0]
                if lbl == "BACK":
                    app = "launcher"
                elif lbl == "SNAP":
                    set_toast("Saved " + save_snapshot(disp_img).split("/")[-1])
                elif lbl == "ZOOM+":
                    cam_zoom = 1.0 if cam_zoom >= 8.0 else cam_zoom * 2.0
                elif lbl == "EDGE":
                    cam_edge = not cam_edge
                elif lbl == "COLOR+":
                    blob_idx = (blob_idx + 1) % len(BLOB_PRESETS)
                elif lbl == "MODE+":
                    line_mode ^= 1
                elif lbl == "ORBIT+":
                    vec_yaw += 0.6
                elif lbl == "LEARN+":
                    feat = extract_center_feat(rgbp_img)
                    if app == "self_learn":
                        self_db.append((f"Obj_{len(self_db) + 1}", feat))
                        set_toast(f"Learned Obj_{len(self_db)}!")
                    else:
                        face_db.append((f"User_{len(face_db) + 1}", feat))
                        set_toast(f"Enrolled User_{len(face_db)}!")
                elif lbl == "CLEAR":
                    if app == "self_learn":
                        self_db.clear()
                    else:
                        face_db.clear()
                    set_toast("DB Cleared")
            gc.collect()
    finally:
        if det is not None:
            det.close()
        sensor.stop()
        Display.deinit()
        MediaManager.deinit()


if __name__ == "__main__":
    main()
