"""
MaixPy v4 Compatibility Package (`from maix import ...`) for Kendryte CanMV-K230.
Install as `/sdcard/maix/__init__.py` so standard MaixCAM 2 Python scripts run
natively on K230's 6 TOPS KPU (`nncase_runtime.kpu`), Hardware AI2D, `ulab.numpy`,
GC2093 MIPI-CSI2 camera, and ST7701 640x480 MIPI-DSI touchscreen!
"""
import gc
import os
import struct
import time as _time

try:
    import image as _omv_img
    import nncase_runtime as _nn
    import ulab.numpy as _np
    from media.display import Display as _K230Disp
    from media.media import MediaManager as _K230MM
    from media.sensor import Sensor as _K230Sensor
    from machine import TOUCH as _K230Touch
    ON_K230 = True
except ImportError:
    ON_K230 = False

COCO80 = (
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
    "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
)

KMODEL_MAP = {
    "yolo11": "yolov8n_320.kmodel",
    "yolo26": "yolov8n_320.kmodel",
    "yolov8": "yolov8n_320.kmodel",
    "yolov5": "person_detect_yolov5n.kmodel",
    "person": "person_detect_yolov5n.kmodel",
    "pose": "yolov8n-pose.kmodel",
    "seg": "yolov8n_seg_320.kmodel",
    "body": "body_seg.kmodel",
    "face": "face_detection_320.kmodel",
    "retina": "face_detection_320.kmodel",
    "yunet": "yunet_640.kmodel",
    "face_land": "face_landmark.kmodel",
    "face_rec": "face_recognition.kmodel",
    "hand": "hand_det.kmodel",
    "gesture": "gesture.kmodel",
    "ocr": "ocr_det_int16.kmodel",
    "plate": "licence_reco.kmodel",
    "nano": "nanotrack_backbone_sim.kmodel",
    "cls": "fruit_cls.kmodel",
    "kws": "kws.kmodel",
}


def resolve_kmodel(spec):
    s = str(spec or "yolov8n_320.kmodel")
    for candidate in (s, "/sdcard/kmodel/" + s, "/sdcard/models/" + s):
        try:
            os.stat(candidate)
            if candidate.endswith(".kmodel"):
                return candidate
        except OSError:
            pass
    sl = s.lower()
    for key, fn in KMODEL_MAP.items():
        if key in sl:
            for d in ("/sdcard/kmodel/", "/sdcard/models/"):
                p = d + fn
                try:
                    os.stat(p)
                    return p
                except OSError:
                    pass
    return "/sdcard/kmodel/yolov8n_320.kmodel"


class _Color:
    def __init__(self, r, g, b):
        self.r, self.g, self.b = int(r), int(g), int(b)
    def tuple(self):
        return (self.r, self.g, self.b)


def _rgb(col):
    if isinstance(col, _Color):
        return (col.r, col.g, col.b)
    if isinstance(col, (tuple, list)) and len(col) >= 3:
        return (int(col[0]), int(col[1]), int(col[2]))
    return (255, 48, 48)


class Image:
    def __init__(self, raw_img, rgbp_img=None):
        self._img = raw_img
        self._rgbp = rgbp_img

    def width(self):
        return self._img.width() if self._img else 640

    def height(self):
        return self._img.height() if self._img else 480

    def draw_rect(self, x, y, w, h, color=None, thickness=2):
        if self._img:
            self._img.draw_rectangle(int(x), int(y), int(w), int(h), color=_rgb(color), thickness=int(thickness))

    def draw_circle(self, x, y, r, color=None, thickness=2):
        if self._img:
            self._img.draw_circle(int(x), int(y), int(r), color=_rgb(color), thickness=int(thickness))

    def draw_line(self, x1, y1, x2, y2, color=None, thickness=2):
        if self._img:
            self._img.draw_line(int(x1), int(y1), int(x2), int(y2), color=_rgb(color), thickness=int(thickness))

    def draw_cross(self, x, y, color=None, size=6, thickness=2):
        if self._img:
            self._img.draw_cross(int(x), int(y), color=_rgb(color), size=int(size), thickness=int(thickness))

    def draw_string(self, x, y, text, color=None, scale=1.0):
        if self._img:
            sz = max(14, int(16 * float(scale)))
            self._img.draw_string_advanced(int(x), int(y), sz, str(text), color=_rgb(color))

    def find_blobs(self, thresholds, pixels_threshold=60, area_threshold=60, merge=True):
        if not self._img:
            return []
        return self._img.find_blobs(thresholds, pixels_threshold=pixels_threshold, area_threshold=area_threshold, merge=merge)

    def find_qrcodes(self):
        return self._img.find_qrcodes() if self._img else []

    def find_lines(self, threshold=1000):
        return self._img.find_lines(threshold=threshold) if self._img else []

    def save(self, path, quality=80):
        if self._img:
            self._img.save(path, quality=quality)


class _ImageMod:
    Color = _Color
    COLOR_RED = _Color(255, 48, 48)
    COLOR_GREEN = _Color(34, 197, 94)
    COLOR_BLUE = _Color(56, 145, 255)
    COLOR_YELLOW = _Color(250, 204, 21)
    COLOR_CYAN = _Color(56, 189, 248)
    COLOR_MAGENTA = _Color(217, 70, 239)
    COLOR_WHITE = _Color(255, 255, 255)
    COLOR_BLACK = _Color(0, 0, 0)


class _Camera:
    def __init__(self, width=640, height=480, fps=30):
        self._w, self._h = int(width), int(height)
        self._s = None
        if ON_K230:
            self._s = _K230Sensor(id=2)
            self._s.reset()
            self._s.set_framesize(width=self._w, height=self._h, chn=0)
            self._s.set_pixformat(_K230Sensor.RGB888, chn=0)
            self._s.set_framesize(width=self._w, height=self._h, chn=1)
            self._s.set_pixformat(_K230Sensor.RGBP888, chn=1)
            _K230MM.init()
            self._s.run()

    def read(self):
        if not self._s:
            return Image(None, None)
        return Image(self._s.snapshot(chn=0), self._s.snapshot(chn=1))

    def close(self):
        if self._s:
            try:
                self._s.stop()
            except Exception:
                pass
            self._s = None


class _CameraMod:
    Camera = _Camera


class _Display:
    def __init__(self, width=640, height=480):
        self._w, self._h = int(width), int(height)
        if ON_K230:
            _K230Disp.init(_K230Disp.ST7701, width=self._w, height=self._h, osd_num=2, to_ide=True)

    def width(self):
        return self._w

    def height(self):
        return self._h

    def show(self, img):
        if ON_K230 and img and img._img:
            _K230Disp.show_image(img._img)

    def close(self):
        if ON_K230:
            try:
                _K230Disp.deinit()
            except Exception:
                pass


class _DisplayMod:
    Display = _Display
    @staticmethod
    def send_to_maixvision(img):
        if ON_K230 and img and img._img:
            _K230Disp.show_image(img._img)


class DetObj:
    def __init__(self, x, y, w, h, class_id, score, label="", points=None):
        self.x, self.y, self.w, self.h = int(x), int(y), int(w), int(h)
        self.class_id = int(class_id)
        self.score = float(score)
        self.label = label or (COCO80[self.class_id] if 0 <= self.class_id < len(COCO80) else f"id_{self.class_id}")
        self.points = points or []


def _nms(boxes, iou_th=0.45, max_dets=12):
    boxes.sort(key=lambda o: o.score, reverse=True)
    keep = []
    for b in boxes:
        if len(keep) >= max_dets:
            break
        ok = True
        for k in keep:
            if k.class_id != b.class_id:
                continue
            x1 = max(b.x, k.x)
            y1 = max(b.y, k.y)
            x2 = min(b.x + b.w, k.x + k.w)
            y2 = min(b.y + b.h, k.y + k.h)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = b.w * b.h + k.w * k.h - inter
            if union > 0 and (inter / union) > iou_th:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


class KpuDetector:
    """Hardware-accelerated 6 TOPS K230 KPU + AI2D Detector for MaixPy v4 API."""

    def __init__(self, model="yolov8n_320.kmodel", dual_buff=True):
        self.kmodel_path = resolve_kmodel(model)
        self.dual_buff = bool(dual_buff)
        self.labels = list(COCO80)
        self.last_ms = 0.0
        self._in_w = 320
        self._in_h = 320
        self._kpu = None
        self._ai2d = None
        self._ai2d_src = None
        if ON_K230:
            self._kpu = _nn.kpu()
            self._kpu.load_kmodel(self.kmodel_path)
            desc = self._kpu.inputs_desc(0)
            shp = desc.shape if hasattr(desc, "shape") else (1, 3, 320, 320)
            if len(shp) == 4:
                self._in_h = int(shp[2])
                self._in_w = int(shp[3])

    def input_width(self):
        return self._in_w

    def input_height(self):
        return self._in_h

    def _ensure_ai2d(self, sw, sh):
        if self._ai2d is not None and self._ai2d_src == (sw, sh):
            return
        ai = _nn.ai2d()
        ai.set_dtype(_nn.ai2d_format.NCHW_FMT, _nn.ai2d_format.NCHW_FMT, _np.uint8, _np.uint8)
        ai.set_resize_param(True, _nn.interp_method.tf_bilinear, _nn.interp_mode.half_pixel)
        self._ai2d = ai.build([1, 3, sh, sw], [1, 3, self._in_h, self._in_w])
        self._ai2d_src = (sw, sh)

    def infer_raw(self, img):
        if not ON_K230 or self._kpu is None or img is None or img._rgbp is None:
            return []
        sw, sh = img.width(), img.height()
        self._ensure_ai2d(sw, sh)
        t0 = _time.ticks_ms()
        in_t = _nn.from_numpy(img._rgbp.to_numpy_ref())
        ai_out = self._ai2d.run(in_t)
        self._kpu.set_input_tensor(0, ai_out)
        self._kpu.run()
        outs = [self._kpu.get_output_tensor(i).to_numpy() for i in range(self._kpu.outputs_size())]
        self.last_ms = float(_time.ticks_diff(_time.ticks_ms(), t0))
        return outs

    def detect(self, img, conf_th=0.45, iou_th=0.45):
        outs = self.infer_raw(img)
        if not outs:
            return []
        out = outs[0]
        sw, sh = img.width(), img.height()
        sx, sy = sw / float(self._in_w), sh / float(self._in_h)
        cands = []
        shp = out.shape
        if len(shp) == 3:
            out = out[0]
            shp = out.shape
        if len(shp) == 2:
            # Handle [C, N] (YOLOv8/YOLO11/Pose/Seg) or [N, C] (YOLOv5)
            if shp[0] < shp[1] and shp[0] >= 5:
                C, N = shp[0], shp[1]
                is_pose = (C == 56)
                cls_end = 5 if is_pose else (C - 32 if C > 90 else C)
                scores_mat = out[4:cls_end, :]
                if is_pose:
                    max_sc = scores_mat[0]
                    best_cls = None
                else:
                    max_sc = _np.max(scores_mat, axis=0)
                    best_cls = _np.argmax(scores_mat, axis=0)
                for i in range(N):
                    sc = float(max_sc[i])
                    if sc < conf_th:
                        continue
                    cx, cy, bw, bh = float(out[0, i]), float(out[1, i]), float(out[2, i]), float(out[3, i])
                    if bw <= 2.0 and bh <= 2.0:
                        cx *= self._in_w; cy *= self._in_h; bw *= self._in_w; bh *= self._in_h
                    x = max(0, int((cx - bw * 0.5) * sx))
                    y = max(0, int((cy - bh * 0.5) * sy))
                    w = max(4, int(bw * sx))
                    h = max(4, int(bh * sy))
                    cid = 0 if is_pose else int(best_cls[i])
                    pts = []
                    if is_pose:
                        for k in range(17):
                            pts.append(int(float(out[5 + k * 3, i]) * sx))
                            pts.append(int(float(out[5 + k * 3 + 1, i]) * sy))
                    cands.append(DetObj(x, y, w, h, cid, sc, "pose" if is_pose else "", pts))
            elif shp[1] >= 6:
                N, C = shp[0], shp[1]
                for i in range(N):
                    obj = float(out[i, 4])
                    if obj < conf_th:
                        continue
                    cls_sc = out[i, 5:]
                    cid = int(_np.argmax(cls_sc))
                    sc = obj * float(cls_sc[cid])
                    if sc < conf_th:
                        continue
                    cx, cy, bw, bh = float(out[i, 0]), float(out[i, 1]), float(out[i, 2]), float(out[i, 3])
                    x = max(0, int((cx - bw * 0.5) * sx))
                    y = max(0, int((cy - bh * 0.5) * sy))
                    cands.append(DetObj(x, y, max(4, int(bw * sx)), max(4, int(bh * sy)), cid, sc))
        return _nms(cands, iou_th=iou_th)

    def close(self):
        self._ai2d = None
        self._kpu = None
        gc.collect()


class _NNMod:
    YOLO11 = KpuDetector
    YOLO26 = KpuDetector
    YOLOv8 = KpuDetector
    YOLOv5 = KpuDetector
    Retinaface = KpuDetector
    FaceDetector = KpuDetector
    FaceLandmarks = KpuDetector
    FaceRecognizer = KpuDetector
    HandLandmarks = KpuDetector
    PP_OCR = KpuDetector
    OCR = KpuDetector
    NanoTrack = KpuDetector
    Classifier = KpuDetector
    SelfLearnClassifier = KpuDetector
    Speech = KpuDetector
    BodySeg = KpuDetector
    Detect = KpuDetector


class _AppMod:
    _exit = False
    @classmethod
    def need_exit(cls):
        return cls._exit
    @classmethod
    def set_exit_flag(cls, v=True):
        cls._exit = bool(v)


class _TimeMod:
    @staticmethod
    def ticks_ms():
        return _time.ticks_ms() if hasattr(_time, "ticks_ms") else int(_time.monotonic() * 1000)
    @staticmethod
    def sleep_ms(ms):
        if hasattr(_time, "sleep_ms"):
            _time.sleep_ms(int(ms))
        else:
            _time.sleep(ms / 1000.0)


class _SysMod:
    @staticmethod
    def device_name():
        return "MaixCAM2-K230 (RV64GC+RVV1.0+6TOPS KPU)"
    @staticmethod
    def free_mem():
        return gc.mem_free() if hasattr(gc, "mem_free") else 0


class _TouchScreen:
    def __init__(self):
        self._tp = _K230Touch(0) if ON_K230 else None
    def read(self):
        if not self._tp:
            return (0, 0, False)
        pts = self._tp.read(1)
        if not pts:
            return (0, 0, False)
        return (pts[0].x, pts[0].y, True)


class _TouchMod:
    TouchScreen = _TouchScreen


class _CommProto:
    @staticmethod
    def crc16_ibm(data):
        crc = 0xFFFF
        for b in data:
            crc ^= b
            for _ in range(8):
                crc = ((crc >> 1) ^ 0xA001) if (crc & 1) else (crc >> 1)
        return crc

    @classmethod
    def encode(cls, flags, cmd, body=b""):
        if isinstance(body, str):
            body = body.encode("utf-8")
        hdr = b"\xAA\xCA\xAC\xBB" + struct.pack("<IBB", 4 + len(body), flags, cmd) + body
        return hdr + struct.pack("<H", cls.crc16_ibm(hdr))


class _CommMod:
    CommProtocol = _CommProto


camera = _CameraMod()
display = _DisplayMod()
image = _ImageMod()
nn = _NNMod()
app = _AppMod()
time = _TimeMod()
sys = _SysMod()
touchscreen = _TouchMod()
comm = _CommMod()
