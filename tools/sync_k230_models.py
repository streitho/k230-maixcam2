#!/usr/bin/env python3
"""
MaixCAM 2 -> Kendryte K230 Model Zoo Sync & .mud Manifest Generator.

Downloads official pre-compiled nncase v2.11 .kmodel files from
`canmv-k230/nncase_kmodels_v2_11` and generates MaixCAM 2-compatible `.mud`
manifests so `nn.YOLO11`, `nn.YOLO26`, `nn.YOLOv8`, `nn.YOLOv5`, `nn.Retinaface`,
`nn.FaceLandmarks`, `nn.FaceRecognizer`, `nn.HandLandmarks`, `nn.PP_OCR`,
`nn.NanoTrack`, `nn.Classifier`, `nn.SelfLearnClassifier`, `nn.BodySeg`, and
`nn.Speech` run natively on the K230 6 TOPS KPU!
"""
import argparse
import os
import urllib.request
from pathlib import Path

RAW_BASE = "https://raw.githubusercontent.com/canmv-k230/nncase_kmodels_v2_11/v2.11.0/ai_poc/kmodel"

MODEL_ZOO = [
    ("yolo11n",         "yolo11",         "fruit_det_yolo11n_320.kmodel",   320, 320, "YOLO11n Detect"),
    ("yolo26n",         "yolo26",         "yolo26n.kmodel",                 320, 320, "YOLO26n Detect"),
    ("yolov8n",         "yolov8",         "yolov8n_320.kmodel",             320, 320, "YOLOv8n COCO-80"),
    ("yolov5n_person",  "yolov5",         "person_detect_yolov5n.kmodel",   320, 320, "YOLOv5n Person"),
    ("yolo11n_pose",    "yolo11_pose",    "yolo11n-pose.kmodel",            320, 320, "YOLO11n Pose 17-KP"),
    ("yolov8n_seg",     "yolov8_seg",     "yolov8n_seg_320.kmodel",         320, 320, "YOLOv8n Segmentation"),
    ("yolo11n_obb",     "yolo11_obb",     "yolo11n-obb.kmodel",             320, 320, "YOLO11n OBB"),
    ("retinaface",      "retinaface",     "face_detection_320.kmodel",      320, 320, "RetinaFace 320"),
    ("face_landmarks",  "face_landmarks", "face_landmark.kmodel",           192, 192, "Face Landmarks"),
    ("face_recognizer", "face_rec",       "face_recognition.kmodel",        112, 112, "Face Recognizer"),
    ("hand_landmarks",  "hand_landmarks", "hand_det.kmodel",                320, 320, "Hand Detector & KP"),
    ("pp_ocr",          "pp_ocr",         "ocr_det.kmodel",                 640, 640, "PP-OCR Detector"),
    ("nanotrack",       "nanotrack",      "nanotrack_backbone_sim.kmodel",  127, 127, "NanoTrack Backbone"),
    ("classifier",      "classifier",     "fruit_cls_yolo11n_224.kmodel",   224, 224, "YOLO11n Classifier"),
    ("self_learn",      "self_learn",     "feature.kmodel",                 224, 224, "Self-Learn Feature"),
    ("speech_kws",      "kws",            "kws.kmodel",                      40,  30, "Speech KWS"),
]

EXTRA_KMODELS = [
    "yunet_640.kmodel",
    "handkp_det.kmodel",
    "gesture.kmodel",
    "ocr_rec.kmodel",
    "nanotracker_head_calib_k230.kmodel",
    "body_seg.kmodel",
    "face_pose.kmodel",
    "face_emotion.kmodel",
]


def write_mud(out_dir: Path, mid: str, mtype: str, kmodel: str, w: int, h: int, title: str):
    mud = out_dir / f"{mid}.mud"
    mud.write_text(
        f"[basic]\n"
        f"type = kmodel\n"
        f"model = {kmodel}\n"
        f"name = {title}\n\n"
        f"[extra]\n"
        f"model_type = {mtype}\n"
        f"input_type = rgb\n"
        f"input_w = {w}\n"
        f"input_h = {h}\n"
        f"mean = 0,0,0\n"
        f"scale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n",
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser(description="Generate MaixCAM2 .mud manifests and optionally download K230 .kmodel files")
    ap.add_argument("--out-dir", default="models", help="Output directory for .mud and .kmodel files")
    ap.add_argument("--download", action="store_true", help="Download precompiled K230 .kmodel binaries from GitHub")
    ap.add_argument("--copy-from", default="", help="Copy .kmodel files from local k230_sdk kmodel directory")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for mid, mtype, kmodel, w, h, title in MODEL_ZOO:
        write_mud(out, mid, mtype, kmodel, w, h, title)
        dst = out / kmodel
        if args.copy_from:
            src = Path(args.copy_from) / kmodel
            if src.exists() and not dst.exists():
                dst.write_bytes(src.read_bytes())
                print(f"[COPY] {kmodel} ({dst.stat().st_size // 1024} KB)")
        elif args.download and not dst.exists():
            url = f"{RAW_BASE}/{kmodel}"
            print(f"[DL] {url} -> {dst}")
            try:
                urllib.request.urlretrieve(url, str(dst))
            except Exception as e:
                print(f"[WARN] Failed to download {kmodel}: {e}")

    if args.copy_from or args.download:
        for kmodel in EXTRA_KMODELS:
            dst = out / kmodel
            if args.copy_from:
                src = Path(args.copy_from) / kmodel
                if src.exists() and not dst.exists():
                    dst.write_bytes(src.read_bytes())
                    print(f"[COPY] {kmodel} ({dst.stat().st_size // 1024} KB)")
            elif args.download and not dst.exists():
                url = f"{RAW_BASE}/{kmodel}"
                try:
                    urllib.request.urlretrieve(url, str(dst))
                except Exception as e:
                    print(f"[WARN] Failed to download {kmodel}: {e}")

    print(f"[OK] Generated {len(MODEL_ZOO)} MaixCAM2 .mud manifests in {out}")


if __name__ == "__main__":
    main()
