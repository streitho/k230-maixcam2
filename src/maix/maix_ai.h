#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MAIX_AI_MODEL_FACE = 0,            /* RetinaFace / YuNet Face Detector (boxes + 5 landmarks) */
    MAIX_AI_MODEL_PEDESTRIAN = 1,      /* Person / Pedestrian Detector (YOLOv5n) */
    MAIX_AI_MODEL_YOLO11 = 2,          /* YOLO11 Detect */
    MAIX_AI_MODEL_YOLO26 = 3,          /* YOLO26 Detect */
    MAIX_AI_MODEL_YOLOV8 = 4,          /* YOLOv8 Detect (COCO-80) */
    MAIX_AI_MODEL_YOLOV5 = 5,          /* YOLOv5 Detect */
    MAIX_AI_MODEL_POSE = 6,            /* YOLO11 / YOLOv8 / YOLO26 Pose (17 COCO keypoints) */
    MAIX_AI_MODEL_SEG = 7,             /* YOLO Seg / BodySeg */
    MAIX_AI_MODEL_OBB = 8,             /* YOLO11 / YOLOv8 / YOLO26 Oriented Bounding Box */
    MAIX_AI_MODEL_FACE_LANDMARKS = 9,  /* Face Landmarks + Pose + Emotion */
    MAIX_AI_MODEL_FACE_RECOGNIZER = 10,/* 512-D RVV Face Recognition Database */
    MAIX_AI_MODEL_HAND_LANDMARKS = 11, /* 21-Keypoint Hand Skeleton & Gesture */
    MAIX_AI_MODEL_PP_OCR = 12,         /* PP-OCR Text & License Plate Recognition */
    MAIX_AI_MODEL_NANOTRACK = 13,      /* NanoTrack Single-Object Tracker */
    MAIX_AI_MODEL_CLASSIFIER = 14,     /* ImageNet / Fruit / Flower Classifier */
    MAIX_AI_MODEL_SELF_LEARN = 15,     /* On-Device Few-Shot Self-Learning Classifier */
    MAIX_AI_MODEL_SPEECH = 16,         /* Audio Keyword Spotting (KWS) */
    MAIX_AI_MODEL_COUNT
} maix_ai_model_t;

#define MAIX_AI_MAX_KEYPOINTS 21

typedef struct {
    int x, y, w, h;
    int class_id;
    float score;
    float angle_rad;                        /* Used by YOLO-OBB */
    char label[48];
    int num_keypoints;                      /* Up to 21 (5 face, 17 pose, 21 hand) */
    int keypoints[MAIX_AI_MAX_KEYPOINTS * 2]; /* x0,y0, x1,y1, ... */
} maix_ai_det_t;

typedef struct {
    char id[48];
    char name[64];
    char model_type[32];
    char model_path[160];
    char mud_path[160];
    char labels[256];
    maix_ai_model_t family;
    int input_w;
    int input_h;
    bool kmodel_exists;
    bool valid;
} maix_mud_info_t;

typedef struct {
    bool kpu_hw_ready;
    bool ai2d_hw_active;
    bool dual_buff_enabled;
    int catalog_count;
    int installed_kmodels;
    maix_ai_model_t active_model;
    char active_name[64];
    char active_path[160];
    float last_ai2d_ms;
    float last_kpu_ms;
    float last_total_ms;
} maix_ai_status_t;

/* Initialize K230 6 TOPS KPU model zoo & scan /sdcard/models + /root/models + ./models */
void maix_ai_init(const char *extra_models_dir);
void maix_ai_shutdown(void);

/* Enable/disable MaixCAM 2 dual-buffer asynchronous KPU inference pipeline */
void maix_ai_set_dual_buff(bool enable);
bool maix_ai_get_dual_buff(void);

/* Run 6 TOPS K230 KPU + Hardware AI2D inference on RGB565 frame */
int maix_ai_detect(maix_ai_model_t model, const uint16_t *rgb565, int w, int h,
                   float conf_th, maix_ai_det_t *out_dets, int max_dets,
                   float *out_infer_ms);

/* Run inference by explicit .mud or .kmodel path (used by MaixPy nn.YOLO11(model=...)) */
int maix_ai_detect_spec(const char *model_spec, const uint16_t *rgb565, int w, int h,
                        float conf_th, float iou_th,
                        maix_ai_det_t *out_dets, int max_dets, float *out_infer_ms);

/* Parse MaixCAM 2 `.mud` INI manifest */
bool maix_ai_parse_mud(const char *mud_path, maix_mud_info_t *out);

/* Resolve model name or .mud/.kmodel path to family */
maix_ai_model_t maix_ai_resolve_model(const char *model_spec);
const char *maix_ai_model_name(maix_ai_model_t m);

/* Query model zoo catalog and live KPU telemetry */
int maix_ai_list_models(maix_mud_info_t *out_list, int max_items);
void maix_ai_get_status(maix_ai_status_t *out);
bool maix_ai_select_model_by_id(const char *id);

/* Self-Learning Few-Shot Classifier & Face Recognizer (RVV 1.0 Cosine Similarity DB) */
int  maix_ai_selflearn_add_class(const char *name, const uint16_t *rgb565, int w, int h);
int  maix_ai_selflearn_add_sample(int class_id, const uint16_t *rgb565, int w, int h);
void maix_ai_selflearn_clear(void);
int  maix_ai_selflearn_count(void);
int  maix_ai_selflearn_classify(const uint16_t *rgb565, int w, int h,
                                char *out_name, size_t name_cap, float *out_score);

/* Face Recognizer enrollment API */
int  maix_ai_face_enroll(const char *person_name, const uint16_t *rgb565, int w, int h);
void maix_ai_face_clear_db(void);
int  maix_ai_face_db_count(void);

/* NanoTrack target initialization (tap box on screen) */
void maix_ai_nanotrack_init(const uint16_t *rgb565, int w, int h, int x, int y, int bw, int bh);

#ifdef __cplusplus
}
#endif
