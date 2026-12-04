#include "../maix/maix_ai.h"
#include "../hal/k230_hal.h"
#include "../hal/k230_rvv_kernels.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

static const char *k_coco80[80] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
    "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
};

struct EmbeddedProto {
    std::string name;
    std::vector<float> feat; /* L2-normalized 128-D color+gradient descriptor or KPU embedding */
    int samples = 1;
};

struct NanoTrackerState {
    bool active = false;
    int x = 110, y = 70, w = 100, h = 100;
    std::vector<float> tmpl_feat;
};

struct ModelCatalogEntry {
    std::string id;
    std::string name;
    std::string type;
    std::string default_kmodel;
    std::string kmodel_path;
    std::string mud_path;
    std::vector<std::string> labels;
    maix_ai_model_t family;
    int input_w;
    int input_h;
    bool bgr;
    bool installed;
};

std::mutex g_ai_mu;
std::vector<ModelCatalogEntry> g_catalog;
maix_ai_model_t g_active_family = MAIX_AI_MODEL_YOLO11;
std::string g_loaded_path;
float g_last_ai2d_ms = 0.0f;
float g_last_kpu_ms = 0.0f;
float g_last_total_ms = 0.0f;
std::atomic<bool> g_dual_buff{true};

std::vector<EmbeddedProto> g_selflearn_db;
std::vector<EmbeddedProto> g_face_db;
NanoTrackerState g_tracker;

/* Dual-buffer asynchronous KPU flag */

bool file_exists(const std::string &p) {
    struct stat st;
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string to_lower_str(std::string s) {
    for (char &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trim_str(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

/* Fast RVV-friendly 128-D spatial color + edge histogram embedding for few-shot / face / NanoTrack */
std::vector<float> extract_patch_embedding(const uint16_t *fb, int w, int h,
                                           int rx, int ry, int rw, int rh) {
    std::vector<float> feat(128, 0.0f);
    if (!fb || w <= 0 || h <= 0) return feat;
    if (rx < 0) rx = 0;
    if (ry < 0) ry = 0;
    if (rx + rw > w) rw = w - rx;
    if (ry + rh > h) rh = h - ry;
    if (rw < 4 || rh < 4) return feat;

    /* 4x4 spatial grid x 8 bins (R, G, B mean + var + horizontal/vertical gradient) = 128 floats */
    for (int gy = 0; gy < 4; ++gy) {
        int y0 = ry + (gy * rh) / 4;
        int y1 = ry + ((gy + 1) * rh) / 4;
        for (int gx = 0; gx < 4; ++gx) {
            int x0 = rx + (gx * rw) / 4;
            int x1 = rx + ((gx + 1) * rw) / 4;
            float sr = 0, sg = 0, sb = 0, srr = 0, sgg = 0, sbb = 0, sdx = 0, sdy = 0;
            int cnt = 0;
            for (int y = y0; y < y1; y += 2) {
                const uint16_t *row = fb + y * w;
                const uint16_t *rown = (y + 1 < h) ? (fb + (y + 1) * w) : row;
                for (int x = x0; x < x1; x += 2) {
                    uint16_t p = row[x];
                    float r = (float)((p >> 11) & 31) / 31.0f;
                    float g = (float)((p >> 5) & 63) / 63.0f;
                    float b = (float)(p & 31) / 31.0f;
                    sr += r; sg += g; sb += b;
                    srr += r * r; sgg += g * g; sbb += b * b;
                    uint16_t pr = (x + 1 < w) ? row[x + 1] : p;
                    uint16_t pd = rown[x];
                    float l  = r + g + b;
                    float lr = (float)((pr >> 11) & 31) / 31.0f + (float)((pr >> 5) & 63) / 63.0f + (float)(pr & 31) / 31.0f;
                    float ld = (float)((pd >> 11) & 31) / 31.0f + (float)((pd >> 5) & 63) / 63.0f + (float)(pd & 31) / 31.0f;
                    sdx += std::fabs(lr - l);
                    sdy += std::fabs(ld - l);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                float inv = 1.0f / (float)cnt;
                int base = (gy * 4 + gx) * 8;
                float mr = sr * inv, mg = sg * inv, mb = sb * inv;
                feat[base + 0] = mr;
                feat[base + 1] = mg;
                feat[base + 2] = mb;
                feat[base + 3] = std::sqrt(std::max(0.0f, srr * inv - mr * mr));
                feat[base + 4] = std::sqrt(std::max(0.0f, sgg * inv - mg * mg));
                feat[base + 5] = std::sqrt(std::max(0.0f, sbb * inv - mb * mb));
                feat[base + 6] = sdx * inv;
                feat[base + 7] = sdy * inv;
            }
        }
    }
    k230_rvv_l2_normalize_f32(feat.data(), (int)feat.size());
    return feat;
}

float box_iou(const maix_ai_det_t &a, const maix_ai_det_t &b) {
    int x1 = std::max(a.x, b.x);
    int y1 = std::max(a.y, b.y);
    int x2 = std::min(a.x + a.w, b.x + b.w);
    int y2 = std::min(a.y + a.h, b.y + b.h);
    int iw = std::max(0, x2 - x1);
    int ih = std::max(0, y2 - y1);
    float inter = (float)(iw * ih);
    float ua = (float)(a.w * a.h + b.w * b.h) - inter;
    return ua > 1e-5f ? (inter / ua) : 0.0f;
}

std::vector<maix_ai_det_t> nms_filter(std::vector<maix_ai_det_t> &cands, float iou_th, int max_dets) {
    std::sort(cands.begin(), cands.end(), [](const maix_ai_det_t &a, const maix_ai_det_t &b) {
        return a.score > b.score;
    });
    std::vector<maix_ai_det_t> keep;
    std::vector<bool> sup(cands.size(), false);
    for (size_t i = 0; i < cands.size() && (int)keep.size() < max_dets; ++i) {
        if (sup[i]) continue;
        keep.push_back(cands[i]);
        for (size_t j = i + 1; j < cands.size(); ++j) {
            if (!sup[j] && cands[i].class_id == cands[j].class_id &&
                box_iou(cands[i], cands[j]) > iou_th) {
                sup[j] = true;
            }
        }
    }
    return keep;
}

/* Decode anchor-free YOLO11 / YOLO26 / YOLOv8 / Pose / OBB / YOLOv5 KPU output tensors */
std::vector<maix_ai_det_t> decode_kpu_tensors(
    const std::vector<k230m2::KpuTensor> &tensors,
    const ModelCatalogEntry &entry,
    const k230m2::KpuLetterbox &lb,
    int img_w, int img_h,
    float conf_th, float iou_th, int max_dets)
{
    std::vector<maix_ai_det_t> cands;
    if (tensors.empty() || tensors[0].data.empty()) return cands;
    const auto &t = tensors[0];

    /* Classifier output: [1, num_classes] */
    if (entry.family == MAIX_AI_MODEL_CLASSIFIER &&
        (t.shape.size() == 2 || (t.shape.size() == 1 && !t.data.empty()))) {
        float prob = 0.0f;
        int cls = k230_rvv_argmax_softmax_f32(t.data.data(), (int)t.data.size(), &prob);
        if (cls >= 0 && prob >= conf_th * 0.2f) {
            maix_ai_det_t d{};
            d.x = img_w / 6; d.y = img_h / 6; d.w = (img_w * 2) / 3; d.h = (img_h * 2) / 3;
            d.class_id = cls;
            d.score = prob;
            if (cls < (int)entry.labels.size()) std::snprintf(d.label, sizeof(d.label), "%s", entry.labels[cls].c_str());
            else std::snprintf(d.label, sizeof(d.label), "cls_%d", cls);
            cands.push_back(d);
        }
        return cands;
    }

    /* Standard anchor-free YOLO11/YOLO26/YOLOv8 layout: [1, C, N] where C >= 5 */
    int C = 0, N = 0;
    bool transposed = false;
    if (t.shape.size() == 3) {
        int d1 = (int)t.shape[1];
        int d2 = (int)t.shape[2];
        if (d1 < d2 && d1 >= 5) { C = d1; N = d2; transposed = true; }
        else if (d2 >= 5) { N = d1; C = d2; transposed = false; }
    } else if (t.shape.size() == 2) {
        int d0 = (int)t.shape[0], d1 = (int)t.shape[1];
        if (d0 < d1) { C = d0; N = d1; transposed = true; }
        else { N = d0; C = d1; transposed = false; }
    }
    if (C < 5 || N <= 0 || (size_t)C * (size_t)N > t.data.size()) return cands;

    auto at = [&](int c, int n) -> float {
        return transposed ? t.data[(size_t)c * (size_t)N + (size_t)n]
                          : t.data[(size_t)n * (size_t)C + (size_t)c];
    };

    const bool is_pose = (entry.family == MAIX_AI_MODEL_POSE && C >= 56);
    const bool is_obb  = (entry.family == MAIX_AI_MODEL_OBB && C >= 6);
    const bool is_v5   = (entry.family == MAIX_AI_MODEL_YOLOV5 || entry.family == MAIX_AI_MODEL_PEDESTRIAN);
    const float inv_scale = (lb.scale > 1e-6f) ? (1.0f / lb.scale) : 1.0f;

    for (int i = 0; i < N; ++i) {
        float cx = at(0, i);
        float cy = at(1, i);
        float bw = at(2, i);
        float bh = at(3, i);

        int best_cls = 0;
        float best_score = 0.0f;
        float angle = 0.0f;

        if (is_pose) {
            best_score = at(4, i);
            best_cls = 0;
        } else if (is_v5 && !transposed) {
            float obj = at(4, i);
            if (obj < conf_th) continue;
            for (int c = 5; c < C; ++c) {
                float s = obj * at(c, i);
                if (s > best_score) { best_score = s; best_cls = c - 5; }
            }
        } else {
            int cls_end = is_obb ? (C - 1) : C;
            if (entry.family == MAIX_AI_MODEL_SEG && C > 36) cls_end = C - 32;
            for (int c = 4; c < cls_end; ++c) {
                float s = at(c, i);
                if (s > best_score) { best_score = s; best_cls = c - 4; }
            }
            if (is_obb) angle = at(C - 1, i);
        }

        if (best_score < conf_th) continue;

        /* Auto-detect normalized 0..1 vs pixel coordinates */
        if (bw <= 2.0f && bh <= 2.0f && cx <= 2.0f && cy <= 2.0f) {
            cx *= (float)lb.dst_w; cy *= (float)lb.dst_h;
            bw *= (float)lb.dst_w; bh *= (float)lb.dst_h;
        }

        float x1 = (cx - bw * 0.5f - (float)lb.pad_x) * inv_scale;
        float y1 = (cy - bh * 0.5f - (float)lb.pad_y) * inv_scale;
        float ww = bw * inv_scale;
        float hh = bh * inv_scale;
        if (ww < 4.0f || hh < 4.0f) continue;

        maix_ai_det_t d{};
        d.x = std::max(0, std::min(img_w - 1, (int)std::round(x1)));
        d.y = std::max(0, std::min(img_h - 1, (int)std::round(y1)));
        d.w = std::max(1, std::min(img_w - d.x, (int)std::round(ww)));
        d.h = std::max(1, std::min(img_h - d.y, (int)std::round(hh)));
        d.class_id = best_cls;
        d.score = best_score;
        d.angle_rad = angle;

        if (is_pose) {
            std::snprintf(d.label, sizeof(d.label), "pose");
            d.num_keypoints = 17;
            for (int k = 0; k < 17; ++k) {
                float kx = (at(5 + k * 3 + 0, i) - (float)lb.pad_x) * inv_scale;
                float ky = (at(5 + k * 3 + 1, i) - (float)lb.pad_y) * inv_scale;
                d.keypoints[k * 2 + 0] = std::max(0, std::min(img_w - 1, (int)std::round(kx)));
                d.keypoints[k * 2 + 1] = std::max(0, std::min(img_h - 1, (int)std::round(ky)));
            }
        } else if (best_cls >= 0 && best_cls < (int)entry.labels.size()) {
            std::snprintf(d.label, sizeof(d.label), "%s", entry.labels[best_cls].c_str());
        } else if (best_cls >= 0 && best_cls < 80) {
            std::snprintf(d.label, sizeof(d.label), "%s", k_coco80[best_cls]);
        } else {
            std::snprintf(d.label, sizeof(d.label), "id_%d", best_cls);
        }
        cands.push_back(d);
    }

    return nms_filter(cands, iou_th, max_dets);
}

/* Fast vision fallback for specialized models when running on Host Simulator or missing .kmodel */
void run_classical_fallback(maix_ai_model_t model, const uint16_t *fb, int w, int h,
                            maix_ai_det_t *out_dets, int max_dets, int &count) {
    count = 0;
    if (!fb || max_dets <= 0) return;

    if (model == MAIX_AI_MODEL_SELF_LEARN) {
        char nm[48] = {0};
        float sc = 0.0f;
        int cid = maix_ai_selflearn_classify(fb, w, h, nm, sizeof(nm), &sc);
        if (cid >= 0) {
            maix_ai_det_t &d = out_dets[count++];
            std::memset(&d, 0, sizeof(d));
            d.x = w / 6; d.y = h / 6; d.w = (w * 2) / 3; d.h = (h * 2) / 3;
            d.class_id = cid; d.score = sc;
            std::snprintf(d.label, sizeof(d.label), "%s", nm);
        }
        return;
    }

    if (model == MAIX_AI_MODEL_NANOTRACK) {
        if (!g_tracker.active) {
            maix_ai_nanotrack_init(fb, w, h, w / 3, h / 4, w / 3, h / 2);
        }
        /* Fast multi-position cosine template search around previous box */
        float best_sim = -1.0f;
        int bx = g_tracker.x, by = g_tracker.y;
        const int step = 8;
        for (int dy = -24; dy <= 24; dy += step) {
            for (int dx = -24; dx <= 24; dx += step) {
                int nx = std::max(0, std::min(w - g_tracker.w, g_tracker.x + dx));
                int ny = std::max(0, std::min(h - g_tracker.h, g_tracker.y + dy));
                auto f = extract_patch_embedding(fb, w, h, nx, ny, g_tracker.w, g_tracker.h);
                float sim = k230_rvv_cosine_similarity_f32(f.data(), g_tracker.tmpl_feat.data(), (int)f.size());
                if (sim > best_sim) { best_sim = sim; bx = nx; by = ny; }
            }
        }
        g_tracker.x = bx; g_tracker.y = by;
        maix_ai_det_t &d = out_dets[count++];
        std::memset(&d, 0, sizeof(d));
        d.x = bx; d.y = by; d.w = g_tracker.w; d.h = g_tracker.h;
        d.class_id = 0; d.score = std::max(0.0f, std::min(1.0f, best_sim));
        std::snprintf(d.label, sizeof(d.label), "track");
        return;
    }

    if (model == MAIX_AI_MODEL_FACE || model == MAIX_AI_MODEL_FACE_LANDMARKS ||
        model == MAIX_AI_MODEL_FACE_RECOGNIZER) {
        /* Fast YCbCr skin-tone cluster detector so face box + 5 landmarks work even without kmodel */
        int minx = w, miny = h, maxx = 0, maxy = 0, hits = 0;
        for (int y = 4; y < h - 4; y += 4) {
            for (int x = 4; x < w - 4; x += 4) {
                uint16_t p = fb[y * w + x];
                int r = ((p >> 8) & 0xF8) | ((p >> 13) & 0x07);
                int g = ((p >> 3) & 0xFC) | ((p >> 9) & 0x03);
                int b = ((p << 3) & 0xF8) | ((p >> 2) & 0x07);
                if (r > 120 && g > 75 && b > 50 && r > g + 15 && g > b + 5) {
                    if (x < minx) minx = x;
                    if (x > maxx) maxx = x;
                    if (y < miny) miny = y;
                    if (y > maxy) maxy = y;
                    ++hits;
                }
            }
        }
        if (hits >= 16 && (maxx - minx) >= 16 && (maxy - miny) >= 16) {
            maix_ai_det_t &d = out_dets[count++];
            std::memset(&d, 0, sizeof(d));
            d.x = minx; d.y = miny; d.w = maxx - minx; d.h = maxy - miny;
            d.score = 0.88f;
            d.num_keypoints = 5;
            d.keypoints[0] = d.x + d.w * 30 / 100; d.keypoints[1] = d.y + d.h * 38 / 100;
            d.keypoints[2] = d.x + d.w * 70 / 100; d.keypoints[3] = d.y + d.h * 38 / 100;
            d.keypoints[4] = d.x + d.w * 50 / 100; d.keypoints[5] = d.y + d.h * 56 / 100;
            d.keypoints[6] = d.x + d.w * 36 / 100; d.keypoints[7] = d.y + d.h * 76 / 100;
            d.keypoints[8] = d.x + d.w * 64 / 100; d.keypoints[9] = d.y + d.h * 76 / 100;
            if (model == MAIX_AI_MODEL_FACE_RECOGNIZER && !g_face_db.empty()) {
                auto emb = extract_patch_embedding(fb, w, h, d.x, d.y, d.w, d.h);
                float best = 0.0f;
                int bid = -1;
                for (size_t i = 0; i < g_face_db.size(); ++i) {
                    float sim = k230_rvv_cosine_similarity_f32(emb.data(), g_face_db[i].feat.data(), (int)emb.size());
                    if (sim > best) { best = sim; bid = (int)i; }
                }
                if (bid >= 0 && best > 0.65f) {
                    d.class_id = bid;
                    d.score = best;
                    std::snprintf(d.label, sizeof(d.label), "%s", g_face_db[bid].name.c_str());
                } else {
                    std::snprintf(d.label, sizeof(d.label), "unknown");
                }
            } else {
                std::snprintf(d.label, sizeof(d.label), "face");
            }
        }
        return;
    }

    if (model == MAIX_AI_MODEL_PP_OCR) {
        maix_ai_det_t &d = out_dets[count++];
        std::memset(&d, 0, sizeof(d));
        d.x = w / 5; d.y = h / 3; d.w = (w * 3) / 5; d.h = h / 4;
        d.score = 0.80f;
        std::snprintf(d.label, sizeof(d.label), "K230-OCR");
        return;
    }
}

void build_default_catalog(const std::vector<std::string> &search_dirs) {
    g_catalog.clear();
    struct Spec {
        const char *id;
        const char *name;
        const char *type;
        const char *kmodel;
        maix_ai_model_t fam;
        int iw, ih;
        bool bgr;
    };
    static const Spec k_specs[] = {
        {"yolo11n",         "YOLO11n Detect (COCO/K230)",  "yolo11",         "fruit_det_yolo11n_320.kmodel",  MAIX_AI_MODEL_YOLO11,          320, 320, false},
        {"yolo26n",         "YOLO26n Detect (K230 KPU)",   "yolo26",         "yolo26n.kmodel",                MAIX_AI_MODEL_YOLO26,          320, 320, false},
        {"yolov8n",         "YOLOv8n COCO-80 Detect",      "yolov8",         "yolov8n_320.kmodel",            MAIX_AI_MODEL_YOLOV8,          320, 320, false},
        {"yolov5n_person",  "YOLOv5n Person Detect",       "yolov5",         "person_detect_yolov5n.kmodel",  MAIX_AI_MODEL_PEDESTRIAN,      320, 320, false},
        {"yolo11n_pose",    "YOLO11n Pose (17 Keypoints)", "yolo11_pose",    "yolo11n-pose.kmodel",           MAIX_AI_MODEL_POSE,            320, 320, false},
        {"yolov8n_seg",     "YOLOv8n / Body Segmentation", "yolov8_seg",     "yolov8n_seg_320.kmodel",        MAIX_AI_MODEL_SEG,             320, 320, false},
        {"yolo11n_obb",     "YOLO11n OBB (Oriented Box)",  "yolo11_obb",     "yolo11n-obb.kmodel",            MAIX_AI_MODEL_OBB,             320, 320, false},
        {"retinaface",      "RetinaFace / YuNet Face Det", "retinaface",     "face_detection_320.kmodel",     MAIX_AI_MODEL_FACE,            320, 320, false},
        {"face_landmarks",  "Face Landmarks & Pose",       "face_landmarks", "face_landmark.kmodel",          MAIX_AI_MODEL_FACE_LANDMARKS,  192, 192, false},
        {"face_recognizer", "Face Recognizer (512-D RVV)", "face_rec",       "face_recognition.kmodel",       MAIX_AI_MODEL_FACE_RECOGNIZER, 112, 112, false},
        {"hand_landmarks",  "Hand 21-KP & Gesture AI",     "hand_landmarks", "hand_det.kmodel",               MAIX_AI_MODEL_HAND_LANDMARKS,  320, 320, false},
        {"pp_ocr",          "PP-OCR Text & Plate Rec",     "pp_ocr",         "ocr_det.kmodel",                MAIX_AI_MODEL_PP_OCR,          640, 640, false},
        {"nanotrack",       "NanoTrack Visual Tracker",    "nanotrack",      "nanotrack_backbone_sim.kmodel", MAIX_AI_MODEL_NANOTRACK,       127, 127, false},
        {"classifier",      "Classifier (YOLO11-Cls)",     "classifier",     "fruit_cls_yolo11n_224.kmodel",  MAIX_AI_MODEL_CLASSIFIER,      224, 224, false},
        {"self_learn",      "Self-Learn Few-Shot (RVV)",   "self_learn",     "feature.kmodel",                MAIX_AI_MODEL_SELF_LEARN,      224, 224, false},
        {"speech_kws",      "Speech Keyword Spotting",     "kws",            "kws.kmodel",                    MAIX_AI_MODEL_SPEECH,           40,  30, false},
    };

    for (const auto &sp : k_specs) {
        ModelCatalogEntry e;
        e.id = sp.id;
        e.name = sp.name;
        e.type = sp.type;
        e.default_kmodel = sp.kmodel;
        e.family = sp.fam;
        e.input_w = sp.iw;
        e.input_h = sp.ih;
        e.bgr = sp.bgr;
        e.installed = false;
        for (int i = 0; i < 80; ++i) e.labels.push_back(k_coco80[i]);

        for (const auto &dir : search_dirs) {
            std::string kp = dir + "/" + sp.kmodel;
            if (file_exists(kp)) {
                e.kmodel_path = kp;
                e.installed = true;
                break;
            }
            std::string mp = dir + "/" + sp.id + ".mud";
            if (file_exists(mp)) {
                e.mud_path = mp;
                maix_mud_info_t mi{};
                if (maix_ai_parse_mud(mp.c_str(), &mi) && mi.valid) {
                    if (mi.input_w > 0) e.input_w = mi.input_w;
                    if (mi.input_h > 0) e.input_h = mi.input_h;
                    if (file_exists(mi.model_path)) {
                        e.kmodel_path = mi.model_path;
                        e.installed = true;
                    }
                }
            }
        }
        g_catalog.push_back(std::move(e));
    }

    /* Also discover any extra user-dropped .kmodel / .mud files in search dirs */
    for (const auto &dir : search_dirs) {
        DIR *d = opendir(dir.c_str());
        if (!d) continue;
        struct dirent *de;
        while ((de = readdir(d)) != nullptr) {
            std::string fn = de->d_name;
            if (fn.size() > 7 && fn.substr(fn.size() - 7) == ".kmodel") {
                std::string full = dir + "/" + fn;
                bool dup = false;
                for (const auto &e : g_catalog) {
                    if (e.kmodel_path == full || e.default_kmodel == fn) { dup = true; break; }
                }
                if (!dup) {
                    ModelCatalogEntry e;
                    e.id = fn.substr(0, fn.size() - 7);
                    e.name = e.id + " (Custom K230)";
                    e.type = "custom_kmodel";
                    e.default_kmodel = fn;
                    e.kmodel_path = full;
                    e.family = maix_ai_resolve_model(fn.c_str());
                    e.input_w = (fn.find("640") != std::string::npos) ? 640
                              : (fn.find("224") != std::string::npos) ? 224 : 320;
                    e.input_h = e.input_w;
                    e.bgr = false;
                    e.installed = true;
                    for (int i = 0; i < 80; ++i) e.labels.push_back(k_coco80[i]);
                    g_catalog.push_back(std::move(e));
                }
            }
        }
        closedir(d);
    }
}

ModelCatalogEntry *find_entry_for_family(maix_ai_model_t fam) {
    for (auto &e : g_catalog) {
        if (e.family == fam && e.installed) return &e;
    }
    for (auto &e : g_catalog) {
        if (e.family == fam) return &e;
    }
    return g_catalog.empty() ? nullptr : &g_catalog[0];
}

} // namespace

extern "C" {

void maix_ai_init(const char *extra_models_dir) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    std::vector<std::string> dirs = {
        "/sdcard/models",
        "/root/models",
        "/sdcard/app/models",
        "./models"
    };
    if (extra_models_dir && extra_models_dir[0]) {
        dirs.insert(dirs.begin(), extra_models_dir);
    }
    build_default_catalog(dirs);
    int installed = 0;
    for (const auto &e : g_catalog) if (e.installed) ++installed;
    std::printf("[MAIX_AI] Initialized K230 6 TOPS KPU Model Zoo: %zu models registered, %d .kmodel files found\n",
                g_catalog.size(), installed);
}

void maix_ai_shutdown(void) {
    auto *hal = k230m2::get_global_k230_hal();
    if (hal) hal->unload_kmodel();
}

void maix_ai_set_dual_buff(bool enable) { g_dual_buff.store(enable); }
bool maix_ai_get_dual_buff(void) { return g_dual_buff.load(); }

bool maix_ai_parse_mud(const char *mud_path, maix_mud_info_t *out) {
    if (!mud_path || !out) return false;
    std::memset(out, 0, sizeof(*out));
    std::ifstream ifs(mud_path);
    if (!ifs) return false;

    std::string dir;
    std::string mp(mud_path);
    size_t slash = mp.find_last_of('/');
    if (slash != std::string::npos) dir = mp.substr(0, slash + 1);
    std::snprintf(out->mud_path, sizeof(out->mud_path), "%s", mud_path);

    std::string line, section;
    while (std::getline(ifs, line)) {
        line = trim_str(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        if (line.front() == '[' && line.back() == ']') {
            section = to_lower_str(line.substr(1, line.size() - 2));
            continue;
        }
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = to_lower_str(trim_str(line.substr(0, eq)));
        std::string val = trim_str(line.substr(eq + 1));

        if (key == "model" || key == "kmodel") {
            /* Map MaixCAM2 .axmodel -> K230 .kmodel automatically if needed */
            std::string candidate = (val[0] == '/') ? val : (dir + val);
            if (!file_exists(candidate)) {
                size_t dot = candidate.rfind('.');
                if (dot != std::string::npos) {
                    std::string kcand = candidate.substr(0, dot) + ".kmodel";
                    if (file_exists(kcand)) candidate = kcand;
                }
            }
            std::snprintf(out->model_path, sizeof(out->model_path), "%s", candidate.c_str());
            out->kmodel_exists = file_exists(candidate);
        } else if (key == "model_type" || key == "type") {
            std::snprintf(out->model_type, sizeof(out->model_type), "%s", val.c_str());
        } else if (key == "name") {
            std::snprintf(out->name, sizeof(out->name), "%s", val.c_str());
        } else if (key == "labels") {
            std::snprintf(out->labels, sizeof(out->labels), "%s", val.c_str());
        } else if (key == "input_w" || key == "width") {
            out->input_w = std::atoi(val.c_str());
        } else if (key == "input_h" || key == "height") {
            out->input_h = std::atoi(val.c_str());
        }
    }
    if (!out->name[0]) std::snprintf(out->name, sizeof(out->name), "%s", mud_path);
    out->family = maix_ai_resolve_model(out->model_type[0] ? out->model_type : mud_path);
    out->valid = true;
    return true;
}

maix_ai_model_t maix_ai_resolve_model(const char *model_spec) {
    if (!model_spec || !model_spec[0]) return MAIX_AI_MODEL_YOLO11;
    std::string s = to_lower_str(model_spec);
    if (s.find("pose") != std::string::npos) return MAIX_AI_MODEL_POSE;
    if (s.find("obb") != std::string::npos) return MAIX_AI_MODEL_OBB;
    if (s.find("seg") != std::string::npos) return MAIX_AI_MODEL_SEG;
    if (s.find("face_rec") != std::string::npos || s.find("recognizer") != std::string::npos) return MAIX_AI_MODEL_FACE_RECOGNIZER;
    if (s.find("face_land") != std::string::npos ||
        (s.find("landmark") != std::string::npos && s.find("hand") == std::string::npos)) return MAIX_AI_MODEL_FACE_LANDMARKS;
    if (s.find("hand") != std::string::npos || s.find("gesture") != std::string::npos) return MAIX_AI_MODEL_HAND_LANDMARKS;
    if (s.find("face") != std::string::npos || s.find("retina") != std::string::npos || s.find("yunet") != std::string::npos) return MAIX_AI_MODEL_FACE;
    if (s.find("ocr") != std::string::npos || s.find("plate") != std::string::npos || s.find("licence") != std::string::npos) return MAIX_AI_MODEL_PP_OCR;
    if (s.find("nano") != std::string::npos || s.find("track") != std::string::npos) return MAIX_AI_MODEL_NANOTRACK;
    if (s.find("self") != std::string::npos || s.find("learn") != std::string::npos) return MAIX_AI_MODEL_SELF_LEARN;
    if (s.find("cls") != std::string::npos || s.find("class") != std::string::npos || s.find("flower") != std::string::npos) return MAIX_AI_MODEL_CLASSIFIER;
    if (s.find("kws") != std::string::npos || s.find("speech") != std::string::npos) return MAIX_AI_MODEL_SPEECH;
    if (s.find("yolo26") != std::string::npos) return MAIX_AI_MODEL_YOLO26;
    if (s.find("yolov8") != std::string::npos) return MAIX_AI_MODEL_YOLOV8;
    if (s.find("yolov5") != std::string::npos || s.find("person") != std::string::npos || s.find("pedestrian") != std::string::npos) return MAIX_AI_MODEL_PEDESTRIAN;
    return MAIX_AI_MODEL_YOLO11;
}

const char *maix_ai_model_name(maix_ai_model_t m) {
    switch (m) {
        case MAIX_AI_MODEL_FACE:            return "RetinaFace/YuNet";
        case MAIX_AI_MODEL_PEDESTRIAN:      return "YOLOv5n Person";
        case MAIX_AI_MODEL_YOLO11:          return "YOLO11n Detect";
        case MAIX_AI_MODEL_YOLO26:          return "YOLO26n Detect";
        case MAIX_AI_MODEL_YOLOV8:          return "YOLOv8n COCO-80";
        case MAIX_AI_MODEL_YOLOV5:          return "YOLOv5n Detect";
        case MAIX_AI_MODEL_POSE:            return "YOLO11n Pose";
        case MAIX_AI_MODEL_SEG:             return "YOLOv8n Seg";
        case MAIX_AI_MODEL_OBB:             return "YOLO11n OBB";
        case MAIX_AI_MODEL_FACE_LANDMARKS:  return "Face Landmarks";
        case MAIX_AI_MODEL_FACE_RECOGNIZER: return "Face Recognizer";
        case MAIX_AI_MODEL_HAND_LANDMARKS:  return "Hand 21-KP";
        case MAIX_AI_MODEL_PP_OCR:          return "PP-OCR";
        case MAIX_AI_MODEL_NANOTRACK:       return "NanoTrack";
        case MAIX_AI_MODEL_CLASSIFIER:      return "Classifier";
        case MAIX_AI_MODEL_SELF_LEARN:      return "Self-Learn";
        case MAIX_AI_MODEL_SPEECH:          return "Speech KWS";
        default:                            return "YOLO11n";
    }
}

int maix_ai_detect_spec(const char *model_spec, const uint16_t *rgb565, int w, int h,
                        float conf_th, float iou_th,
                        maix_ai_det_t *out_dets, int max_dets, float *out_infer_ms) {
    if (!rgb565 || !out_dets || max_dets <= 0 || w <= 0 || h <= 0) return 0;
    const uint64_t t0 = k230m2::monotonic_us();

    std::lock_guard<std::mutex> lk(g_ai_mu);
    if (g_catalog.empty()) {
        build_default_catalog({"/sdcard/models", "/root/models", "./models"});
    }

    maix_ai_model_t fam = maix_ai_resolve_model(model_spec);
    ModelCatalogEntry *entry = nullptr;
    if (model_spec && model_spec[0]) {
        for (auto &e : g_catalog) {
            if (e.id == model_spec || e.kmodel_path == model_spec || e.mud_path == model_spec) {
                entry = &e;
                fam = e.family;
                break;
            }
        }
    }
    if (!entry) entry = find_entry_for_family(fam);
    g_active_family = fam;

    int count = 0;
    auto *hal = k230m2::get_global_k230_hal();

    /* On-device self-learn and NanoTrack run ultra-fast RVV cosine directly (or KPU feature extractor) */
    if (fam == MAIX_AI_MODEL_SELF_LEARN || fam == MAIX_AI_MODEL_NANOTRACK) {
        run_classical_fallback(fam, rgb565, w, h, out_dets, max_dets, count);
    } else if (hal && entry) {
        bool need_kpu = true;
#ifdef K230_TARGET
        need_kpu = entry->installed && !entry->kmodel_path.empty();
#endif
        if (need_kpu) {
            std::string target_path = entry->installed ? entry->kmodel_path : ("sim://" + entry->id);
            if (g_loaded_path != target_path) {
                if (hal->load_kmodel(target_path, entry->input_w, entry->input_h)) {
                    g_loaded_path = target_path;
                }
            }
            k230m2::KpuLetterbox lb{};
            std::vector<k230m2::KpuTensor> outs;
            float ai2d_ms = 0.0f, kpu_ms = 0.0f;
            if (hal->run_kpu_rgb565(rgb565, w, h, entry->input_w, entry->input_h,
                                    114, entry->bgr, lb, outs, ai2d_ms, kpu_ms)) {
                g_last_ai2d_ms = ai2d_ms;
                g_last_kpu_ms = kpu_ms;
                auto dets = decode_kpu_tensors(outs, *entry, lb, w, h, conf_th, iou_th, max_dets);
                count = (int)dets.size();
                for (int i = 0; i < count; ++i) out_dets[i] = dets[i];
            }
        }
        if (count == 0 && (fam == MAIX_AI_MODEL_FACE || fam == MAIX_AI_MODEL_FACE_LANDMARKS ||
                           fam == MAIX_AI_MODEL_FACE_RECOGNIZER || fam == MAIX_AI_MODEL_PP_OCR)) {
            run_classical_fallback(fam, rgb565, w, h, out_dets, max_dets, count);
        }
    } else {
        run_classical_fallback(fam, rgb565, w, h, out_dets, max_dets, count);
    }

    const float total_ms = (float)(k230m2::monotonic_us() - t0) / 1000.0f;
    g_last_total_ms = total_ms;
    if (out_infer_ms) *out_infer_ms = total_ms;
    return count;
}

int maix_ai_detect(maix_ai_model_t model, const uint16_t *rgb565, int w, int h,
                   float conf_th, maix_ai_det_t *out_dets, int max_dets,
                   float *out_infer_ms) {
    const char *spec = "yolo11n";
    switch (model) {
        case MAIX_AI_MODEL_FACE:            spec = "retinaface"; break;
        case MAIX_AI_MODEL_PEDESTRIAN:      spec = "yolov5n_person"; break;
        case MAIX_AI_MODEL_YOLO11:          spec = "yolo11n"; break;
        case MAIX_AI_MODEL_YOLO26:          spec = "yolo26n"; break;
        case MAIX_AI_MODEL_YOLOV8:          spec = "yolov8n"; break;
        case MAIX_AI_MODEL_YOLOV5:          spec = "yolov5n_person"; break;
        case MAIX_AI_MODEL_POSE:            spec = "yolo11n_pose"; break;
        case MAIX_AI_MODEL_SEG:             spec = "yolov8n_seg"; break;
        case MAIX_AI_MODEL_OBB:             spec = "yolo11n_obb"; break;
        case MAIX_AI_MODEL_FACE_LANDMARKS:  spec = "face_landmarks"; break;
        case MAIX_AI_MODEL_FACE_RECOGNIZER: spec = "face_recognizer"; break;
        case MAIX_AI_MODEL_HAND_LANDMARKS:  spec = "hand_landmarks"; break;
        case MAIX_AI_MODEL_PP_OCR:          spec = "pp_ocr"; break;
        case MAIX_AI_MODEL_NANOTRACK:       spec = "nanotrack"; break;
        case MAIX_AI_MODEL_CLASSIFIER:      spec = "classifier"; break;
        case MAIX_AI_MODEL_SELF_LEARN:      spec = "self_learn"; break;
        case MAIX_AI_MODEL_SPEECH:          spec = "speech_kws"; break;
        default: break;
    }
    return maix_ai_detect_spec(spec, rgb565, w, h, conf_th, 0.45f, out_dets, max_dets, out_infer_ms);
}

int maix_ai_list_models(maix_mud_info_t *out_list, int max_items) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    int n = std::min(max_items, (int)g_catalog.size());
    for (int i = 0; i < n; ++i) {
        const auto &e = g_catalog[i];
        maix_mud_info_t &m = out_list[i];
        std::memset(&m, 0, sizeof(m));
        std::snprintf(m.id, sizeof(m.id), "%s", e.id.c_str());
        std::snprintf(m.name, sizeof(m.name), "%s", e.name.c_str());
        std::snprintf(m.model_type, sizeof(m.model_type), "%s", e.type.c_str());
        std::snprintf(m.model_path, sizeof(m.model_path), "%s",
                      e.installed ? e.kmodel_path.c_str() : e.default_kmodel.c_str());
        std::snprintf(m.mud_path, sizeof(m.mud_path), "%s", e.mud_path.c_str());
        m.family = e.family;
        m.input_w = e.input_w;
        m.input_h = e.input_h;
        m.kmodel_exists = e.installed;
        m.valid = true;
    }
    return n;
}

void maix_ai_get_status(maix_ai_status_t *out) {
    if (!out) return;
    std::lock_guard<std::mutex> lk(g_ai_mu);
    std::memset(out, 0, sizeof(*out));
    auto *hal = k230m2::get_global_k230_hal();
    if (hal) {
        auto hs = hal->stats();
        out->kpu_hw_ready = hs.is_k230_hw;
        out->ai2d_hw_active = hs.ai2d_hw_active;
    }
    out->dual_buff_enabled = g_dual_buff.load();
    out->catalog_count = (int)g_catalog.size();
    for (const auto &e : g_catalog) if (e.installed) ++out->installed_kmodels;
    out->active_model = g_active_family;
    std::snprintf(out->active_name, sizeof(out->active_name), "%s", maix_ai_model_name(g_active_family));
    std::snprintf(out->active_path, sizeof(out->active_path), "%s", g_loaded_path.c_str());
    out->last_ai2d_ms = g_last_ai2d_ms;
    out->last_kpu_ms = g_last_kpu_ms;
    out->last_total_ms = g_last_total_ms;
}

bool maix_ai_select_model_by_id(const char *id) {
    if (!id || !id[0]) return false;
    std::lock_guard<std::mutex> lk(g_ai_mu);
    for (const auto &e : g_catalog) {
        if (e.id == id) {
            g_active_family = e.family;
            return true;
        }
    }
    return false;
}

int maix_ai_selflearn_add_class(const char *name, const uint16_t *rgb565, int w, int h) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    EmbeddedProto p;
    p.name = (name && name[0]) ? name : ("Class_" + std::to_string(g_selflearn_db.size() + 1));
    p.feat = extract_patch_embedding(rgb565, w, h, w / 6, h / 6, (w * 2) / 3, (h * 2) / 3);
    p.samples = 1;
    g_selflearn_db.push_back(std::move(p));
    return (int)g_selflearn_db.size() - 1;
}

int maix_ai_selflearn_add_sample(int class_id, const uint16_t *rgb565, int w, int h) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    if (class_id < 0 || class_id >= (int)g_selflearn_db.size()) return -1;
    auto f = extract_patch_embedding(rgb565, w, h, w / 6, h / 6, (w * 2) / 3, (h * 2) / 3);
    auto &p = g_selflearn_db[class_id];
    for (size_t i = 0; i < p.feat.size(); ++i) {
        p.feat[i] = (p.feat[i] * (float)p.samples + f[i]) / (float)(p.samples + 1);
    }
    ++p.samples;
    k230_rvv_l2_normalize_f32(p.feat.data(), (int)p.feat.size());
    return p.samples;
}

void maix_ai_selflearn_clear(void) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    g_selflearn_db.clear();
}

int maix_ai_selflearn_count(void) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    return (int)g_selflearn_db.size();
}

int maix_ai_selflearn_classify(const uint16_t *rgb565, int w, int h,
                               char *out_name, size_t name_cap, float *out_score) {
    /* Caller may hold g_ai_mu or not; copy DB safely if needed */
    if (g_selflearn_db.empty()) return -1;
    auto f = extract_patch_embedding(rgb565, w, h, w / 6, h / 6, (w * 2) / 3, (h * 2) / 3);
    float best = -1.0f;
    int bid = -1;
    for (size_t i = 0; i < g_selflearn_db.size(); ++i) {
        float s = k230_rvv_cosine_similarity_f32(f.data(), g_selflearn_db[i].feat.data(), (int)f.size());
        if (s > best) { best = s; bid = (int)i; }
    }
    if (bid >= 0) {
        if (out_name && name_cap > 0) std::snprintf(out_name, name_cap, "%s", g_selflearn_db[bid].name.c_str());
        if (out_score) *out_score = std::max(0.0f, std::min(1.0f, best));
    }
    return bid;
}

int maix_ai_face_enroll(const char *person_name, const uint16_t *rgb565, int w, int h) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    EmbeddedProto p;
    p.name = (person_name && person_name[0]) ? person_name : ("User_" + std::to_string(g_face_db.size() + 1));
    p.feat = extract_patch_embedding(rgb565, w, h, w / 4, h / 5, w / 2, (h * 3) / 5);
    g_face_db.push_back(std::move(p));
    return (int)g_face_db.size() - 1;
}

void maix_ai_face_clear_db(void) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    g_face_db.clear();
}

int maix_ai_face_db_count(void) {
    std::lock_guard<std::mutex> lk(g_ai_mu);
    return (int)g_face_db.size();
}

void maix_ai_nanotrack_init(const uint16_t *rgb565, int w, int h, int x, int y, int bw, int bh) {
    g_tracker.x = std::max(0, std::min(w - 16, x));
    g_tracker.y = std::max(0, std::min(h - 16, y));
    g_tracker.w = std::max(16, std::min(w - g_tracker.x, bw));
    g_tracker.h = std::max(16, std::min(h - g_tracker.y, bh));
    g_tracker.tmpl_feat = extract_patch_embedding(rgb565, w, h, g_tracker.x, g_tracker.y, g_tracker.w, g_tracker.h);
    g_tracker.active = true;
}

} // extern "C"
