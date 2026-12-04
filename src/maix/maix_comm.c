#include "maix_comm.h"
#include "maix_ui.h"

#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "maix_comm";

#define MAX_CLIENTS 4

/* Official MaixCAM 2 system command IDs */
#define CMD_SET_REPORT   0xF8
#define CMD_APP_LIST     0xF9
#define CMD_START_APP    0xFA
#define CMD_EXIT_APP     0xFB
#define CMD_CUR_APP_INFO 0xFC
#define CMD_KEY          0xFE
#define CMD_TOUCH        0xFF

#define FLAG_RESP_OK     0xC0
#define FLAG_REPORT      0x20

static SemaphoreHandle_t s_lock = NULL;
static int s_clients[MAX_CLIENTS] = {-1, -1, -1, -1};
static int s_client_cnt = 0;

uint16_t maix_comm_crc16_ibm(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i];
        for (int b = 0; b < 8; b++) {
            if (crc & 1) crc = (uint16_t)((crc >> 1) ^ 0xA001);
            else crc >>= 1;
        }
    }
    return crc;
}

size_t maix_comm_encode(uint8_t flags, uint8_t cmd, const uint8_t *body, size_t body_len,
                        uint8_t *out_buf, size_t out_cap) {
    size_t total = 12 + body_len;
    if (!out_buf || out_cap < total) return 0;

    out_buf[0] = 0xAA; out_buf[1] = 0xCA; out_buf[2] = 0xAC; out_buf[3] = 0xBB;
    uint32_t data_len = (uint32_t)(4 + body_len);
    out_buf[4] = (uint8_t)(data_len & 0xFF);
    out_buf[5] = (uint8_t)((data_len >> 8) & 0xFF);
    out_buf[6] = (uint8_t)((data_len >> 16) & 0xFF);
    out_buf[7] = (uint8_t)((data_len >> 24) & 0xFF);
    out_buf[8] = flags;
    out_buf[9] = cmd;
    if (body && body_len > 0) memcpy(out_buf + 10, body, body_len);

    uint16_t crc = maix_comm_crc16_ibm(out_buf, 10 + body_len);
    out_buf[10 + body_len] = (uint8_t)(crc & 0xFF);
    out_buf[11 + body_len] = (uint8_t)((crc >> 8) & 0xFF);
    return total;
}

static void handle_client_cmd(int fd, const uint8_t *buf, size_t len) {
    if (len < 12) return;
    if (buf[0] != 0xAA || buf[1] != 0xCA || buf[2] != 0xAC || buf[3] != 0xBB) return;
    uint8_t cmd = buf[9];
    uint8_t resp[512];
    char txt[256] = {0};

    switch (cmd) {
        case CMD_APP_LIST:
            snprintf(txt, sizeof(txt),
                     "camera,yolo11,pose,seg,face,face_rec,hand,ocr,nanotrack,self_learn,blobs,qr,line,vec3d,py,bench");
            break;
        case CMD_CUR_APP_INFO:
            snprintf(txt, sizeof(txt), "%s", maix_ui_app_name(maix_ui_get_app()));
            break;
        case CMD_START_APP:
            if (len > 12) {
                uint8_t aid = buf[10];
                if (aid < MAIX_APP_COUNT) maix_ui_set_app((maix_app_id_t)aid);
            }
            snprintf(txt, sizeof(txt), "OK");
            break;
        case CMD_EXIT_APP:
            maix_ui_set_app(MAIX_APP_LAUNCHER);
            snprintf(txt, sizeof(txt), "OK");
            break;
        default:
            return;
    }
    size_t n = maix_comm_encode(FLAG_RESP_OK, cmd, (const uint8_t *)txt, strlen(txt), resp, sizeof(resp));
    if (n > 0) send(fd, resp, n, MSG_NOSIGNAL);
}

static void comm_server_task(void *arg) {
    (void)arg;
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { vTaskDelete(NULL); return; }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(MAIX_COMM_TCP_PORT);

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, MAX_CLIENTS) != 0) {
        ESP_LOGW(TAG, "CommProtocol TCP:%d bind failed (errno=%d)", MAIX_COMM_TCP_PORT, errno);
        close(srv);
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG, "MaixCAM 2 CommProtocol TCP server on :%d", MAIX_COMM_TCP_PORT);
    uint8_t rx[256];

    while (1) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        int maxfd = srv;

        xSemaphoreTake(s_lock, portMAX_DELAY);
        for (int i = 0; i < MAX_CLIENTS; i++) {
            if (s_clients[i] >= 0) {
                FD_SET(s_clients[i], &rfds);
                if (s_clients[i] > maxfd) maxfd = s_clients[i];
            }
        }
        xSemaphoreGive(s_lock);

        struct timeval tv = {.tv_sec = 0, .tv_usec = 250000};
        int sel = select(maxfd + 1, &rfds, NULL, NULL, &tv);
        if (sel <= 0) continue;

        if (FD_ISSET(srv, &rfds)) {
            int c = accept(srv, NULL, NULL);
            if (c >= 0) {
                xSemaphoreTake(s_lock, portMAX_DELAY);
                bool placed = false;
                for (int i = 0; i < MAX_CLIENTS; i++) {
                    if (s_clients[i] < 0) {
                        s_clients[i] = c;
                        s_client_cnt++;
                        placed = true;
                        break;
                    }
                }
                xSemaphoreGive(s_lock);
                if (!placed) close(c);
            }
        }

        xSemaphoreTake(s_lock, portMAX_DELAY);
        for (int i = 0; i < MAX_CLIENTS; i++) {
            int c = s_clients[i];
            if (c >= 0 && FD_ISSET(c, &rfds)) {
                ssize_t r = recv(c, rx, sizeof(rx), 0);
                if (r <= 0) {
                    close(c);
                    s_clients[i] = -1;
                    if (s_client_cnt > 0) s_client_cnt--;
                } else {
                    handle_client_cmd(c, rx, (size_t)r);
                }
            }
        }
        xSemaphoreGive(s_lock);
    }
}

void maix_comm_start(void) {
    if (s_lock) return;
    s_lock = xSemaphoreCreateMutex();
    xTaskCreate(comm_server_task, "maix_comm", 65536, NULL, 4, NULL);
}

void maix_comm_report(uint8_t cmd, const uint8_t *body, size_t body_len) {
    if (!s_lock || s_client_cnt == 0) return;
    uint8_t frame[512];
    size_t flen = maix_comm_encode(FLAG_REPORT, cmd, body, body_len, frame, sizeof(frame));
    if (flen == 0) return;

    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (s_clients[i] >= 0) {
            if (send(s_clients[i], frame, flen, MSG_NOSIGNAL) < 0) {
                close(s_clients[i]);
                s_clients[i] = -1;
                if (s_client_cnt > 0) s_client_cnt--;
            }
        }
    }
    xSemaphoreGive(s_lock);
}

void maix_comm_report_text(uint8_t cmd, const char *text) {
    if (!text) return;
    maix_comm_report(cmd, (const uint8_t *)text, strlen(text));
}

int maix_comm_client_count(void) {
    return s_client_cnt;
}
