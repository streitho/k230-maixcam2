#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *httpd_handle_t;

typedef enum {
    HTTP_GET  = 1,
    HTTP_POST = 2,
    HTTP_PUT  = 3,
    HTTP_DELETE = 4,
    HTTP_OPTIONS = 5,
} httpd_method_t;

typedef enum {
    HTTPD_400_BAD_REQUEST = 400,
    HTTPD_404_NOT_FOUND   = 404,
    HTTPD_500_INTERNAL_SERVER_ERROR = 500,
} httpd_err_code_t;

#define HTTPD_RESP_USE_STRLEN (-1)

typedef struct httpd_req {
    int fd;
    httpd_method_t method;
    char uri[256];
    char query[256];
    char host[128];
    size_t content_len;
    const char *body_ptr;
    size_t body_pos;
    char resp_type[96];
    char extra_hdrs[512];
    bool headers_sent;
    void *user_ctx;
} httpd_req_t;

typedef esp_err_t (*httpd_uri_handler_t)(httpd_req_t *r);

typedef struct {
    const char *uri;
    httpd_method_t method;
    httpd_uri_handler_t handler;
    void *user_ctx;
} httpd_uri_t;

typedef struct {
    uint16_t server_port;
    uint16_t ctrl_port;
    uint16_t max_uri_handlers;
    size_t stack_size;
    bool lru_purge_enable;
} httpd_config_t;

#define HTTPD_DEFAULT_CONFIG() { .server_port = 80, .ctrl_port = 32768, .max_uri_handlers = 32, .stack_size = 65536, .lru_purge_enable = true }

void httpd_set_port_offset(uint16_t base_http_port, uint16_t base_stream_port);
uint16_t httpd_get_effective_http_port(void);
uint16_t httpd_get_effective_stream_port(void);

esp_err_t httpd_start(httpd_handle_t *handle, const httpd_config_t *config);
esp_err_t httpd_stop(httpd_handle_t handle);
esp_err_t httpd_register_uri_handler(httpd_handle_t handle, const httpd_uri_t *uri_handler);

esp_err_t httpd_req_get_hdr_value_str(httpd_req_t *r, const char *field, char *val, size_t val_size);
size_t httpd_req_get_url_query_len(httpd_req_t *r);
esp_err_t httpd_req_get_url_query_str(httpd_req_t *r, char *buf, size_t buf_len);
esp_err_t httpd_query_key_value(const char *qry, const char *key, char *val, size_t val_size);
int httpd_req_recv(httpd_req_t *r, char *buf, size_t buf_len);

esp_err_t httpd_resp_set_type(httpd_req_t *r, const char *type);
esp_err_t httpd_resp_set_hdr(httpd_req_t *r, const char *field, const char *value);
esp_err_t httpd_resp_send(httpd_req_t *r, const char *buf, ssize_t buf_len);
esp_err_t httpd_resp_sendstr(httpd_req_t *r, const char *str);
esp_err_t httpd_resp_send_chunk(httpd_req_t *r, const char *buf, ssize_t buf_len);
esp_err_t httpd_resp_send_err(httpd_req_t *r, httpd_err_code_t error, const char *msg);
esp_err_t httpd_resp_send_404(httpd_req_t *r);
esp_err_t httpd_resp_send_500(httpd_req_t *r);

#ifdef __cplusplus
}
#endif
