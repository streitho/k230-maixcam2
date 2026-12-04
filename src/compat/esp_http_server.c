#include "esp_http_server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_HANDLERS 48

typedef struct {
    int listen_fd;
    uint16_t port;
    volatile bool running;
    pthread_t accept_thread;
    httpd_uri_t handlers[MAX_HANDLERS];
    int handler_count;
} httpd_server_t;

typedef struct {
    httpd_server_t *srv;
    int client_fd;
} client_ctx_t;

#ifdef K230_TARGET
static uint16_t s_http_port_override = 80;
static uint16_t s_stream_port_override = 81;
#else
static uint16_t s_http_port_override = 8080;
static uint16_t s_stream_port_override = 8081;
#endif

void httpd_set_port_offset(uint16_t base_http_port, uint16_t base_stream_port) {
    s_http_port_override = base_http_port;
    s_stream_port_override = base_stream_port;
}

uint16_t httpd_get_effective_http_port(void) {
    return s_http_port_override;
}

uint16_t httpd_get_effective_stream_port(void) {
    return s_stream_port_override;
}

static bool send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void url_decode(const char *src, size_t slen, char *dst, size_t dcap) {
    size_t di = 0;
    for (size_t i = 0; i < slen && di + 1 < dcap; ++i) {
        if (src[i] == '%' && i + 2 < slen) {
            int hi = hex_val(src[i + 1]);
            int lo = hex_val(src[i + 2]);
            if (hi >= 0 && lo >= 0) {
                dst[di++] = (char)((hi << 4) | lo);
                i += 2;
                continue;
            }
        } else if (src[i] == '+') {
            dst[di++] = ' ';
            continue;
        }
        dst[di++] = src[i];
    }
    dst[di] = '\0';
}

static void *handle_client_thread(void *arg) {
    client_ctx_t *ctx = (client_ctx_t *)arg;
    httpd_server_t *srv = ctx->srv;
    int fd = ctx->client_fd;
    free(ctx);

    struct timeval tv;
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    size_t cap = 65536;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        close(fd);
        return NULL;
    }

    size_t total = 0;
    char *hdr_end = NULL;
    while (total + 1 < cap) {
        ssize_t n = recv(fd, buf + total, cap - 1 - total, 0);
        if (n <= 0) break;
        total += (size_t)n;
        buf[total] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
        if (hdr_end) break;
    }

    if (!hdr_end) {
        free(buf);
        close(fd);
        return NULL;
    }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4;
    httpd_req_t req;
    memset(&req, 0, sizeof(req));
    req.fd = fd;
    strncpy(req.resp_type, "text/plain", sizeof(req.resp_type) - 1);

    char method_s[16] = {0}, target[512] = {0};
    if (sscanf(buf, "%15s %511s", method_s, target) != 2) {
        free(buf);
        close(fd);
        return NULL;
    }

    if (strcmp(method_s, "GET") == 0) req.method = HTTP_GET;
    else if (strcmp(method_s, "POST") == 0) req.method = HTTP_POST;
    else if (strcmp(method_s, "PUT") == 0) req.method = HTTP_PUT;
    else if (strcmp(method_s, "DELETE") == 0) req.method = HTTP_DELETE;
    else if (strcmp(method_s, "OPTIONS") == 0) req.method = HTTP_OPTIONS;

    char *q = strchr(target, '?');
    if (q) {
        *q = '\0';
        strncpy(req.query, q + 1, sizeof(req.query) - 1);
    }
    strncpy(req.uri, target, sizeof(req.uri) - 1);

    /* Parse Host and Content-Length */
    const char *line = strstr(buf, "\r\n");
    while (line && line < hdr_end) {
        line += 2;
        if (strncasecmp(line, "Content-Length:", 15) == 0) {
            req.content_len = (size_t)strtoul(line + 15, NULL, 10);
        } else if (strncasecmp(line, "Host:", 5) == 0) {
            const char *v = line + 5;
            while (*v == ' ' || *v == '\t') v++;
            const char *eol = strstr(v, "\r\n");
            size_t l = eol ? (size_t)(eol - v) : strlen(v);
            if (l >= sizeof(req.host)) l = sizeof(req.host) - 1;
            memcpy(req.host, v, l);
            req.host[l] = '\0';
        }
        line = strstr(line, "\r\n");
    }

    /* Read remaining body if needed */
    size_t body_have = total - hdr_len;
    if (req.content_len > 0 && req.content_len <= 1024u * 1024u) {
        if (hdr_len + req.content_len + 1 > cap) {
            size_t ncap = hdr_len + req.content_len + 1;
            char *nb = (char *)realloc(buf, ncap);
            if (nb) {
                buf = nb;
                cap = ncap;
            }
        }
        while (body_have < req.content_len && hdr_len + body_have + 1 < cap) {
            ssize_t n = recv(fd, buf + hdr_len + body_have, req.content_len - body_have, 0);
            if (n <= 0) break;
            body_have += (size_t)n;
        }
        buf[hdr_len + body_have] = '\0';
    }
    req.body_ptr = buf + hdr_len;
    req.body_pos = 0;

    if (req.method == HTTP_OPTIONS) {
        const char *opt =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, opt, strlen(opt));
        free(buf);
        close(fd);
        return NULL;
    }

    httpd_uri_handler_t matched = NULL;
    for (int i = 0; i < srv->handler_count; ++i) {
        if (srv->handlers[i].method == req.method &&
            strcmp(srv->handlers[i].uri, req.uri) == 0) {
            matched = srv->handlers[i].handler;
            req.user_ctx = srv->handlers[i].user_ctx;
            break;
        }
    }

    if (matched) {
        matched(&req);
    } else {
        httpd_resp_send_404(&req);
    }

    free(buf);
    close(fd);
    return NULL;
}

static void *accept_loop(void *arg) {
    httpd_server_t *srv = (httpd_server_t *)arg;
    while (srv->running) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(srv->listen_fd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (!srv->running) break;
            usleep(10000);
            continue;
        }
        client_ctx_t *ctx = (client_ctx_t *)malloc(sizeof(*ctx));
        if (!ctx) {
            close(cfd);
            continue;
        }
        ctx->srv = srv;
        ctx->client_fd = cfd;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 262144);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_t th;
        if (pthread_create(&th, &attr, handle_client_thread, ctx) != 0) {
            free(ctx);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

esp_err_t httpd_start(httpd_handle_t *handle, const httpd_config_t *config) {
    if (!handle || !config) return ESP_ERR_INVALID_ARG;
    signal(SIGPIPE, SIG_IGN);

    uint16_t port = config->server_port;
    if (port == 80) port = s_http_port_override;
    else if (port == 81) port = s_stream_port_override;

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return ESP_FAIL;

    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return ESP_FAIL;
    }
    if (listen(fd, 16) < 0) {
        close(fd);
        return ESP_FAIL;
    }

    /* Resolve actual port if port == 0 was requested */
    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &alen) == 0) {
        port = ntohs(addr.sin_port);
        if (config->server_port == 80) s_http_port_override = port;
        else if (config->server_port == 81) s_stream_port_override = port;
    }

    httpd_server_t *srv = (httpd_server_t *)calloc(1, sizeof(httpd_server_t));
    if (!srv) {
        close(fd);
        return ESP_ERR_NO_MEM;
    }
    srv->listen_fd = fd;
    srv->port = port;
    srv->running = true;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 131072);
    if (pthread_create(&srv->accept_thread, &attr, accept_loop, srv) != 0) {
        pthread_attr_destroy(&attr);
        close(fd);
        free(srv);
        return ESP_FAIL;
    }
    pthread_attr_destroy(&attr);

    *handle = srv;
    return ESP_OK;
}

esp_err_t httpd_stop(httpd_handle_t handle) {
    if (!handle) return ESP_OK;
    httpd_server_t *srv = (httpd_server_t *)handle;
    srv->running = false;
    shutdown(srv->listen_fd, SHUT_RDWR);
    close(srv->listen_fd);
    pthread_join(srv->accept_thread, NULL);
    free(srv);
    return ESP_OK;
}

esp_err_t httpd_register_uri_handler(httpd_handle_t handle, const httpd_uri_t *uri_handler) {
    if (!handle || !uri_handler) return ESP_ERR_INVALID_ARG;
    httpd_server_t *srv = (httpd_server_t *)handle;
    if (srv->handler_count >= MAX_HANDLERS) return ESP_ERR_NO_MEM;
    srv->handlers[srv->handler_count++] = *uri_handler;
    return ESP_OK;
}

esp_err_t httpd_req_get_hdr_value_str(httpd_req_t *r, const char *field, char *val, size_t val_size) {
    if (!r || !field || !val || val_size == 0) return ESP_ERR_INVALID_ARG;
    if (strcasecmp(field, "Host") == 0 && r->host[0]) {
        strncpy(val, r->host, val_size - 1);
        val[val_size - 1] = '\0';
        return ESP_OK;
    }
    return ESP_ERR_NOT_FOUND;
}

size_t httpd_req_get_url_query_len(httpd_req_t *r) {
    return r ? strlen(r->query) : 0;
}

esp_err_t httpd_req_get_url_query_str(httpd_req_t *r, char *buf, size_t buf_len) {
    if (!r || !buf || buf_len == 0) return ESP_ERR_INVALID_ARG;
    if (!r->query[0]) return ESP_ERR_NOT_FOUND;
    strncpy(buf, r->query, buf_len - 1);
    buf[buf_len - 1] = '\0';
    return ESP_OK;
}

esp_err_t httpd_query_key_value(const char *qry, const char *key, char *val, size_t val_size) {
    if (!qry || !key || !val || val_size == 0) return ESP_ERR_INVALID_ARG;
    size_t klen = strlen(key);
    const char *p = qry;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg = amp ? (size_t)(amp - p) : strlen(p);
        if (seg > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            url_decode(p + klen + 1, seg - klen - 1, val, val_size);
            return ESP_OK;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return ESP_ERR_NOT_FOUND;
}

int httpd_req_recv(httpd_req_t *r, char *buf, size_t buf_len) {
    if (!r || !buf || r->body_pos >= r->content_len) return 0;
    size_t rem = r->content_len - r->body_pos;
    size_t n = rem < buf_len ? rem : buf_len;
    memcpy(buf, r->body_ptr + r->body_pos, n);
    r->body_pos += n;
    return (int)n;
}

esp_err_t httpd_resp_set_type(httpd_req_t *r, const char *type) {
    if (!r || !type) return ESP_ERR_INVALID_ARG;
    strncpy(r->resp_type, type, sizeof(r->resp_type) - 1);
    return ESP_OK;
}

esp_err_t httpd_resp_set_hdr(httpd_req_t *r, const char *field, const char *value) {
    if (!r || !field || !value) return ESP_ERR_INVALID_ARG;
    size_t cur = strlen(r->extra_hdrs);
    snprintf(r->extra_hdrs + cur, sizeof(r->extra_hdrs) - cur, "%s: %s\r\n", field, value);
    return ESP_OK;
}

esp_err_t httpd_resp_send(httpd_req_t *r, const char *buf, ssize_t buf_len) {
    if (!r) return ESP_ERR_INVALID_ARG;
    size_t len = 0;
    if (buf) len = (buf_len == HTTPD_RESP_USE_STRLEN) ? strlen(buf) : (size_t)buf_len;

    char hdr[1024];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        r->resp_type[0] ? r->resp_type : "text/plain",
        len, r->extra_hdrs);
    r->headers_sent = true;
    if (!send_all(r->fd, hdr, (size_t)hlen)) return ESP_FAIL;
    if (len > 0 && !send_all(r->fd, buf, len)) return ESP_FAIL;
    return ESP_OK;
}

esp_err_t httpd_resp_sendstr(httpd_req_t *r, const char *str) {
    return httpd_resp_send(r, str ? str : "", HTTPD_RESP_USE_STRLEN);
}

esp_err_t httpd_resp_send_chunk(httpd_req_t *r, const char *buf, ssize_t buf_len) {
    if (!r) return ESP_ERR_INVALID_ARG;
    if (!r->headers_sent) {
        char hdr[1024];
        int hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: %s\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Cache-Control: no-cache\r\n"
            "%s"
            "Connection: close\r\n\r\n",
            r->resp_type[0] ? r->resp_type : "application/octet-stream",
            r->extra_hdrs);
        r->headers_sent = true;
        if (!send_all(r->fd, hdr, (size_t)hlen)) return ESP_FAIL;
    }
    if (!buf || buf_len == 0) return ESP_OK;
    size_t len = (buf_len == HTTPD_RESP_USE_STRLEN) ? strlen(buf) : (size_t)buf_len;
    return send_all(r->fd, buf, len) ? ESP_OK : ESP_FAIL;
}

esp_err_t httpd_resp_send_err(httpd_req_t *r, httpd_err_code_t error, const char *msg) {
    if (!r) return ESP_ERR_INVALID_ARG;
    const char *body = msg ? msg : "Error";
    const char *status = (error == HTTPD_400_BAD_REQUEST) ? "400 Bad Request"
                       : (error == HTTPD_404_NOT_FOUND)   ? "404 Not Found"
                       : "500 Internal Server Error";
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Type: text/plain\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, strlen(body));
    r->headers_sent = true;
    send_all(r->fd, hdr, (size_t)hlen);
    send_all(r->fd, body, strlen(body));
    return ESP_OK;
}

esp_err_t httpd_resp_send_404(httpd_req_t *r) {
    return httpd_resp_send_err(r, HTTPD_404_NOT_FOUND, "Not Found");
}

esp_err_t httpd_resp_send_500(httpd_req_t *r) {
    return httpd_resp_send_err(r, HTTPD_500_INTERNAL_SERVER_ERROR, "Internal Error");
}
