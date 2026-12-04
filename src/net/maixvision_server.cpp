#include "maixvision_server.h"
#include "../maix/maix_py.h"
#include "../maix/maix_ui.h"
#include "../maix/maix_wifi.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

/* Compact pure-C++ SHA-1 for RFC 6455 WebSocket Sec-WebSocket-Accept */
void sha1_compute(const uint8_t *data, size_t len, uint8_t out[20]) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    auto rol = [](uint32_t v, int b) { return (v << b) | (v >> (32 - b)); };

    size_t padded = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> msg(padded, 0);
    std::memcpy(msg.data(), data, len);
    msg[len] = 0x80;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) msg[padded - 1 - i] = (uint8_t)((bitlen >> (i * 8)) & 0xFFu);

    for (size_t off = 0; off < padded; off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)msg[off + i * 4] << 24) | ((uint32_t)msg[off + i * 4 + 1] << 16) |
                   ((uint32_t)msg[off + i * 4 + 2] << 8) | (uint32_t)msg[off + i * 4 + 3];
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;            k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;            k = 0xCA62C1D6u; }
            uint32_t tmp = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = tmp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = (uint8_t)(hs[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(hs[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(hs[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(hs[i]);
    }
}

std::string b64_encode(const uint8_t *in, size_t len) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)in[i] << 16) |
                     ((i + 1 < len ? (uint32_t)in[i + 1] : 0u) << 8) |
                     (i + 2 < len ? (uint32_t)in[i + 2] : 0u);
        out.push_back(T[(v >> 18) & 63]);
        out.push_back(T[(v >> 12) & 63]);
        out.push_back(i + 1 < len ? T[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < len ? T[v & 63] : '=');
    }
    return out;
}

uint8_t sum_u8(const uint8_t *d, size_t n) {
    uint8_t s = 0;
    for (size_t i = 0; i < n; ++i) s = (uint8_t)(s + d[i]);
    return s;
}

bool send_all(int fd, const void *buf, size_t len) {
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

bool ws_send_binary(int fd, const uint8_t *payload, size_t len) {
    uint8_t hdr[10];
    size_t hlen = 0;
    hdr[0] = 0x82; /* FIN | binary opcode */
    if (len < 126) {
        hdr[1] = (uint8_t)len;
        hlen = 2;
    } else if (len <= 0xFFFFu) {
        hdr[1] = 126;
        hdr[2] = (uint8_t)(len >> 8);
        hdr[3] = (uint8_t)(len & 0xFF);
        hlen = 4;
    } else {
        hdr[1] = 127;
        for (int i = 0; i < 8; ++i) hdr[2 + i] = (uint8_t)((uint64_t)len >> ((7 - i) * 8));
        hlen = 10;
    }
    return send_all(fd, hdr, hlen) && send_all(fd, payload, len);
}

bool ws_read_exact(int fd, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, dst + got, n - got, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        got += (size_t)r;
    }
    return true;
}

struct WsClient {
    int fd;
    bool img_enabled = true;
    int quality = 80;
    std::mutex send_mu;
};

std::atomic<bool> g_running{false};
int g_listen_fd = -1;
int g_udp_fd = -1;
uint16_t g_port = MAIXVISION_DEFAULT_PORT;
std::thread g_accept_th;
std::thread g_udp_th;
std::mutex g_clients_mu;
std::vector<WsClient *> g_clients;

void remove_client(WsClient *c) {
    std::lock_guard<std::mutex> lk(g_clients_mu);
    for (auto it = g_clients.begin(); it != g_clients.end(); ++it) {
        if (*it == c) { g_clients.erase(it); break; }
    }
}

void send_mv_packet(WsClient *c, uint8_t msg_id, const uint8_t *payload, size_t plen) {
    std::vector<uint8_t> pkt(16 + plen);
    size_t n = maixvision_encode_packet(msg_id, payload, plen, pkt.data(), pkt.size());
    if (n > 0) {
        std::lock_guard<std::mutex> lk(c->send_mu);
        ws_send_binary(c->fd, pkt.data(), n);
    }
}

void handle_mv_packet(WsClient *c, const std::vector<uint8_t> &frame) {
    if (frame.size() < 11) return;
    if (frame[0] != 0xAC || frame[1] != 0xBE || frame[2] != 0xCB || frame[3] != 0xCA) return;
    uint8_t msg_id = frame[9];
    const uint8_t *body = frame.data() + 10;
    size_t body_len = frame.size() - 11;

    switch (msg_id) {
        case MV_MSG_CONN: {
            uint8_t ok = 0x01;
            send_mv_packet(c, MV_MSG_CONN_ACK, &ok, 1);
            break;
        }
        case MV_MSG_RUN: {
            std::string code((const char *)body, body_len);
            maix_ui_enter_py_live();
            esp_err_t err = maix_py_run_code(code.c_str(), "maixvision.py");
            uint8_t ok = (err == ESP_OK) ? 0x01 : 0x00;
            send_mv_packet(c, MV_MSG_RUN_ACK, &ok, 1);
            break;
        }
        case MV_MSG_STOP: {
            maix_py_stop();
            uint8_t ok = 0x01;
            send_mv_packet(c, MV_MSG_STOP_ACK, &ok, 1);
            break;
        }
        case MV_MSG_SET_FMT: {
            if (body_len >= 1) c->img_enabled = (body[0] != 0);
            uint8_t ok = 0x01;
            send_mv_packet(c, MV_MSG_SET_FMT_ACK, &ok, 1);
            break;
        }
        case MV_MSG_SET_QUALITY: {
            if (body_len >= 1) c->quality = body[0];
            uint8_t ok = 0x01;
            send_mv_packet(c, MV_MSG_SET_QUALITY_ACK, &ok, 1);
            break;
        }
        case MV_MSG_HEARTBEAT: {
            uint8_t ok = 0x01;
            send_mv_packet(c, MV_MSG_HEARTBEAT_ACK, &ok, 1);
            break;
        }
        default:
            break;
    }
}

void ws_client_loop(int fd) {
    char req[4096];
    ssize_t n = recv(fd, req, sizeof(req) - 1, 0);
    if (n <= 0) { close(fd); return; }
    req[n] = '\0';

    /* Find Sec-WebSocket-Key */
    const char *kp = strstr(req, "Sec-WebSocket-Key:");
    if (!kp) kp = strstr(req, "sec-websocket-key:");
    if (!kp) { close(fd); return; }
    kp += 18;
    while (*kp == ' ' || *kp == '\t') ++kp;
    const char *ke = strstr(kp, "\r\n");
    if (!ke) { close(fd); return; }

    std::string key(kp, (size_t)(ke - kp));
    std::string concat = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    uint8_t digest[20];
    sha1_compute((const uint8_t *)concat.data(), concat.size(), digest);
    std::string accept_key = b64_encode(digest, 20);

    std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " + accept_key + "\r\n\r\n";
    if (!send_all(fd, resp.data(), resp.size())) { close(fd); return; }

    WsClient *client = new WsClient();
    client->fd = fd;
    {
        std::lock_guard<std::mutex> lk(g_clients_mu);
        g_clients.push_back(client);
    }

    /* Send immediate CONN_ACK so MaixVision marks device connected */
    uint8_t ack = 0x01;
    send_mv_packet(client, MV_MSG_CONN_ACK, &ack, 1);

    /* RFC 6455 frame reader */
    while (g_running.load()) {
        uint8_t b[2];
        if (!ws_read_exact(fd, b, 2)) break;
        uint8_t opcode = b[0] & 0x0Fu;
        bool masked = (b[1] & 0x80u) != 0;
        uint64_t plen = b[1] & 0x7Fu;
        if (plen == 126) {
            uint8_t ext[2];
            if (!ws_read_exact(fd, ext, 2)) break;
            plen = ((uint64_t)ext[0] << 8) | ext[1];
        } else if (plen == 127) {
            uint8_t ext[8];
            if (!ws_read_exact(fd, ext, 8)) break;
            plen = 0;
            for (int i = 0; i < 8; ++i) plen = (plen << 8) | ext[i];
        }
        if (plen > 512u * 1024u) break;

        uint8_t mask[4] = {0, 0, 0, 0};
        if (masked && !ws_read_exact(fd, mask, 4)) break;

        std::vector<uint8_t> payload((size_t)plen);
        if (plen > 0 && !ws_read_exact(fd, payload.data(), (size_t)plen)) break;
        if (masked) {
            for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask[i & 3];
        }

        if (opcode == 0x08) break; /* Close */
        if (opcode == 0x09) {      /* Ping -> Pong */
            uint8_t pong[2] = {0x8A, 0x00};
            std::lock_guard<std::mutex> lk(client->send_mu);
            send_all(fd, pong, 2);
            continue;
        }
        if (opcode == 0x02 || opcode == 0x01) {
            handle_mv_packet(client, payload);
        }
    }

    remove_client(client);
    close(fd);
    delete client;
}

void accept_loop() {
    while (g_running.load()) {
        struct sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = accept(g_listen_fd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (!g_running.load()) break;
            usleep(10000);
            continue;
        }
        std::thread(ws_client_loop, cfd).detach();
    }
}

void udp_discovery_loop() {
    while (g_running.load()) {
        struct sockaddr_in src{};
        socklen_t slen = sizeof(src);
        char buf[256];
        ssize_t n = recvfrom(g_udp_fd, buf, sizeof(buf) - 1, 0, (struct sockaddr *)&src, &slen);
        if (n <= 0) {
            if (!g_running.load()) break;
            usleep(20000);
            continue;
        }
        char reply[256];
        int rlen = std::snprintf(reply, sizeof(reply),
            "{\"name\":\"MaixCAM2-K230\",\"chip\":\"Kendryte-K230\",\"ip\":\"%s\","
            "\"ws_port\":%u,\"comm_port\":5555,\"version\":\"4.10-k230\"}",
            maix_wifi_best_ip(), (unsigned)g_port);
        sendto(g_udp_fd, reply, (size_t)rlen, 0, (struct sockaddr *)&src, slen);
    }
}

} // namespace

extern "C" {

size_t maixvision_encode_packet(uint8_t msg_id, const uint8_t *payload, size_t payload_len,
                                uint8_t *out, size_t out_cap) {
    const size_t total = 11u + payload_len;
    if (!out || out_cap < total) return 0;
    const uint32_t data_len = (uint32_t)(3u + payload_len); /* ver + msg_id + payload + checksum */
    out[0] = 0xAC; out[1] = 0xBE; out[2] = 0xCB; out[3] = 0xCA;
    out[4] = (uint8_t)(data_len & 0xFFu);
    out[5] = (uint8_t)((data_len >> 8) & 0xFFu);
    out[6] = (uint8_t)((data_len >> 16) & 0xFFu);
    out[7] = (uint8_t)((data_len >> 24) & 0xFFu);
    out[8] = 0x00; /* P_VERSION */
    out[9] = msg_id;
    if (payload && payload_len > 0) std::memcpy(out + 10, payload, payload_len);
    out[10 + payload_len] = sum_u8(out, 10 + payload_len);
    return total;
}

bool maixvision_server_start(uint16_t port) {
    if (g_running.load()) return true;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(fd, 8) < 0) {
        close(fd);
        return false;
    }
    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &alen) == 0) {
        g_port = ntohs(addr.sin_port);
    } else {
        g_port = port;
    }

    g_listen_fd = fd;
    g_running.store(true);
    g_accept_th = std::thread(accept_loop);

    /* Optional UDP discovery responder on same port */
    int ufd = socket(AF_INET, SOCK_DGRAM, 0);
    if (ufd >= 0) {
        setsockopt(ufd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct timeval tv{0, 200000};
        setsockopt(ufd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        struct sockaddr_in uaddr{};
        uaddr.sin_family = AF_INET;
        uaddr.sin_addr.s_addr = INADDR_ANY;
        uaddr.sin_port = htons(g_port);
        if (bind(ufd, (struct sockaddr *)&uaddr, sizeof(uaddr)) == 0) {
            g_udp_fd = ufd;
            g_udp_th = std::thread(udp_discovery_loop);
        } else {
            close(ufd);
        }
    }

    std::printf("[MAIXVISION] IDE WebSocket + UDP Discovery listening on :%u\n", (unsigned)g_port);
    return true;
}

void maixvision_server_stop(void) {
    if (!g_running.exchange(false)) return;
    if (g_listen_fd >= 0) { shutdown(g_listen_fd, SHUT_RDWR); close(g_listen_fd); g_listen_fd = -1; }
    if (g_udp_fd >= 0) { close(g_udp_fd); g_udp_fd = -1; }
    if (g_accept_th.joinable()) g_accept_th.join();
    if (g_udp_th.joinable()) g_udp_th.join();
}

uint16_t maixvision_get_port(void) { return g_port; }

int maixvision_client_count(void) {
    std::lock_guard<std::mutex> lk(g_clients_mu);
    return (int)g_clients.size();
}

void maixvision_broadcast_jpeg(const uint8_t *jpg_data, size_t jpg_len) {
    if (!jpg_data || jpg_len == 0) return;
    std::lock_guard<std::mutex> lk(g_clients_mu);
    if (g_clients.empty()) return;

    std::vector<uint8_t> body(1 + jpg_len);
    body[0] = 1; /* IMG_ENCODE_JPEG */
    std::memcpy(body.data() + 1, jpg_data, jpg_len);

    std::vector<uint8_t> pkt(16 + body.size());
    size_t plen = maixvision_encode_packet(MV_MSG_IMG, body.data(), body.size(), pkt.data(), pkt.size());
    if (plen == 0) return;

    for (WsClient *c : g_clients) {
        if (!c->img_enabled) continue;
        std::lock_guard<std::mutex> slk(c->send_mu);
        ws_send_binary(c->fd, pkt.data(), plen);
    }
}

void maixvision_broadcast_output(const char *text) {
    if (!text || !text[0]) return;
    std::lock_guard<std::mutex> lk(g_clients_mu);
    if (g_clients.empty()) return;

    size_t tlen = std::strlen(text);
    std::vector<uint8_t> pkt(16 + tlen);
    size_t plen = maixvision_encode_packet(MV_MSG_OUTPUT, (const uint8_t *)text, tlen, pkt.data(), pkt.size());
    if (plen == 0) return;

    for (WsClient *c : g_clients) {
        std::lock_guard<std::mutex> slk(c->send_mu);
        ws_send_binary(c->fd, pkt.data(), plen);
    }
}

} // extern "C"
