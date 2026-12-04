#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAIXVISION_DEFAULT_PORT 7899

/* MaixVision Binary WebSocket Protocol Message IDs (compatible with Sipeed MaixVision IDE) */
#define MV_MSG_CONN            1
#define MV_MSG_CONN_ACK        2
#define MV_MSG_RUN             3
#define MV_MSG_RUN_ACK         4
#define MV_MSG_STOP            5
#define MV_MSG_IMG             6
#define MV_MSG_STOP_ACK        7
#define MV_MSG_OUTPUT          8
#define MV_MSG_SET_FMT         14
#define MV_MSG_SET_FMT_ACK     15
#define MV_MSG_HEARTBEAT       16
#define MV_MSG_HEARTBEAT_ACK   17
#define MV_MSG_SET_QUALITY     21
#define MV_MSG_SET_QUALITY_ACK 22

/* Start MaixVision WebSocket IDE server (TCP:port) + UDP Discovery beacon */
bool maixvision_server_start(uint16_t port);
void maixvision_server_stop(void);

uint16_t maixvision_get_port(void);
int maixvision_client_count(void);

/* Push live JPEG frame (MSG_ID_IMG) to all connected MaixVision IDE clients */
void maixvision_broadcast_jpeg(const uint8_t *jpg_data, size_t jpg_len);

/* Push live stdout/stderr output (MSG_ID_OUTPUT) to all connected MaixVision IDE clients */
void maixvision_broadcast_output(const char *text);

/* Build a spec-compliant MaixVision binary packet:
 * [0xAC 0xBE 0xCB 0xCA] [len:u32le] [ver=0] [msg_id] [payload...] [checksum_u8] */
size_t maixvision_encode_packet(uint8_t msg_id, const uint8_t *payload, size_t payload_len,
                                uint8_t *out, size_t out_cap);

#ifdef __cplusplus
}
#endif
