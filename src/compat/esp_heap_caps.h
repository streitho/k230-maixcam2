#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MALLOC_CAP_SPIRAM   (1 << 0)
#define MALLOC_CAP_8BIT     (1 << 1)
#define MALLOC_CAP_INTERNAL (1 << 2)
#define MALLOC_CAP_DMA      (1 << 3)
#define MALLOC_CAP_DEFAULT  (1 << 4)

static inline void *heap_caps_malloc(size_t size, uint32_t caps) {
    (void)caps;
    return malloc(size);
}

static inline void *heap_caps_calloc(size_t n, size_t size, uint32_t caps) {
    (void)caps;
    return calloc(n, size);
}

static inline void *heap_caps_realloc(void *ptr, size_t size, uint32_t caps) {
    (void)caps;
    return realloc(ptr, size);
}

static inline void heap_caps_free(void *ptr) {
    free(ptr);
}

static inline size_t heap_caps_get_free_size(uint32_t caps) {
    (void)caps;
    return 768u * 1024u * 1024u;
}

static inline uint32_t esp_get_free_heap_size(void) {
    return 512u * 1024u * 1024u;
}

#ifdef __cplusplus
}
#endif
