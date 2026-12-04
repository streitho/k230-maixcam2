#pragma once

#include "FreeRTOS.h"
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *TaskHandle_t;
typedef void (*TaskFunction_t)(void *);

typedef struct {
    TaskFunction_t fn;
    void *arg;
} _rtos_task_trampoline_t;

static inline void *_rtos_task_entry(void *p) {
    _rtos_task_trampoline_t *t = (_rtos_task_trampoline_t *)p;
    TaskFunction_t fn = t->fn;
    void *arg = t->arg;
    free(t);
    fn(arg);
    return NULL;
}

static inline void vTaskDelay(TickType_t ticks) {
    if (ticks > 0) usleep((useconds_t)ticks * 1000u);
}

static inline void vTaskDelete(TaskHandle_t handle) {
    if (handle == NULL) {
        pthread_exit(NULL);
    }
}

static inline BaseType_t xTaskCreatePinnedToCore(
    TaskFunction_t fn, const char *name, uint32_t stack_depth,
    void *param, UBaseType_t prio, TaskHandle_t *out_handle, BaseType_t core_id)
{
    (void)name;
    (void)prio;
    (void)core_id;
    _rtos_task_trampoline_t *t = (_rtos_task_trampoline_t *)malloc(sizeof(*t));
    if (!t) return pdFAIL;
    t->fn = fn;
    t->arg = param;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    size_t req_stack = (stack_depth < 262144u) ? 262144u : (size_t)stack_depth;
    pthread_attr_setstacksize(&attr, req_stack);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);

    pthread_t th = 0;
    int rc = pthread_create(&th, &attr, _rtos_task_entry, t);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        free(t);
        return pdFAIL;
    }
    if (out_handle) *out_handle = (TaskHandle_t)(uintptr_t)th;
    return pdPASS;
}

static inline BaseType_t xTaskCreate(
    TaskFunction_t fn, const char *name, uint32_t stack_depth,
    void *param, UBaseType_t prio, TaskHandle_t *out_handle)
{
    return xTaskCreatePinnedToCore(fn, name, stack_depth, param, prio, out_handle, 0);
}

#ifdef __cplusplus
}
#endif
