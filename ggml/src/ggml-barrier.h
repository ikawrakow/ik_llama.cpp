#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_BARRIER_SIZE 256

void ggml_barrier_init(void * barrier, size_t num_threads, int batch_size);

void ggml_barrier_destroy(void * barrier);

void ggml_barrier_arrive_and_wait(void * barrier, size_t tid);

#ifdef __cplusplus
}
#endif
