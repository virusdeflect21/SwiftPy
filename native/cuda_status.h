#pragma once
#include <stddef.h>
#include <cuda_runtime.h>

/* Plain C ABI version 1. Use the calling thread's explicitly selected CUDA
   device. Every function except error accessors/abi returns 0 on success. */
extern "C" {
int spcuda_abi(void);
int spcuda_device_count(int* out);
int spcuda_set_device(int ordinal);
int spcuda_sync(void);
int spcuda_memory_info(size_t* free_bytes, size_t* total_bytes);
int spcuda_live_allocations(size_t* out);
const char* spcuda_last_error(void);
const char* spcuda_error_string(int code);
int spcuda_alloc(size_t bytes, void** out);
int spcuda_free(void* ptr);
int spcuda_h2d(void* dst, const void* src, size_t bytes);
int spcuda_d2h(void* dst, const void* src, size_t bytes);
int spcuda_d2d(void* dst, const void* src, size_t bytes);
int spcuda_zero(void* dst, size_t bytes);
int spcuda_fill(float* dst, size_t count, float value);
}
