#include "cuda_status.h"
#include <algorithm>
#include <atomic>
#include <cstdio>

namespace {
std::atomic<size_t> live_buffers{0};
thread_local char last_message[320] = {};
int record(cudaError_t code, const char* op) {
    if (code == cudaSuccess) { last_message[0] = 0; return 0; }
    std::snprintf(last_message, sizeof(last_message), "%s: %s", op, cudaGetErrorString(code));
    return static_cast<int>(code);
}
int cp(void* out, const void* in, size_t n, cudaMemcpyKind kind) {
    if (!n) return 0;
    if (!out || !in) return record(cudaErrorInvalidValue, "cudaMemcpy(null)");
    return record(cudaMemcpy(out, in, n, kind), "cudaMemcpy");
}
__global__ void fill_kernel(float* dst, size_t n, float value) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) dst[i] = value;
}
}
extern "C" {
int spcuda_abi(void) { return 1; }
int spcuda_device_count(int* out) {
    if (!out) return record(cudaErrorInvalidValue, "cudaGetDeviceCount(null)");
    *out = 0; return record(cudaGetDeviceCount(out), "cudaGetDeviceCount");
}
int spcuda_set_device(int ordinal) { return record(cudaSetDevice(ordinal), "cudaSetDevice"); }
int spcuda_sync(void) { return record(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }
int spcuda_memory_info(size_t* available, size_t* total) {
    if (!available || !total) return record(cudaErrorInvalidValue, "cudaMemGetInfo(null)");
    return record(cudaMemGetInfo(available, total), "cudaMemGetInfo");
}
int spcuda_live_allocations(size_t* out) {
    if (!out) return record(cudaErrorInvalidValue, "spcuda_live_allocations(null)");
    *out = live_buffers.load(std::memory_order_relaxed);
    return 0;
}
const char* spcuda_last_error(void) { return last_message; }
const char* spcuda_error_string(int code) {
    return code > 0 ? cudaGetErrorString(static_cast<cudaError_t>(code)) : "SwiftPy CUDA kernel rejected the operation";
}
int spcuda_alloc(size_t n, void** out) {
    if (!out) return record(cudaErrorInvalidValue, "cudaMalloc(null)");
    *out = nullptr;
    if (!n) return 0;
    int rc = record(cudaMalloc(out, n), "cudaMalloc");
    if (!rc) live_buffers.fetch_add(1, std::memory_order_relaxed);
    return rc;
}
int spcuda_free(void* p) {
    if (!p) return 0;
    int rc = record(cudaFree(p), "cudaFree");
    if (!rc) live_buffers.fetch_sub(1, std::memory_order_relaxed);
    return rc;
}
int spcuda_h2d(void* dst,const void* src,size_t n) { return cp(dst, src, n, cudaMemcpyHostToDevice); }
int spcuda_d2h(void* dst,const void* src,size_t n) { return cp(dst, src, n, cudaMemcpyDeviceToHost); }
int spcuda_d2d(void* dst,const void* src,size_t n) { return cp(dst, src, n, cudaMemcpyDeviceToDevice); }
int spcuda_zero(void* dst,size_t n) {
    if (n && !dst) return record(cudaErrorInvalidValue, "cudaMemset(null)");
    return n ? record(cudaMemset(dst, 0, n), "cudaMemset") : 0;
}
int spcuda_fill(float* dst,size_t n,float x) {
    if (!n) return 0;
    if (!dst) return record(cudaErrorInvalidValue, "spcuda_fill(null)");
    int blocks = int(std::min<size_t>((n-1)/256+1, 65535));
    fill_kernel<<<blocks,256>>>(dst,n,x); return record(cudaGetLastError(), "fill_kernel");
}
}
