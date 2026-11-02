#include <cuda.h>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

#include "cudaDeviceQuery.h"

// Launch only one block to calcaulte the latency using a pointer-chasing
// array technique
#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

constexpr int kThreadsPerWarp = 32;
typedef uint64_t uint64_t;  ///< Whether to use 32-bit, 64-bit or 128-bit loads

// Iterate over Warp numbers, strides, and Number of successive instructions per thread (InstPerThread)
// The following indices are [Min, Max) with step size of 2, i.e. np.logspace(Min, Max, base=2, endpoint=False)
constexpr int kMinWarpsNum = 1;
constexpr int kMaxWarpsNum = 8;
constexpr int kMinStride = 1;  // if stride = 1, shared memory accesses are always coalesced
constexpr int kMaxStride = 8;
constexpr int kMinInstPerThread = 1;
constexpr int kMaxInstPerThread = 32;

// For Array length, indices are [Min, Max) with step size of 8, i.e. np.logspace(Min, Max, base=8, endpoint=False)
// Make sure kMinArrayLen * 8B < L1_SIZE, while kMaxArrayLen * 8B > L2_SIZE
constexpr uint64_t kMinArrayLen = 4 * 1024;
constexpr uint64_t kMaxArrayLen = 32 * 1024 * 1024lu;


// iterate over the array ITERS times
constexpr int kIter = 1024 * 1024;
constexpr int kMaxThreads = kThreadsPerWarp * kMaxWarpsNum;

static_assert(kMinArrayLen % kMaxThreads == 0, "kArrayLen must be a multiple of kMaxThreads");

// Initialize the array for pointer-chasing. Each thread access separate memory locations in the array.
// The array wraps around at the end.
__global__ void initArray(uint64_t *src, uint32_t step, uint64_t array_len) {
  size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
  size_t total_threads = blockDim.x * gridDim.x;
  int iter_max = CEIL_DIV(array_len, total_threads);
  for (size_t iter = 0; iter < iter_max; iter++) {
    size_t i = tid + iter * total_threads;
    if (i < array_len) {
      src[i] = (i + step) % array_len;
    }
  }
}


__global__ void global_latency(uint64_t *src, uint64_t *sink, uint32_t stride) {
  // dim3 block(kThreadsPerWarp, warps_num)
  // dim3 grid(1)
  // thread index
  uint32_t tid = threadIdx.x + threadIdx.y * blockDim.x;
  uint32_t  total_threads = blockDim.x * blockDim.y;

  uint64_t p_chaser = tid * stride;

  // pointer-chasing kIter times
  for (uint32_t i = 0; i < kIter; ++i) {
    #pragma unroll
      p_chaser = src[p_chaser];
    }

  // Trick compiler not to eliminate LDG, while avoiding uncessary writes.
  if (tid > kThreadsPerWarp * blockDim.x) 
  {
    sink[tid] = p_chaser;
  }
}

template <int ArraySize>
void meansureLatency(uint64_t *src_d, uint64_t *sink_d, uint32_t stride) {
  dim3 grid(1);   // only 1 block to stress the shared memory of 1 SM
  dim3 block(kThreadsPerWarp, 1);
  int warps_num = 1;
  // iteratin on stride
  for (int stride = kMinStride; stride < kMaxStride; stride = stride * 2) {
    // initialize the array at full speed
      initArray<<<gNumSM * 2, gWarpSize * 8>>>(src_d, kThreadsPerWarp * warps_num * stride, array_len); 
      checkGPUErrors(cudaPeekAtLastError());
      cudaDeviceSynchronize();
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      cudaEventRecord(start);
      global_latency<<<grid, block>>>(src_d, sink_d, stride);
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);
      checkGPUErrors(cudaPeekAtLastError());
      float milliseconds = 0;
      cudaEventElapsedTime(&milliseconds, start, stop);
      float cycles = milliseconds * 1000 * gCoreFrequency;
      float lat = cycles / kIter;  // 4 LSU per SM.
      printf("%lu,%d,%d,%d,%.1f,%.2f\n", array_len * sizeof(uint64_t), InstPerThread, warps_num, stride, lat, bw);
  }
}


int main() {
  initializeDeviceProp(0);
  uint64_t *sink_d;
  uint64_t *src_d;
  checkGPUErrors(cudaMalloc(&src_d, kMaxArrayLen * sizeof(uint64_t)));
  checkGPUErrors(cudaMalloc(&sink_d, kMaxThreads * sizeof(uint64_t)));

  {
    int array_len = 1024; 
    int warps_num = 1;
    printf("L1 latency: ");
      dim3 grid(1);   // only 1 block to stress the shared memory of 1 SM
      dim3 block(kThreadsPerWarp, warps_num);
      // iteratin on stride
      for (int stride = kMinStride; stride < kMaxStride; stride = stride * 2) {
        // initialize the array at full speed
          initArray<<<gDeviceParams.NumSM * 2, gDeviceParams.WarpSize * 8>>>(src_d, kThreadsPerWarp * warps_num * stride, array_len); 
          checkGPUErrors(cudaPeekAtLastError());
          cudaDeviceSynchronize();
          cudaEvent_t start, stop;
          cudaEventCreate(&start);
          cudaEventCreate(&stop);
          cudaEventRecord(start);
          global_latency<<<grid, block>>>(src_d, sink_d, stride);
          cudaEventRecord(stop);
          cudaEventSynchronize(stop);
          checkGPUErrors(cudaPeekAtLastError());
          float milliseconds = 0;
          cudaEventElapsedTime(&milliseconds, start, stop);
          float cycles = milliseconds * 1000 * gDeviceParams.CoreFrequency;
          float lat = cycles / kIter;  // 4 LSU per SM.
          printf("%lu,%d,%d,%d,%.1f,%.2f\n", array_len * sizeof(uint64_t), InstPerThread, warps_num, stride, lat, bw);
    }
  }
  // free
  cudaFree(sink_d);
  cudaFree(src_d);

  return 0;
}
