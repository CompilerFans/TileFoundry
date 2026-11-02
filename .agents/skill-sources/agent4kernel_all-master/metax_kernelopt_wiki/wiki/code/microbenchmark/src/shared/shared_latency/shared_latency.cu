#include <cuda.h>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

#include "cudaDeviceQuery.h"

// Launch only one block to calcaulte the latency using a pointer-chasing
// array technique

constexpr int kThreadsPerWarp = 32;
typedef uint32_t LoadType;  ///< Whether to use 32-bit, 64-bit or 128-bit loads

// Iterate over Warp numbers, strides, and Number of successive instructions per thread
constexpr int kMinWarpsNum = 1;
constexpr int kMaxWarpsNum = 16;
constexpr int kMinStride = 1;  // if stride = 1, shared memory accesses are always coalesced
constexpr int kMaxStride = 2;
constexpr int kMinInstPerThread = 1;
constexpr int kMaxInstPerThread = 64;
// All indices are [Min, Max) with step size of 2, i.e. np.logspace(Min, Max, base=2, endpoint=False)

// iterate over the array ITERS times
constexpr int kIter = 1024;
constexpr int kSharedSize = 32 * 1024;
constexpr int kMaxThreads = kThreadsPerWarp * kMaxWarpsNum;


template <int InstPerThread>
__global__ void shared_lat(uint32_t *duration, uint32_t *sink,
                           uint32_t stride) {
  // dim3 block(kThreadsPerWarp, warps_num)
  // thread index
  uint32_t tid = threadIdx.x;
  uint32_t wid = threadIdx.y;
  constexpr int kArraySize = kSharedSize / sizeof(LoadType);
  __shared__ LoadType s[kArraySize]; // static shared memory

  // initialize the pointer-chasing array with 1 thread. Wrap around at the end.
    for (size_t i = tid; i < (kArraySize - blockDim.x); i += blockDim.x)
    {
      s[i] = (i + blockDim.x) % kArraySize;
    }
    s[kArraySize - blockDim.x + tid] = tid;

  __syncthreads();
  // start timing
  uint32_t start = clock64();
  LoadType p_chaser[InstPerThread];
  // initalize pointer chaser
  #pragma unroll
    for (int j = 0; j < InstPerThread; ++j) {
      p_chaser[j] = (tid + j) * stride;
    }

  // pointer-chasing kIter times
  for (uint32_t i = 0; i < kIter; ++i) {
    #pragma unroll
    for (int j = 0; j < InstPerThread; ++j) {
      p_chaser[j] = s[p_chaser[j]];
    }
  }


  __syncthreads();
    // stop timing
  uint32_t stop = clock64();

  // write duration back to memory
  if (tid + wid * blockDim.x == 0) {
    duration[wid] = stop - start;
     for (int j = 0; j < InstPerThread; ++j) {
        sink[j] = (uint32_t)p_chaser[j];
     }
  }
  // avoid compiler optimization: dead code elimination
}



// Template structure for kernel invocation
template <int InstPerThread>
struct KernelLauncher {
    static void launch(uint32_t *duration, uint32_t *duration_d, uint32_t *sink_d) {
      for (int warps_num = kMinWarpsNum; warps_num < kMaxWarpsNum; warps_num = warps_num * 2) {

        dim3 grid(1);   // only 1 block to stress the shared memory of 1 SM
        dim3 block(kThreadsPerWarp, warps_num);
        // iteratin on stride
        for (int stride = kMinStride; stride < kMaxStride; stride = stride * 2) {
          shared_lat<InstPerThread><<<grid, block>>>(duration_d, sink_d, stride);
          checkGPUErrors(cudaPeekAtLastError());

          checkGPUErrors(cudaMemcpy(duration, duration_d, kMaxThreads * sizeof(uint32_t), cudaMemcpyDeviceToHost));

          float lat = (float)duration[0] / kIter;
          float bw = (float)warps_num * sizeof(LoadType) * kIter * InstPerThread * kThreadsPerWarp / duration[0];
          printf("%d,%d,%d,%.1f,%.2f\n", InstPerThread, warps_num, stride, lat, bw);
        }
      }
    }
};

// Recursive template to iterate over InstPerThread. 
template <int Start, int End>
struct Iterate {
    static void execute(uint32_t *duration, uint32_t *duration_d, uint32_t *sink_d) {
        KernelLauncher<Start>::launch(duration, duration_d, sink_d);
        Iterate<Start * 2, End>::execute(duration, duration_d, sink_d);
    }
};

// Specialization to end the recursion
template <int End>
struct Iterate<End, End> {
    static void execute(uint32_t *duration, uint32_t *duration_d, uint32_t *sink_d) {
        // End of iteration
    }
};

int main() {
  initializeDeviceProp(0);
  assert(kSharedSize  < gMaxSharedMem);
  uint32_t *duration = (uint32_t *)malloc( kMaxThreads * sizeof(uint32_t));
  uint32_t *sink_d;
  uint32_t *duration_d;

  checkGPUErrors(cudaMalloc(&duration_d, kMaxThreads * sizeof(uint32_t)));
  checkGPUErrors(cudaMalloc(&sink_d, kMaxThreads * sizeof(uint32_t)));

  printf("InstPerThread,#Warp,Stride,Latency(cycle),Bandwidth(B/cycle)\n");

  Iterate<kMinInstPerThread, kMaxInstPerThread>::execute(duration, duration_d, sink_d);

  // free
  free(duration);
  cudaFree(duration_d);
  cudaFree(sink_d);

  return 0;
}
