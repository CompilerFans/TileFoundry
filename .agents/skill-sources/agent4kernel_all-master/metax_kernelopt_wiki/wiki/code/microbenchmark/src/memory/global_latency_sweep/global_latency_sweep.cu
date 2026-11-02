#include <cuda.h>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

#include "cudaDeviceQuery.h"

// Launch only one block to calcaulte the latency and bandwidth using pointer-chasing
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
constexpr int kMinInstPerThread = 16;
constexpr int kMaxInstPerThread = 64;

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


template <int InstPerThread>
__global__ void dram_lat(uint64_t *src, uint64_t *sink, uint32_t stride) {
  // dim3 block(kThreadsPerWarp, warps_num)
  // dim3 grid(1)
  // thread index
  uint32_t tid = threadIdx.x + threadIdx.y * blockDim.x;
  uint32_t  total_threads = blockDim.x * blockDim.y;

  uint64_t p_chaser[InstPerThread];
  // initalize pointer chaser
  #pragma unroll
  for (int j = 0; j < InstPerThread; ++j) {
    p_chaser[j] = (tid + j * total_threads) * stride;
  }

  // pointer-chasing kIter times
  for (uint32_t i = 0; i < kIter; ++i) {
    #pragma unroll
    for (int j = 0; j < InstPerThread; ++j) {
      p_chaser[j] = src[p_chaser[j]];
    }
  }

  // Trick compiler not to eliminate LDG, while avoiding uncessary writes.
  if (tid > kThreadsPerWarp * blockDim.x) 
  {
    int temp = 0;
    for (int j = 0; j < InstPerThread; ++j) {
      temp += (int)p_chaser[j];
    }
    sink[tid] = temp;
  }
}



// Template structure for kernel invocation
template <int InstPerThread>
struct KernelLauncher {
    static void launch(uint64_t *src_d, uint64_t *sink_d) {
      for (int warps_num = kMinWarpsNum; warps_num < kMaxWarpsNum; warps_num = warps_num * 2) {
        dim3 grid(1);   // only 1 block to stress the shared memory of 1 SM
        dim3 block(kThreadsPerWarp, warps_num);
        // iteratin on stride
        for (int stride = kMinStride; stride < kMaxStride; stride = stride * 2) {
          // initialize the array at full speed
          for (uint64_t array_len = kMinArrayLen; array_len < kMaxArrayLen; array_len *= 8) {
            initArray<<<gNumSM * 2, gWarpSize * 8>>>(src_d, kThreadsPerWarp * warps_num * InstPerThread * stride, array_len); 
            checkGPUErrors(cudaPeekAtLastError());
            cudaDeviceSynchronize();
            constexpr int kNumTests = 8;
            float test_cycles[kNumTests];
            for (int test = 0; test < kNumTests; test++)
            {
              cudaEvent_t start, stop;
              cudaEventCreate(&start);
              cudaEventCreate(&stop);
              cudaEventRecord(start);
              dram_lat<InstPerThread><<<grid, block>>>(src_d, sink_d, stride);
              cudaEventRecord(stop);
              cudaEventSynchronize(stop);
              checkGPUErrors(cudaPeekAtLastError());
              float milliseconds = 0;
              cudaEventElapsedTime(&milliseconds, start, stop);
              test_cycles[test] = milliseconds;
            }

            // calculate averge and relative standard deviation of cycles
            float sum = 0;
            for (int test = 0; test < kNumTests; test++)
            {
              sum += test_cycles[test];
            }
            float avg = sum / kNumTests;
            float var = 0;
            for (int test = 0; test < kNumTests; test++)
            {
              var += (test_cycles[test] - avg) * (test_cycles[test] - avg);
            }
            var = var / kNumTests;
            float norm_var = var / avg / avg * 100;
            
            float cycles = avg * 1000 * gCoreFrequency / kIter;   // 1 LSU per SMSP (PEU), 4 SMSP per SM (AP)
            float bw = (float)warps_num * sizeof(uint64_t) * kIter * InstPerThread * kThreadsPerWarp / 1024 /1024 / 1024 / (avg / 1000);
            printf("%lu,%d,%d,%d,%.1f,%.2f,%.3f\n", array_len * sizeof(uint64_t), InstPerThread, warps_num, stride, cycles, bw, norm_var);
          }
        }
      }
    }
};

// Recursive template to iterate over InstPerThread. 
template <int Start, int End>
struct Iterate {
    static void execute(uint64_t *src_d, uint64_t *sink_d) {
        KernelLauncher<Start>::launch(src_d, sink_d);
        Iterate<Start * 2, End>::execute(src_d, sink_d);
    }
};

// Specialization to end the recursion
template <int End>
struct Iterate<End, End> {
    static void execute(uint64_t *src, uint64_t *sink) {
        // End of iteration
    }
};

int main() {
  initializeDeviceProp(0);
  uint64_t *sink_d;
  uint64_t *src_d;
  checkGPUErrors(cudaMalloc(&src_d, kMaxArrayLen * sizeof(uint64_t)));
  checkGPUErrors(cudaMalloc(&sink_d, kMaxThreads * sizeof(uint64_t)));

  printf("ArraySize,InstPerThread,#Warp,Stride,Latency(cycles),Bandwidth(GB/sec),NormVar(%%)\n");

  Iterate<kMinInstPerThread, kMaxInstPerThread>::execute(src_d, sink_d);

  cudaFree(sink_d);
  cudaFree(src_d);

  return 0;
}
