// 测试32-bit, 64-bit, 128-bit下global bandwidth峰值

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <tuple>

constexpr int kIter = 1024;
constexpr int kWarpPerBlock = 16;
constexpr int kUnroll = 8;

// Each block access separate subarray to avoid sharing in L2 Cache
template <typename DataType>
__global__ void mem_bw(DataType *array, DataType *sink_g, bool always_false) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  DataType temp[kUnroll];
  for(int iter = 0; iter < kIter; iter += kUnroll)
  {
    #pragma unroll
    for(int i = 0; i < kUnroll; i++)
    {
      temp[i] = array[((iter + i) * blockDim.x * gridDim.x + tid)];
    }
    // Trick compiler not to eliminate LDG, while avoiding uncessary writes.
      for(int i = 0; i < kUnroll; i++)
      {
        // if(always_false) // not working on NVCC. NVCC will optimize the condition to the beginning of the function
        if (*reinterpret_cast<uint32_t*>(&temp[i]) > blockDim.x * gridDim.x) 
        {
          sink_g[((iter + i) * blockDim.x * gridDim.x + tid)] = temp[i];
        }
      }
  }
}

void checkGPUErrors(cudaError_t err) {
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

template <typename DataType>
float measure() {
  cudaDeviceProp deviceProp;
  checkGPUErrors(cudaGetDeviceProperties(&deviceProp, 0));

  const int BlockNum = deviceProp.multiProcessorCount;
  const int ThreadsPerBlock = kWarpPerBlock * deviceProp.warpSize;
  uint64_t total_byte = BlockNum * ThreadsPerBlock * sizeof(DataType) * kIter;
  float total_Mbyte = (float)total_byte / 1024 / 1024;
  printf("BlockNum, ThreadsPerBlock: %d, %d\n", BlockNum, ThreadsPerBlock);
  // memory footprint of the kernel
  float footprint_MByte = (float)BlockNum * ThreadsPerBlock * sizeof(DataType) * kIter / 1024 / 1024;
  printf("Memory Footprint = %f (MB)\n", footprint_MByte);

  DataType *posArray_g;
  checkGPUErrors(cudaMalloc(&posArray_g, total_byte));
  checkGPUErrors(cudaMemset(posArray_g, 0, total_byte));   // set all value to 0
  DataType *sink_g;
  checkGPUErrors(cudaMalloc(&sink_g, deviceProp.warpSize * sizeof(DataType)));
  // Warpup
  mem_bw<<<1, ThreadsPerBlock>>>(posArray_g, sink_g, false);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  mem_bw<<<BlockNum, ThreadsPerBlock>>>(posArray_g, sink_g, false);
  checkGPUErrors(cudaPeekAtLastError());
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);
  float bw_sec = footprint_MByte / milliseconds;
  float max_bw = (float)2 * deviceProp.memoryClockRate * 1e-3f * deviceProp.memoryBusWidth / 8;
  float percent = bw_sec / max_bw * 100;

  checkGPUErrors(cudaFree(posArray_g));
  checkGPUErrors(cudaFree(sink_g));
  return bw_sec;
}

int main() {
  float bw = measure<float>();
  printf("32-bit Global BW = %f (GB/s)\n", bw);

  bw = measure<uint64_t>();
  printf("64-bit Global BW = %f (GB/s)\n", bw);
  
  bw = measure<float4>();
  printf("128-bit Global BW = %f (GB/s)\n", bw);

  return 0;
}