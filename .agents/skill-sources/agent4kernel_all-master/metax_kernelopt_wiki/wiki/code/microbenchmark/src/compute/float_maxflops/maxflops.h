#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <tuple>

#include "cudaDeviceQuery.h"

constexpr int REPEAT_TIMES = 65536;

template <class T>
__global__ void max_flops(T *data1, T *data2, T *sink) {
  // thread index
  uint32_t tid = threadIdx.x;
  T in1 = 2.0;
  T in2 = data1[tid];

  T temp = 0;
  for(int iter = 0; iter < REPEAT_TIMES; iter++)
  {
    temp += in1 * in2;
  }
  sink[tid] = temp;
}

template <class T>
float test_max_flops() {

  initializeDeviceProp(0);
  const int BlockNum = 1;
  const int ThreadsPerBlock = gDeviceParams.MaxThreadsPerBlock;
  const int TotalThreads = BlockNum * ThreadsPerBlock;
  T *data1 = (T *)malloc(TotalThreads * sizeof(T));
  T *data2 = (T *)malloc(TotalThreads * sizeof(T));
  T *sink_g;
  T *data1_g;
  T *data2_g;

  for (uint32_t i = 0; i < TotalThreads; i++) {
    data1[i] = (T)i;
    data2[i] = (T)i;
  }

  checkGPUErrors(cudaMalloc(&data1_g, TotalThreads * sizeof(T)));
  checkGPUErrors(cudaMalloc(&data2_g, TotalThreads * sizeof(T)));
  checkGPUErrors(cudaMalloc(&sink_g, TotalThreads * sizeof(T)));

  checkGPUErrors(cudaMemcpy(data1_g, data1, TotalThreads * sizeof(T),
                       cudaMemcpyHostToDevice));
  checkGPUErrors(cudaMemcpy(data2_g, data2, TotalThreads * sizeof(T),
                       cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  max_flops<T><<<BlockNum, ThreadsPerBlock>>>(data1_g, data2_g, sink_g);
  checkGPUErrors(cudaPeekAtLastError());
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);

  float flops;
  // 2 flops per FMA
  flops = (float)((REPEAT_TIMES * TotalThreads * 2) /
          (milliseconds * gDeviceParams.CoreFrequency * 1000));
  printf("FLOP per SM = %f (flop/clk/SM)\n", flops);
  printf("Total Flops = %f TFLOPS\n", flops * gDeviceParams.NumSM * gDeviceParams.CoreFrequency / 1e6);

  return flops;
}