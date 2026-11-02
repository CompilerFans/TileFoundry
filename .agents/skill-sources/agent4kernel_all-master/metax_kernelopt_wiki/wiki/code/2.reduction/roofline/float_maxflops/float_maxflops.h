#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <tuple>



constexpr int REPEAT_TIMES = 65536;

template <class T>
__global__ void max_flops(T *data1, T *data2, T *res) {
  // thread index
  uint32_t tid = threadIdx.x;
  T in1 = 2.0;
  T in2 = data1[tid];

  T temp = 0;
  for(int iter = 0; iter < REPEAT_TIMES; iter++)
  {
    temp += in1 * in2;
  }
  // TODO 尝试如果去掉下面这段代码会怎么样？编译器会优化掉前面的代码
    res[tid] = temp;
}

template <class T>
float test_max_flops() {

  // 使用cudaRuntime获取设备属性
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, 0);

  const int BlockNum = 1;
  const int ThreadsPerBlock = deviceProp.maxThreadsPerBlock; // 使用cudaRuntime获取
  const int TotalThreads = BlockNum * ThreadsPerBlock;
  T *data1 = (T *)malloc(TotalThreads * sizeof(T));
  T *data2 = (T *)malloc(TotalThreads * sizeof(T));
  T *res_g;
  T *data1_g;
  T *data2_g;

  for (uint32_t i = 0; i < TotalThreads; i++) {
    data1[i] = (T)i;
    data2[i] = (T)i;
  }

  cudaMalloc(&data1_g, TotalThreads * sizeof(T));
  cudaMalloc(&data2_g, TotalThreads * sizeof(T));
  cudaMalloc(&res_g, TotalThreads * sizeof(T));

  cudaMemcpy(data1_g, data1, TotalThreads * sizeof(T),
                       cudaMemcpyHostToDevice);
  cudaMemcpy(data2_g, data2, TotalThreads * sizeof(T),
                       cudaMemcpyHostToDevice);
  // warm up
  max_flops<T><<<BlockNum, ThreadsPerBlock>>>(data1_g, data2_g, res_g);

  // start to measure
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  max_flops<T><<<BlockNum, ThreadsPerBlock>>>(data1_g, data2_g, res_g);
  cudaPeekAtLastError();
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);

  float flops;
  // 2 flops per FMA
  flops = (float)((REPEAT_TIMES * TotalThreads * 2) /
          (milliseconds * 1e6));
  printf("FLOP per SM = %f (GFLOPs/SM)\n", flops);
  printf("Total Flops = %f TFLOPS\n", flops * deviceProp.multiProcessorCount * 1e-3f);

  return flops;
}