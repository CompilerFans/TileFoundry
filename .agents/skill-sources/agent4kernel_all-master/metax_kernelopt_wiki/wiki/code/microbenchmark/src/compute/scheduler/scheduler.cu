#include <algorithm>
#include <cuda.h>
#include <mma.h>
#include <iostream>
#include <algorithm>

#include "cudaDeviceQuery.h"

constexpr int kIter = 4096;
constexpr int kNumWarps = 1024/kWarpSize;
constexpr int kNumThreads = 1024;

// smem初始化为1
// 每个线程读取smem[tid]，然后执行kCompute2Mem次乘法
// 这样，所有warp对smem的读都是coalesced的
// 同时，乘法之后访存地址不会变化。
template <int NUM_COMPUTE>
__global__ void scheduler(uint64_t *duration, uint32_t *res) {
  
  int tid = threadIdx.x;
  int wid = threadIdx.x / kWarpSize;
  constexpr int kSmemSize = kWarpSize * kNumWarps;

  __shared__ uint32_t smem[kSmemSize];
  smem[tid] = 1;

  __syncthreads();

  // start timing
  uint64_t start = clock64();
  uint32_t temp = tid;
  for(int i = 0; i < kIter; ++i) {
    uint32_t load = smem[temp];
    for (int j = 0; j < NUM_COMPUTE; ++j) {
      temp *= load;
    }
    temp = temp % kSmemSize;
  }
  // stop timing
  uint64_t stop = clock64();
  // synchronize all threads
  __syncthreads();


  // Trick compiler not to optimize out the mma loop
  if (tid > blockDim.x) {
    res[tid] = temp;
  }

  // write time and data back to memory
  if(tid % kWarpSize == 0)
    duration[wid] = stop - start;
}

template <int NUM_COMPUTE>
void measureScheduler(uint64_t *duration, uint64_t *duration_g, uint32_t *res_g) {
    
    // warmup in case of Driver triggers runtime recompilation
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds = 0;

    cudaEventRecord(start);
    scheduler<NUM_COMPUTE><<<1, kNumThreads>>>(duration_g, res_g);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    // std::cout << "warmup time = " << milliseconds * 1000 << " us\n";
    cudaDeviceSynchronize();


    cudaEventRecord(start);
    scheduler<NUM_COMPUTE><<<1, kNumThreads>>>(duration_g, res_g);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    // std::cout << "kernel time = " << milliseconds * 1000 << " us\n";

    checkGPULastErrors();

    checkGPUErrors(cudaMemcpy(duration, duration_g, kNumWarps * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));

  uint64_t total_time = *std::max_element(&duration[0], &duration[kNumWarps]);
  // uint64_t total_time = duration[0];
  // calculate the standard deviation
  double avg = 0;
  for(int i = 0; i < kNumWarps; ++i) {
    avg += duration[i];
  }
  avg /= kNumWarps;
  double std = 0;
  for(int i = 0; i < kNumWarps; ++i) {
    std += (duration[i] - avg) * (duration[i] - avg);
  }
  std = sqrt(std / kNumWarps);

  std::cout << NUM_COMPUTE <<"," << milliseconds*1000 <<","<< total_time<<","<<std;
  // for(int i = 0; i < kNumWarps; ++i) {
  //   std::cout << duration[i] << " ";
  // }
  std::cout << "\n";
}

void test_scheduler() {

  initializeDeviceProp(0);
  const int kNumThreads = gDeviceParams.MaxThreadsPerBlock;
  const int kNumWarps = kNumThreads / kWarpSize;
  uint64_t *duration = (uint64_t *)malloc(kNumWarps * sizeof(uint64_t));
  uint64_t *duration_g;
  uint32_t *res_g;
  checkGPUErrors(cudaMalloc(&duration_g, kNumWarps * sizeof(uint64_t)));
  checkGPUErrors(cudaMalloc(&res_g, kNumThreads * sizeof(uint32_t)));
  std::cout << "compute2mem,event,clock64,std";
  // for(int i = 0; i < kNumWarps; ++i) {
  //   std::cout << ",warp" << i;
  // }
  std::cout << "\n";
  measureScheduler<1>(duration, duration_g, res_g);
  measureScheduler<2>(duration, duration_g, res_g);
  measureScheduler<3>(duration, duration_g, res_g);
  measureScheduler<4>(duration, duration_g, res_g);
  measureScheduler<5>(duration, duration_g, res_g);
  measureScheduler<6>(duration, duration_g, res_g);
  measureScheduler<7>(duration, duration_g, res_g);
  measureScheduler<8>(duration, duration_g, res_g);
  measureScheduler<9>(duration, duration_g, res_g);
  measureScheduler<10>(duration, duration_g, res_g);
  measureScheduler<11>(duration, duration_g, res_g);
  measureScheduler<12>(duration, duration_g, res_g);
  measureScheduler<13>(duration, duration_g, res_g);
  measureScheduler<14>(duration, duration_g, res_g);
  measureScheduler<15>(duration, duration_g, res_g);
  measureScheduler<16>(duration, duration_g, res_g);
  measureScheduler<17>(duration, duration_g, res_g);
  measureScheduler<18>(duration, duration_g, res_g);
  measureScheduler<19>(duration, duration_g, res_g);
  measureScheduler<20>(duration, duration_g, res_g);
}


int main() {

  initializeDeviceProp(0);
  test_scheduler();
}