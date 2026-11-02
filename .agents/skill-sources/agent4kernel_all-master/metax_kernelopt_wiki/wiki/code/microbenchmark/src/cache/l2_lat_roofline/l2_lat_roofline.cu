#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
// #include "deviceQuery.h"
#include <tuple>

#include "../../../hw_def/hw_def.h"

#define DEBUG 0

#if DEBUG == 1

constexpr int WarpsStart = 2;
constexpr int WarpsEnd = 4;   // maxium number of warps on GPU

constexpr int ThreadsPerWarp = 32;
constexpr int IterCount = 4;   // number of iterations of pointer chasing per thread.

#else

constexpr int WarpsStart = 4;
// constexpr int WarpsStart = 4096;
constexpr int WarpsEnd = 65536;   // maxium number of warps on GPU

constexpr int ThreadsPerWarp = 32;
constexpr int IterCount = 32;   // number of iterations of pointer chasing per thread.

#endif

constexpr int ThreadsMax = WarpsEnd * ThreadsPerWarp;
// Memory footprint of pointer-chasing array. 32 * 32 * 65536 *8B = 512MB
// Make sure ArraySizeMax <  L2_SIZE (40MB on A100) 
constexpr uint64_t ArraySizeMax = 32 * 1024 * 1024 / 8; 

constexpr int MaxWarpPerBlock = 32; 


struct Param_Struct {
  Param_Struct() {
    startClk = (uint32_t *)malloc(WarpsEnd * sizeof(uint32_t));
    stopClk = (uint32_t *)malloc(WarpsEnd * sizeof(uint32_t));
    dsink = (uint64_t *)malloc(WarpsEnd * sizeof(uint64_t));

    gpuErrchk(cudaMalloc(&startClk_g, WarpsEnd * sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(&stopClk_g, WarpsEnd * sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(&dsink_g, WarpsEnd * sizeof(uint64_t)));
  }

  ~Param_Struct() {
    free(startClk);
    free(stopClk);
    free(dsink);

    gpuErrchk(cudaFree(startClk_g));
    gpuErrchk(cudaFree(stopClk_g));
    gpuErrchk(cudaFree(dsink_g));
  }

  void memcpyd2h() {
    gpuErrchk(cudaMemcpy(startClk, startClk_g, WarpsEnd * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(stopClk, stopClk_g, WarpsEnd * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(dsink, dsink_g, WarpsEnd * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
  }
  uint32_t getDuration(){
    uint32_t duration = 0;
    for(int i = 0; i < WarpsEnd; i++)
    {
      uint32_t temp = stopClk[i] - startClk[i];
      if(temp > duration)
        duration = temp;
    }
    return duration;
  }

  uint32_t *startClk;
  uint32_t *stopClk;
  uint64_t *dsink;

  uint32_t *startClk_g;
  uint32_t *stopClk_g;
  uint64_t *dsink_g;
};

__global__ void l2_lat_roofline(uint64_t *array, uint32_t *startClk_g, uint32_t *stopClk_g, uint64_t *dsink_g) {
  // thread index
  uint32_t tid = threadIdx.x + threadIdx.y * blockDim.x;
  uint32_t uid = blockIdx.x * blockDim.x * blockDim.y + tid;
  uint32_t wid = uid / ThreadsPerWarp;

  uint64_t ptr = (uint64_t)array + uid * sizeof(uint64_t); 
  uint64_t ptr1 = 0, ptr0 = 0;

  uint32_t start = 0;
  // start timing
  asm volatile("mov.u32 %0, %%clock;" : "=r"(start)::"memory");

  // initialize the pointers with the start address
  ptr1 = *(uint64_t*)ptr;

  // pointer-chasing IterCount times
  for (uint32_t i = 0; i < IterCount - 1; i++) {
    ptr0 = *(uint64_t*)ptr1;
    ptr1 = ptr0; // swap the register for the next load
  }

  __syncwarp();  // avoid memory reordering by compiler

  uint32_t stop = 0;
  // stop timing
  asm volatile("mov.u32 %0, %%clock;" : "=r"(stop)::"memory");

  // write time and data back to memory
  if(uid % ThreadsPerWarp == 0)
  {
    // printf("uid = %d, start = %u, stop = %u\n", uid, start, stop);
    startClk_g[wid] = start;
    stopClk_g[wid] = stop;
    dsink_g[wid] = ptr1;
  }
}

template <int NumWarps>
void measureMemLat (Param_Struct & param) {
  unsigned array_size =  ArraySizeMax; 
  uint64_t *array_g;
  gpuErrchk(cudaMalloc(&array_g, array_size * sizeof(uint64_t)));

  // initPointerArray<<<WarpsEnd/MaxWarpPerBlock, ThreadsPerWarp * MaxWarpPerBlock>>>(array_g);
  // gpuErrchk(cudaPeekAtLastError());

  // initialize pointer-chasing array by CPU to avoid messing up nsight-compute counters
  uint64_t * array = (uint64_t *)malloc(array_size * sizeof(uint64_t));
  for (uint32_t i = 0; i < (array_size - ThreadsMax); i += 1)
    array[i] = (uint64_t)array_g + (i + ThreadsMax) * sizeof(uint64_t);

  // initialize the tail to reference to the head of the array
  for (uint32_t i = (array_size - ThreadsMax); i < array_size; i += 1)
    array[i] = (uint64_t)array_g + (i - (array_size - ThreadsMax)) * sizeof(uint64_t);
  gpuErrchk(cudaMemcpy(array_g, array, array_size * sizeof(uint64_t),
                       cudaMemcpyHostToDevice));
    
  // kernel launch
  dim3 grid(NumWarps > MaxWarpPerBlock ? NumWarps / MaxWarpPerBlock : 1);
  dim3 block(ThreadsPerWarp, NumWarps > MaxWarpPerBlock ? MaxWarpPerBlock : NumWarps);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  l2_lat_roofline<<<grid, block>>>(array_g, param.startClk_g, param.stopClk_g, param.dsink_g);

  gpuErrchk(cudaPeekAtLastError());
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);
  
  param.memcpyd2h();

  float lat = (float)(param.getDuration()) / (float)(IterCount);
  float bw = (float)(IterCount * NumWarps * ThreadsPerWarp * sizeof(uint64_t)) / (float)(milliseconds * 1e6);
  int outstanding_bytes = NumWarps * ThreadsPerWarp * sizeof(uint64_t);
  printf("%d,%d,%f,%f\n", grid.x, outstanding_bytes, lat, bw);
  gpuErrchk(cudaFree(array_g));
  free(array);
}

template <int NumWarps>
struct MemLatFunction {
  static void call(Param_Struct &param) {
    measureMemLat<NumWarps>(param);
  }
};


template <int WarpsStart, int WarpsEnd>
struct GenerateMemLat {
  static auto generate() {
    if constexpr (WarpsStart < WarpsEnd) {
          return std::tuple_cat(
              std::tuple<void (*)(Param_Struct &)>{
                &MemLatFunction<WarpsStart>::call},
              GenerateMemLat<WarpsStart * 2, WarpsEnd>::generate());
    } else {
      return std::tuple<>();
    }
  }
};

template <typename... Functions, std::size_t... Is>
void callAllFunctionsImpl(const std::tuple<Functions...> &functionList,
                          Param_Struct &param,
                          std::index_sequence<Is...>) {
  ((std::get<Is>(functionList))(param), ...);
}

template <typename... Functions>
void callAllFunctions(const std::tuple<Functions...> &functionList,
                      Param_Struct &param) {
  callAllFunctionsImpl(functionList, param,
                       std::index_sequence_for<Functions...>{});
}

int main() {

  initializeDeviceProp(0);
  Param_Struct param;
  auto functionList = GenerateMemLat<WarpsStart, WarpsEnd>::generate();
  printf("Blocks,OutstandingRequests(B),Latency(cycle),Bandwidth(GB/s)\n");
  callAllFunctions(functionList, param);

  return 0;
}
