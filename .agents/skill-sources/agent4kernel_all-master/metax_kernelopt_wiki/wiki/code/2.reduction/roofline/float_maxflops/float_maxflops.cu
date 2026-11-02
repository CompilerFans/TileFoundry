#include "float_maxflops.h"


void print_gpu_info(int deviceID) {
  cudaDeviceProp deviceProp;
  int devID = 0;
  cudaSetDevice(devID);
  auto error = cudaGetDeviceProperties(&deviceProp, devID);
  if (error != cudaSuccess) {
    printf("cudaGetDeviceProperties returned error code %d, line(%d)\n", error,
           __LINE__);
    exit(EXIT_FAILURE);
  }
  printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n", devID,
         deviceProp.name, deviceProp.major, deviceProp.minor);
}


int main() {
    test_max_flops<float>();
    return 0;
}