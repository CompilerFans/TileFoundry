#include <cuda_runtime.h>
#include <stdio.h>

#include "cudaDeviceQuery.h"

int main() {
    print_gpu_info(0);
    initializeDeviceProp(0);
	printf("%20s: %d\n", "NumSM", gDeviceParams.NumSM);
	printf("%20s: %d\n", "WarpSize", gDeviceParams.WarpSize);
	printf("%20s: %d\n", "MaxThreadsPerSM", gDeviceParams.MaxThreadsPerSM);
	printf("%20s: %d\n", "MaxSharedMem", gDeviceParams.MaxSharedMem);
	printf("%20s: %d\n", "MaxWarpsPerSM", gDeviceParams.MaxWarpsPerSM);
	printf("%20s: %d\n", "MaxRegPerSM", gDeviceParams.MaxRegPerSM);

	printf("%20s: %d\n", "MaxThreadsPerBlock", gDeviceParams.MaxThreadsPerBlock);
	printf("%20s: %d\n", "MaxSharedPerBlock", gDeviceParams.MaxSharedPerBlock);

	printf("%20s: %d\n", "MaxRegPerBlock", gDeviceParams.MaxRegPerBlock);
	printf("%20s: %d\n", "CoreFrequency", gDeviceParams.CoreFrequency);
	printf("%20s: %lu\n", "L2Capacity", gDeviceParams.L2Capacity);

	printf("%20s: %lu\n", "MemCapacity", gDeviceParams.MemCapacity);
	printf("%20s: %d\n", "MemFrequency", gDeviceParams.MemFrequency);
	printf("%20s: %d\n", "MemBitWidth", gDeviceParams.MemBitWidth);
	printf("%20s: %d\n", "AsyncEngineCount", gDeviceParams.AsyncEngineCount);
    return 0;
}