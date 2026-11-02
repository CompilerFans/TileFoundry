#include <cuda.h>
#include <stdio.h>

// 核函数，执行空操作
__global__ void nullKernel() {}

// 带有可变工作负载的核函数
__global__ void workKernel(int workUnits) {
    for (int i = 0; i < workUnits; i++) {
        asm volatile("nanosleep.u32 1000;"); // sleep for 1us
    }
}

int main() {

    
    int blockSize = 256;
    int numBlocksArr[] = {1, 4, 16, 64, 256};

    // 计时器
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);

    // Warmup for nullKernel
    for(int i = 0; i < 10; i++) {
        nullKernel<<<1, 1>>>();
    }
    cudaDeviceSynchronize();

    // 测量空核的启动开销 - 重复10次
    float nullKernelTime = 0;
    float nullKernelTimes[10];
    for(int rep = 0; rep < 10; rep++) {
        cudaEventRecord(start);
        nullKernel<<<1, 1>>>();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float time;
        cudaEventElapsedTime(&time, start, stop);
        nullKernelTimes[rep] = time;
        nullKernelTime += time;
    }
    nullKernelTime /= 10; // 计算平均值
    // 计算标准差
    {
        float variance = 0;
        for(int i = 0; i < 10; i++) {
            variance += (nullKernelTimes[i] - nullKernelTime) * (nullKernelTimes[i] - nullKernelTime);
        }
        variance /= 10;
        float stddev = sqrt(variance);
        printf("NullKernel Measured. Avg: %f ms, Std: %f ms\n", nullKernelTime, stddev);
    }
    
    printf("numBlocks,workUnit,avgOverhead\n");

    for (int numBlocks : numBlocksArr) {


        // 测量不同核大小的启动开销
        for (int workUnits = 1; workUnits <= 10000; workUnits *= 10) {
            // Warmup for workKernel
            for(int i = 0; i < 10; i++) {
                workKernel<<<numBlocks, blockSize, 0, stream1>>>(workUnits);
            }
            cudaDeviceSynchronize();

            // 重复10次测量
            cudaEventRecord(start, stream1);
            for(int rep = 0; rep < 10; rep++) {
                workKernel<<<numBlocks, blockSize, 0, stream1>>>(workUnits);
                // cudaStreamSynchronize(stream1);
            }
            cudaEventRecord(stop, stream1);
            cudaEventSynchronize(stop);
            float kernelTime;
            cudaEventElapsedTime(&kernelTime, start, stop);
            kernelTime /= 10; // 计算平均值
            float overhead = kernelTime - workUnits / 1000;

            printf("%d,%d,%f\n", numBlocks, workUnits, overhead);
        }
    }

    // 清理
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}