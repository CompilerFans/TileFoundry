#include <cuda.h>
#include <stdlib.h>
#include <stdio.h>
#include <vector>
#include "cudaDeviceQuery.h"

// #define DEBUG 1

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))
#define FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])

constexpr bool gAlign = true;

typedef void(*CpyKernel) (uint8_t*, uint8_t*, size_t);

// Shape: (iter_max, gridDim.x, InstPerThread, blockDim.x, 16)
// Index: (iter,     blockIdx.x,           i  ,threadIdx.x, 1 )
template<size_t InstPerThread>
__global__ void cpy_kernel_align16_rwk(uint8_t* dst, uint8_t* src, size_t n)
{
    size_t stride_inst = 16 * blockDim.x;
    size_t stride_block = stride_inst * InstPerThread;
    size_t stride_iter = stride_block * gridDim.x;
    size_t offset = blockIdx.x * stride_block + threadIdx.x * 16;
    size_t iter_max = CEIL_DIV(n, blockDim.x * gridDim.x * InstPerThread * 128 / 8);
    float4 temp[InstPerThread];
    for (size_t iter = 0; iter < iter_max - 1; iter++) {
        #pragma unroll
        for(int i = 0; i < InstPerThread; i++)
        {
            temp[i] = FLOAT4(src[offset + i * stride_inst]);
        }
        #pragma unroll
        for(int i = 0; i < InstPerThread; i++)
        {
            FLOAT4(dst[offset + i * stride_inst]) = temp[i];
        }
        offset += stride_iter;
    }
    // Process tail of data
    while (offset < n) {
        FLOAT4(dst[offset]) = FLOAT4(src[offset]);
        offset += stride_block;
    }
}

float testKernel(CpyKernel kernel, uint8_t* dst, uint8_t* src, size_t n, int num_blocks)
{
#ifdef DEBUG
    cudaMemset(dst, 0xff, n);
#endif
    const int gBlockSize = 8 * gWarpSize;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float time = 0.f;
    // Warmup
    kernel<<<num_blocks, gBlockSize>>>(dst, src, n);
    cudaDeviceSynchronize();
    checkGPULastErrors();
#ifdef DEBUG
    uint8_t* dst_h;
    cudaMallocHost((void**)&dst_h, n);
    cudaMemcpy(dst_h, dst, n, cudaMemcpyDeviceToHost);
    for(int i = 0; i < n; i++)
    {
        if(dst_h[i] != 0xff)
        {
            printf("Error at %d\n", i);
            exit(EXIT_FAILURE);
        }
    }
#endif

    cudaEventRecord(start);
    // size_t num_blocks = (n - 1) / 256 + 1;
    for(int i = 0; i < 20; i++)
    {
        kernel<<<num_blocks, gBlockSize>>>(dst, src, n);
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return time / 20;
}

int main(int argc, char **argv)
{
    initializeDeviceProp(0);
    uint8_t *a_d{nullptr}, *b_d{nullptr};
    size_t num_data{gNumSM * 1024 * 1024 * 10};
#if gAlign
    size_t size_data{(num_data + 512)};
#else
    size_t size_data = num_data;
#endif

    cudaMalloc((void**)&a_d, size_data);
    cudaMalloc((void**)&b_d, size_data);
    cudaMemset(a_d, 0xff, size_data);
    std::vector<int> num_blocks_vec;
    int num_blocks = 1;
    for (; num_blocks < gNumSM; num_blocks <<= 1) {
        num_blocks_vec.push_back(num_blocks);
    }
    if (num_blocks != gNumSM) {
        num_blocks_vec.push_back(kNumSM);
        num_blocks_vec.push_back(kNumSM * 2);
    }
    printf("Inst\\\\Blocks");
    for (int blocks : num_blocks_vec) {
        printf(",%11d" , blocks);
    }
    printf("\n");
#ifndef DEBUG
    {
        constexpr int kInstPerThread = 1;
        std::vector<float> bw_vec;
        for (int blocks : num_blocks_vec) {
            float kernel_time = 0.f;
            kernel_time = testKernel(cpy_kernel_align16_rwk<kInstPerThread>, b_d, a_d, size_data, blocks);
            bw_vec.push_back((float)size_data / kernel_time / 1024 / 1024);
        }
        printf("%11d", kInstPerThread);
        for(float time : bw_vec) {
            printf(",%11f", time);
        }
        printf("\n");
    }
    {
        constexpr int kInstPerThread = 2;
        std::vector<float> bw_vec;
        for (int blocks : num_blocks_vec) {
            float kernel_time = 0.f;
            kernel_time = testKernel(cpy_kernel_align16_rwk<kInstPerThread>, b_d, a_d, size_data, blocks);
            bw_vec.push_back((float)size_data / kernel_time / 1024 / 1024);
        }
        printf("%11d", kInstPerThread);
        for(float time : bw_vec) {
            printf(",%11f", time);
        }
        printf("\n");
    }
    {
        constexpr int kInstPerThread = 4;
        std::vector<float> bw_vec;
        for (int blocks : num_blocks_vec) {
            float kernel_time = 0.f;
            kernel_time = testKernel(cpy_kernel_align16_rwk<kInstPerThread>, b_d, a_d, size_data, blocks);
            bw_vec.push_back((float)size_data / kernel_time / 1024 / 1024);
        }
        printf("%11d", kInstPerThread);
        for(float time : bw_vec) {
            printf(",%11f", time);
        }
        printf("\n");
    }
#endif
    {
        constexpr int kInstPerThread = 8;
        std::vector<float> bw_vec;
        for (int blocks : num_blocks_vec) {
            float kernel_time = 0.f;
            kernel_time = testKernel(cpy_kernel_align16_rwk<kInstPerThread>, b_d, a_d, size_data, blocks);
            bw_vec.push_back((float)size_data / kernel_time / 1024 / 1024);
        }
        printf("%11d", kInstPerThread);
        for(float time : bw_vec) {
            printf(",%11f", time);
        }
        printf("\n");
    }
    {
        constexpr int kInstPerThread = 16;
        std::vector<float> bw_vec;
        for (int blocks : num_blocks_vec) {
            float kernel_time = 0.f;
            kernel_time = testKernel(cpy_kernel_align16_rwk<kInstPerThread>, b_d, a_d, size_data, blocks);
            bw_vec.push_back((float)size_data / kernel_time / 1024 / 1024);
        }
        printf("%11d", kInstPerThread);
        for(float time : bw_vec) {
            printf(",%11f", time);
        }
        printf("\n");
    }
    

    cudaFree(a_d);
    cudaFree(b_d);    
    return 0;
}