#include <cstdio>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <cub/device/device_reduce.cuh>

__global__ void transformKernel(float *data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] += 1.0f;
    }
}

int main() {
    const int n = 256;

    thrust::device_vector<float> data(n);
    thrust::fill(data.begin(), data.end(), 2.0f);

    float *raw = thrust::raw_pointer_cast(data.data());
    printf("Launching kernel: transformKernel\n");
    transformKernel<<<4, 64>>>(raw, n);
    cudaDeviceSynchronize();
    printf("Kernel complete: transformKernel\n");

    float *d_sum = nullptr;
    void *d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    cudaMalloc(&d_sum, sizeof(float));
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, raw, d_sum, n);
    cudaMalloc(&d_temp_storage, temp_storage_bytes);
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, raw, d_sum, n);
    cudaDeviceSynchronize();

    float h_sum = 0.0f;
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    printf("thrust/cub sum=%0.1f\n", h_sum);

    cudaFree(d_temp_storage);
    cudaFree(d_sum);

    return (h_sum > 0.0f) ? 0 : 1;
}
