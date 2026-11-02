// Project adapted from https://developer.nvidia.com/blog/even-easier-introduction-cuda/

#include <iostream>
#include <math.h>
#include <chrono>

// GPU kernel to add the elements of two arrays
__global__ void vector_add(int n, float *x, float *y, float *z)
{
    for (int i = 0; i < n; i++)
        z[i] = x[i] + y[i];
}

int main(void)
{
    int array_size = 1<<20; // 1 M elements
    float *x, *y, *z;
    cudaMallocHost(&x, array_size*sizeof(float));
    cudaMallocHost(&y, array_size*sizeof(float));
    cudaMallocHost(&z, array_size*sizeof(float));

    // initialize x and y arrays on the host
    for (int i = 0; i < array_size; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }
    auto start = std::chrono::high_resolution_clock::now();
    // Run kernel on 1M elements on the GPU
    vector_add<<<1,1>>>(array_size, x, y, z);
    // 等待GPU上的kernel执行完毕
    cudaDeviceSynchronize();
    auto stop = std::chrono::high_resolution_clock::now();
    //  stop - start得到执行时间
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
    printf("Execution time: %ld us.\n", duration.count());
    // TODO: 如果去掉上面的cudaDeviceSynchronize()会发生什么？
    // TODO: 调换end和cudaDeviceSynchronize()会发生什么？

    //检验是否所有的结果都是3.0f。
    std::cout << "z[0]: " << z[0] << std::endl;
    float maxError = 0.0f;
    for (int i = 0; i < array_size; i++)
        maxError = fmax(maxError, fabs(z[i]-3.0f));
    if(maxError < 1e-6)
        std::cout << "PASS: Max error: " << maxError << std::endl;
    else
        std::cout << "FAIL: Max error: " << maxError << std::endl;

    // Free memory
    cudaFreeHost(x);
    cudaFreeHost(y);
    cudaFreeHost(z);

    return 0;
}