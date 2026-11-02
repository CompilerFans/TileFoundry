// Project adapted from https://developer.nvidia.com/blog/even-easier-introduction-cuda/
// 1. 加入Driver runtime报错，gpu上执行时间测量。增加block数
#include <iostream>
#include <math.h>
#include <chrono>  

// This will output the proper CUDA error strings in the event
// that a CUDA host call returns an error
#define checkGPUErrors(val) __check((val), #val, __FILE__, __LINE__)

void __check(cudaError_t result, char const *const func, const char *const file,
           int const line) {
  if (result) {
    fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\" \n", file, line,
            static_cast<unsigned int>(result), cudaGetErrorName(result), func);
    exit(EXIT_FAILURE);
  }
}

// 正式开始
// GPU kernel to add the elements of two arrays
__global__ void vector_add(int array_size, float *x, float *y, float *z)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x; // 即num_thread * num_block, 256*32
    for (int i = tid; i < array_size ; i = i + stride)
        z[i] = x[i] + y[i];
}


int main(void)
{
    int array_size = 1<<20; // 1 M elements

    float *x, *y, *z;
    checkGPUErrors(cudaMallocHost(&x, array_size*sizeof(float)));
    checkGPUErrors(cudaMallocHost(&y, array_size*sizeof(float)));
    checkGPUErrors(cudaMallocHost(&z, array_size*sizeof(float)));

    // initialize x and y arrays on the host
    for (int i = 0; i < array_size; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

    cudaEvent_t gpu_start, gpu_stop;
    cudaEventCreate(&gpu_start);
    cudaEventCreate(&gpu_stop);

    auto start = std::chrono::high_resolution_clock::now();
    cudaEventRecord(gpu_start);
    // Run kernel on 1M elements on the GPU
    int block_dim = 256;
    int grid_dim = 32;
//    int element_per_thread = array_size / block_dim / grid_dim;
    vector_add<<<grid_dim,block_dim>>>(array_size, x, y, z);
    // 等待GPU上的kernel执行完毕
    cudaEventRecord(gpu_stop);
    cudaDeviceSynchronize();
    
 //   cudaEventSynchronize(gpu_stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, gpu_start, gpu_stop);

    auto stop = std::chrono::high_resolution_clock::now();
    // Get duration. Substart timepoints to get duration. To cast it to proper unit use duration cast method
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
    printf("Execution time measured on CPU: %ld us.\n", duration.count());
    printf("Execution time measured on GPU: %f us.\n", milliseconds*1000);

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
    checkGPUErrors(cudaFreeHost(x));
    checkGPUErrors(cudaFreeHost(y));
    checkGPUErrors(cudaFreeHost(z));

    return 0;
}