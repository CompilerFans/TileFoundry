#include <assert.h>
#include <stdlib.h>

// CUDA runtime
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "helper.h"


// CUDA and CUBLAS functions

void SGEMM_GPU_REF(cublasHandle_t handle, int m, int n, int k, float *d_A, float *d_B, float *d_C) {

  const float alpha = 1.0f;
  const float beta = 0.0f;
  // checkGPUErrors(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_T,
  //                     m, n, k,
  //                     &alpha,
  //                     d_A, CUDA_R_32F, k,
  //                     d_B, CUDA_R_32F, n,
  //                     &beta,
  //                     d_C, CUDA_R_32F, n,   // this leads to col-major C
  //                     CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  checkGPUErrors(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 
                        n, m, k,
                        &alpha,
                        d_B, CUDA_R_32F, n,
                        d_A, CUDA_R_32F, m,
                        &beta,
                        d_C, CUDA_R_32F, n,
                        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  /* cuBLAS assumes column-major order. To work with row-major matrices in cuBLAS, 
  you should transpose the matrices while performing the operation. This means if 
  you want to compute C = A * B (where C, A, and B are all row-major), you should 
  actually compute C^T = B^T * A^T in cuBLAS.
  Since C^T is the transpose of the desired matrix C, and since cuBLAS will naturally 
  output in column-major order, the result will be in the correct row-major order 
  without needing to transpose it back.*/
}
