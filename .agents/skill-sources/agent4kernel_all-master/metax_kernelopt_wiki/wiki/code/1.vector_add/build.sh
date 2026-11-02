# Show what happens during compilation using shell
# Commands can be copied and executed individually
# It is recommended to use cmake build in the future

VENDOR=METAX
# VENDOR=NVIDIA

mkdir -p build
g++ -o build/0_cpu_vector_add.exe 0_cpu_vector_add.cpp
g++ --std=c++11 -o build/1_cpu_vector_add.exe 1_cpu_vector_add.cpp

if [ "$VENDOR" == "NVIDIA" ];then 
# -arch specifies the target GPU instruction set architecture
# sm_86 corresponds to Turing architecture A10/A30/RTX30xx
# sm_80 corresponds to Ampere architecture
# For detailed list, see https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/
nvcc -arch=sm_80 -o build/0_gpu_vector_add.exe 0_gpu_vector_add.cu
nvcc -arch=sm_80 -o build/1_gpu_vector_add.exe 1_gpu_vector_add.cu
nvcc -arch=sm_80 -o build/2_gpu_vector_add.exe 2_gpu_vector_add.cu
nvcc -arch=sm_80 -o build/3_gpu_warmup.exe 3_gpu_warmup.cu

elif [ "$VENDOR" == "METAX" ];then 
cucc -o build/0_gpu_vector_add.exe 0_gpu_vector_add.cu
cucc -o build/1_gpu_vector_add.exe 1_gpu_vector_add.cu
cucc -o build/2_gpu_vector_add.exe 2_gpu_vector_add.cu
cucc -o build/3_gpu_warmup.exe 3_gpu_warmup.cu
fi