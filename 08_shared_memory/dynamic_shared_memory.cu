/*  动态共享内存放在核函数外，用extern __shared__修饰，
不能用指针，核函数多一个参数指定动态共享内存大小  */
#include <cuda_runtime.h>
#include <iostream>
#include "common.cuh"

// 要用extern， 必须用p[]
extern __shared__ float s_array[];

__global__ void kernel_1(float* d_A, const int N)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = bid * blockDim.x + tid;

    if (n < N)
    {
        s_array[tid] = d_A[n];
    }
    __syncthreads();

    if(tid == 0)
    {
        for(int i = 0; i < 32; i++)
        {
            printf("kernel_1:%f, blockIdx:%d\n", s_array[i], bid);
        }
    }
}

int main(int argc, char **argv)
{
    int devID = 0;
    cudaDeviceProp deviceProps;
    CUDA_CHECK(cudaGetDeviceProperties(&deviceProps, devID));
    std::cout << "运行GPU设备:" << deviceProps.name << std::endl;

    int nElems = 64;
    int nbytes = nElems * sizeof(float);

    float* h_A = nullptr;
    h_A = (float*)malloc(nbytes);
    for(int i = 0; i < nElems; i++)
    {
        h_A[i] = (float)i;
    }

    float* d_A = nullptr;
    CUDA_CHECK(cudaMalloc((float**)&d_A, nbytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));

    dim3 block(32);
    dim3 grid(2);

    //多一个参数，指定动态共享内存大小
    kernel_1<<<grid, block, 32>>>(d_A, nElems);

    CUDA_CHECK(cudaFree(d_A));
    free(h_A);
    CUDA_CHECK(cudaDeviceReset());
    return 0;
}