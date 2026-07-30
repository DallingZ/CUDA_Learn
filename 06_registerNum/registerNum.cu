/****************
 * File: registerNum.cu
 
 nvcc --resource-usage registerNum.cu -o registerNum
 ****************/

#include <stdio.h>
#include "../tools/common.cuh"

__global__ void addMatrix(int *A, int *B, int *C, int N)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < N && iy < N)
    {
        int idx = iy * N + ix;
        C[idx] = A[idx] + B[idx];
    }
}

int main(void)
{
    // 1、设置GPU设备
    setGPU();

    // 2、 分配主机内存和设备内存，并初始化
    int nx = 16;
    int ny = 8;
    int nxy = nx * ny;
    size_t stByteCount = nxy * sizeof(int); // 字节数
    
    //（1）分配主机内存，并初始化
    int *ipHost_A, *ipHost_B, *ipHost_C;
    ipHost_A = (int *)malloc(stByteCount);
    ipHost_B = (int *)malloc(stByteCount);
    ipHost_C = (int *)malloc(stByteCount);
    if(ipHost_A != NULL && ipHost_B != NULL && ipHost_C != NULL)
    {
        for(int i = 0; i < nxy; i++)
        {
            ipHost_A[i] = i;
            ipHost_B[i] = i + 1;
        }
        memset(ipHost_C, 0, stByteCount); // 主机内存初始化为0
    }
    else
    {
       printf("Failed to allocate host memory.\n");
       exit(-1);
    }

    //（2）分配设备内存，并初始化
    int *ipDevice_A, *ipDevice_B, *ipDevice_C;
    ErrorCheck(cudaMalloc((void **)&ipDevice_A, stByteCount), __FILE__, __LINE__);   //该函数要求传入的指针是双指针，所以要加上&符号
    ErrorCheck(cudaMalloc((void **)&ipDevice_B, stByteCount), __FILE__, __LINE__);
    ErrorCheck(cudaMalloc((void **)&ipDevice_C, stByteCount), __FILE__, __LINE__);
    if(ipDevice_A != NULL && ipDevice_B != NULL && ipDevice_C != NULL)
    {
        ErrorCheck(cudaMemset(ipDevice_A, 0, stByteCount), __FILE__, __LINE__); // 设备内存初始化为0
        ErrorCheck(cudaMemset(ipDevice_B, 0, stByteCount), __FILE__, __LINE__);
        ErrorCheck(cudaMemset(ipDevice_C, 0, stByteCount), __FILE__, __LINE__);
    }
    else
    {
        printf("Failed to allocate device memory.\n");
        free(ipHost_A);
        free(ipHost_B);
        free(ipHost_C);
        exit(-1);
    }

    // calculate on GPU
    dim3 block(4,4);
    dim3 grid((nx + block.x -1)/block.x, (ny + block.y -1)/block.y);
    printf("Thread config:grid<%d,%d>, block<%d,%d>\n", grid.x, grid.y, block.x, block.y);

    ErrorCheck(cudaMemcpy(ipDevice_A, ipHost_A, stByteCount, cudaMemcpyHostToDevice), __FILE__, __LINE__);
    ErrorCheck(cudaMemcpy(ipDevice_B, ipHost_B, stByteCount, cudaMemcpyHostToDevice), __FILE__, __LINE__);
    
    addMatrix<<<grid, block>>>(ipDevice_A, ipDevice_B, ipDevice_C, nx);

    ErrorCheck(cudaMemcpy(ipHost_C, ipDevice_C, stByteCount, cudaMemcpyDeviceToHost), __FILE__, __LINE__);
    for(int i = 0; i < 10; i++)
    {
        printf("id=%d, matrix_A:%d, matrix_B:%d, matrix_C:%d\n", i, ipHost_A[i], ipHost_B[i], ipHost_C[i]);
    }
    
    free(ipHost_A);
    free(ipHost_B);
    free(ipHost_C);
    ErrorCheck(cudaFree(ipDevice_A), __FILE__, __LINE__);
    ErrorCheck(cudaFree(ipDevice_B), __FILE__, __LINE__);
    ErrorCheck(cudaFree(ipDevice_C), __FILE__, __LINE__);

    cudaDeviceReset(); // 重置设备，释放资源
    return 0;

}