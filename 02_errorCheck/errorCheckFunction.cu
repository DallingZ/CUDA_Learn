/***********************************************
用于检查函数错误的例子
***********************************************/

#include <stdio.h>
#include "../tools/common.cuh"

int main(void)
{
    // 1、分配主机内存并初始化
    float *fpHost_A;
    fpHost_A = (float *)malloc(4);
    memset(fpHost_A, 0, 4); // 主机内存初始化为0

    float *fpDev_A;
    cudaError_t err = ErrorCheck(cudaMalloc((void **)&fpDev_A, 4), __FILE__, __LINE__); // 设备内存分配

    // 2、数据从主机复制到设备
    ErrorCheck(cudaMemcpy(fpDev_A, fpHost_A, 4, cudaMemcpyDeviceToHost), __FILE__, __LINE__); // 数据从主机复制到设备

    // 3、释放设备内存
    free(fpHost_A);
    ErrorCheck(cudaFree(fpDev_A), __FILE__, __LINE__); // 释放

    ErrorCheck(cudaDeviceReset(), __FILE__, __LINE__); // 重置设备
    return 0;
}