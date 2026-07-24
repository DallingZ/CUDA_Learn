#pragma once
#include <stdlib.h>
#include <stdio.h>

void setGPU()
{
    // 检测计算机GPU数量
    int iDeviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&iDeviceCount);

    if(error != cudaSuccess || iDeviceCount == 0)
    {
        printf("No CUDA campatible GPU found.\n");
        exit(-1);
    }
    else
    {
        printf("The count of GPU is %d\n", iDeviceCount);
    }

    // 设置执行
    int iDevice = 0;
    error = cudaSetDevice(iDevice);
    if(error != cudaSuccess)
    {
        printf("failed to set GPU 0 for computing.\n");
        exit(-1);
    }
    else
    {
        printf("Set GPU 0 for computing.\n");
    }
}