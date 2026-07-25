#pragma once
#include <stdlib.h>
#include <stdio.h>

// 不能捕捉调用核函数的相关错误
// 必须在调用核函数之后调用cudaGetLastError()来捕捉错误
// ErrorCheck(cudaGetLastError(), __FILE__, __LINE__); // 捕捉调用核函数的相关错误
// ErrorCheck(cudaDeviceSynchronize(), __FILE__, __LINE__); // 捕捉调用核函数的相关错误
cudaError_t ErrorCheck(cudaError_t err_code, const char *filename, int linenumber)
{
    if(err_code != cudaSuccess)
    {
        printf("CUDA error:\r\ncode=%d, name=%s, description=%s\r\nfile=%s, line=%d\n",
                err_code, cudaGetErrorName(err_code), cudaGetErrorString(err_code), filename, linenumber);
        exit(-1);
    }
    return err_code;
}

void setGPU()
{
    // 检测计算机GPU数量
    int iDeviceCount = 0;
    cudaError_t error = ErrorCheck(cudaGetDeviceCount(&iDeviceCount), __FILE__, __LINE__);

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