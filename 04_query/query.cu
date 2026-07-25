#include <stdio.h>
#include "../tools/common.cuh"

int main(main)
{
    int deviceid = 0;
    ErrorCheck(cudaSetDevice(deviceid), __FILE__, __LINE__);

    cudaDeviceProp prop;
    ErrorCheck(cudaGetDeviceProperties(&prop, deviceid), __FILE__, __LINE__);
    printf("Device id:                  %d\n", 
        deviceid);
    printf("Device name:                %s\n", 
        prop.name);
    printf("compute capability:          %d.%d\n", 
        prop.major, prop.minor);
    printf("Amount of global memory:     %d\n", 
        prop.totalGlobalMem);
    printf("Amount of constant memory:   %d\n", 
        prop.totalConstMem);
    printf("Maximum gird size:             %d x %d x %d\n", 
        prop.maxGridSize[0], 
        prop.maxGridSize[1], 
        prop.maxGridSize[2]);
    printf("Maximum block size:            %d x %d x %d\n", 
        prop.maxThreadsDim[0],
        prop.maxThreadsDim[1],
        prop.maxThreadsDim[2]);
    printf("Number of SMs:                 %d\n", 
        prop.multiProcessorCount);

    printf("Device memory:              %lu MB\n", 
        prop.totalGlobalMem / (1024 * 1024));

}