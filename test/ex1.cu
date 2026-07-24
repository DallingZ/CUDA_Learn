#include <stdio.h>

__global__ void kernel() {
    printf("Hello from GPU!\n");
}

int main() {
    kernel<<<2, 4>>>();
    cudaDeviceSynchronize(); //同步等待GPU完成任务
    return 0;
}