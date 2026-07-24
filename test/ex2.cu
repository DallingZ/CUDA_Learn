#include <stdio.h>

__global__ void kernel() {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    const int id = threadIdx.x + blockIdx.x * blockDim.x;
    printf("Hello World from block %d, thread %d, global thread id %d!\n", bid, tid, id);
}

int main() {
    printf("Hello World from CPU!\n");
    kernel<<<2, 4>>>();
    cudaDeviceSynchronize(); //同步等待GPU完成任务

    return 0;
}