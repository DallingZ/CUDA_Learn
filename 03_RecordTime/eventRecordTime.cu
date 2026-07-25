/**********************
核函数计时
**********************/

#include <stdio.h>
#include "../tools/common.cuh"

#define NUM_REPEATS 10

__device__ float add(float a, float b)
{
    return a + b;
}

__global__ void addFromGPU(float *A, float *B, float *C, const int N)
{
   const int bid = blockIdx.x;
   const int tid = threadIdx.x;
   const int id = tid + bid * blockDim.x;

   if(id >= N) return;
   C[id] = add(A[id], B[id]);
}

void initialData(float *addr, int elemCount)
{
    for(int i = 0; i < elemCount; i++)
    {
        addr[i] = (float)(rand() & 0xFF) / 10.0f;
    }
    return;
}


int main(void)
{
    // 1、设置GPU设备
    setGPU();

    // 2、 分配主机内存和设备内存，并初始化
    int iElemCount = 512;                            // 设置元素数量
    size_t stByteCount = iElemCount * sizeof(float); // 字节数

    //（1）分配主机内存，并初始化
    float *fpHost_A, *fpHost_B, *fpHost_C;
    fpHost_A = (float *)malloc(stByteCount);
    fpHost_B = (float *)malloc(stByteCount);
    fpHost_C = (float *)malloc(stByteCount);
    if(fpHost_A != NULL && fpHost_B != NULL && fpHost_C != NULL)
    {
        memset(fpHost_A, 0, stByteCount); // 主机内存初始化为0
        memset(fpHost_B, 0, stByteCount);
        memset(fpHost_C, 0, stByteCount);
    }
    else
    {
       printf("Failed to allocate host memory.\n");
       exit(-1);
    }

    //（2）分配设备内存，并初始化
    float *fpDev_A, *fpDev_B, *fpDev_C;
    ErrorCheck(cudaMalloc((void **)&fpDev_A, stByteCount), __FILE__, __LINE__);   //该函数要求传入的指针是双指针，所以要加上&符号
    ErrorCheck(cudaMalloc((void **)&fpDev_B, stByteCount), __FILE__, __LINE__);
    ErrorCheck(cudaMalloc((void **)&fpDev_C, stByteCount), __FILE__, __LINE__);
    if(fpDev_A != NULL && fpDev_B != NULL && fpDev_C != NULL)
    {
        ErrorCheck(cudaMemset(fpDev_A, 0, stByteCount), __FILE__, __LINE__); // 设备内存初始化为0
        ErrorCheck(cudaMemset(fpDev_B, 0, stByteCount), __FILE__, __LINE__);
        ErrorCheck(cudaMemset(fpDev_C, 0, stByteCount), __FILE__, __LINE__);
    }
    else
    {
        printf("Failed to allocate device memory.\n");
        free(fpHost_A);
        free(fpHost_B);
        free(fpHost_C);
        exit(-1);
    }

    // 3、初始化主机数据
    srand(666); // 设置随机数种子
    initialData(fpHost_A, iElemCount);
    initialData(fpHost_B, iElemCount);

    // 4、将主机数据拷贝到设备
    ErrorCheck(cudaMemcpy(fpDev_A, fpHost_A, stByteCount, cudaMemcpyHostToDevice), __FILE__, __LINE__); // 数据从主机复制到设备
    ErrorCheck(cudaMemcpy(fpDev_B, fpHost_B, stByteCount, cudaMemcpyHostToDevice), __FILE__, __LINE__);
    ErrorCheck(cudaMemcpy(fpDev_C, fpHost_C, stByteCount, cudaMemcpyHostToDevice), __FILE__, __LINE__);

    // 5、调用核函数在设备中进行计算
    dim3 block(32);
    dim3 grid(iElemCount / 32);

    float t_sum = 0;
    for(int repeat = 0; repeat < NUM_REPEATS; repeat++)
    {
        cudaEvent_t start, stop;
        ErrorCheck(cudaEventCreate(&start), __FILE__, __LINE__);
        ErrorCheck(cudaEventCreate(&stop), __FILE__, __LINE__);
        ErrorCheck(cudaEventRecord(start, 0), __FILE__, __LINE__);
        // cudaEventQuery(start);  // 不能加错误检测函数

        addFromGPU<<<grid, block>>>(fpDev_A, fpDev_B, fpDev_C, iElemCount);
        
        ErrorCheck(cudaEventRecord(stop, 0), __FILE__, __LINE__);
        ErrorCheck(cudaEventSynchronize(stop), __FILE__, __LINE__);
        float elapsedTime;
        ErrorCheck(cudaEventElapsedTime(&elapsedTime, start, stop), __FILE__, __LINE__);

        if(repeat > 0)
        {
            t_sum += elapsedTime;
        }

        ErrorCheck(cudaEventDestroy(start), __FILE__, __LINE__);
        ErrorCheck(cudaEventDestroy(stop), __FILE__, __LINE__);
    }
   
    const float t_ave = t_sum / (NUM_REPEATS - 1);
    printf("Time = %g ms.\n", t_ave);

    // 6、将设备计算结果拷贝到主机
    ErrorCheck(cudaMemcpy(fpHost_C, fpDev_C, stByteCount, cudaMemcpyDeviceToHost), __FILE__, __LINE__);

    // 7、释放设备内存和主机内存
    free(fpHost_A);
    free(fpHost_B);
    free(fpHost_C);
    ErrorCheck(cudaFree(fpDev_A), __FILE__, __LINE__);
    ErrorCheck(cudaFree(fpDev_B), __FILE__, __LINE__);
    ErrorCheck(cudaFree(fpDev_C), __FILE__, __LINE__);

    ErrorCheck(cudaDeviceReset(), __FILE__, __LINE__); // 重置设备，释放资源
    return 0;

}