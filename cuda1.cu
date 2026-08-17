#include <stdio.h>
#include <cuda_runtime.h>

__device__ int counter = 0;

__device__ void globalBarrier()
{
    if (threadIdx.x == 0)
        atomicAdd(&counter, 1);

    __syncthreads();

    if (threadIdx.x == 0) {
        while (counter < gridDim.x);
    }

    __syncthreads();
}

__global__ void testKernel()
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    printf("Before barrier: thread %d\n", tid);

    globalBarrier();

    printf("After barrier: thread %d\n", tid);
}

int main()
{
    testKernel<<<4, 8>>>();
    cudaDeviceSynchronize();

    return 0;
}
