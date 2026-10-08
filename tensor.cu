#include <mma.h>
#include <cstdio>
#include <cuda.h>
#include <cuda_fp16.h>
using namespace nvcuda::wmma;

__global__ void init(half *A, half *B){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    A[tid] = tid;
    B[tid] = tid;
}

__global__ void matmul(half*A,half*B,float*C){
	fragment<matrix_a,16,16,16,half,row_major>a;
	fragment<matrix_b,16,16,16,half,row_major>b;
	fragment<accumulator,16,16,16,float> c;

	fill_fragment(c,0.0f);
	int warpid = threadIdx.x/32;
	int tileX=warpid/4;
	int tileY=warpid%4;
	int c_addr= tileX*16*64+tileY*16;
	for(int i=0;i<4;i++){
		//int c_addr= tileX*16*64+tileY*16;
		int a_addr= tileX*16*64+i*16;
		int b_addr= i*16*64+tileY*16;
		load_matrix_sync(a,A+a_addr,64);
		load_matrix_sync(b,B+b_addr,64);
		mma_sync(c,a,b,c);

	}
	store_matrix_sync(C+c_addr,c,64,mem_row_major);

}

int main() {
    const int ELEMENTS = 64 * 64;

    half *A, *B;
    float *C;
    half *hA, *hB;
    float *hC;

    cudaMalloc(&A, ELEMENTS * sizeof(half));
    cudaMalloc(&B, ELEMENTS * sizeof(half));
    cudaMalloc(&C, ELEMENTS * sizeof(float));

    hA = (half*)malloc(ELEMENTS * sizeof(half));
    hB = (half*)malloc(ELEMENTS * sizeof(half));
    hC = (float*)malloc(ELEMENTS * sizeof(float));

    init<<<1, ELEMENTS>>>(A, B);
    cudaDeviceSynchronize();

    matmul<<<1, 512>>>(A, B, C);
    cudaDeviceSynchronize();

    cudaMemcpy(hA, A, ELEMENTS * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(hB, B, ELEMENTS * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(hC, C, ELEMENTS * sizeof(float), cudaMemcpyDeviceToHost);

    int errors = 0;

    for (int i = 0; i < SIZE; i++) {
        for (int j = 0; j < SIZE; j++) {

            float expected = 0;

            for (int k = 0; k < SIZE; k++) {
                expected += __half2float(hA[i * SIZE + k]) *
                            __half2float(hB[k * SIZE + j]);
            }

            if (hC[i * SIZE + j] != expected) {
                errors++;
                if (errors < 10)
                    printf("Error at [%d][%d]: GPU=%f CPU=%f\n",
                           i, j, hC[i * SIZE + j], expected);
            }
        }
    }

    if (errors == 0)
        printf("Correct!\n");
    else
        printf("Errors: %d\n", errors);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    free(hA);
    free(hB);
    free(hC);

    return 0;
}
