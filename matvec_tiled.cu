#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

#define TILE_SIZE 256
#define MAX_N 4096

__global__ void matVecMulTiled(const float *A, const float *x, float *y, int n) {
    __shared__ float x_tile[TILE_SIZE];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (row < n) {
        for (int m = 0; m < n; m += TILE_SIZE) {
            int col = m + threadIdx.x;
            if (col < n) x_tile[threadIdx.x] = x[col];
            __syncthreads();
            int tile_size = min(TILE_SIZE, n - m);
            for (int j = 0; j < tile_size; j++)
                sum += A[row * n + (m + j)] * x_tile[j];
            __syncthreads();
        }
        y[row] = sum;
    }
}

int main() {
    FILE *fin = fopen("input_multiple.txt", "r");
    FILE *fout = fopen("output_gpu.txt", "w");
    if (!fin) { printf("Error: input.txt not found\n"); return 1; }
    if (!fout) { printf("Error: Cannot open output_gpu.txt\n"); return 1; }

    int n;
    fscanf(fin, "%d", &n);
    float *h_A = (float*)malloc(n * n * sizeof(float));
    float *h_x = (float*)malloc(n * sizeof(float));
    float *h_y = (float*)malloc(n * sizeof(float));

    for (int i = 0; i < n * n; i++) fscanf(fin, "%f", &h_A[i]);
    for (int i = 0; i < n; i++) fscanf(fin, "%f", &h_x[i]);
    fclose(fin);

    float *d_A, *d_x, *d_y;
    cudaMalloc(&d_A, n * n * sizeof(float));
    cudaMalloc(&d_x, n * sizeof(float));
    cudaMalloc(&d_y, n * sizeof(float));

    cudaMemcpy(d_A, h_A, n * n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, n * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int threads = TILE_SIZE;
    int blocks = (n + threads - 1) / threads;
    matVecMulTiled<<<blocks, threads>>>(d_A, d_x, d_y, n);
    cudaDeviceSynchronize();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float gpuTime;
    cudaEventElapsedTime(&gpuTime, start, stop);

    cudaMemcpy(h_y, d_y, n * sizeof(float), cudaMemcpyDeviceToHost);

    fprintf(fout, "Matrix size: %d x %d\n\n", n, n);
    fprintf(fout, "GPU Result (Matrix Form n x 1):\n");
    for (int i = 0; i < n; i++) fprintf(fout, "%.2f\n", h_y[i]);
    fprintf(fout, "\nGPU Execution Time: %.3f ms\n", gpuTime);
    fclose(fout);

    printf("GPU execution complete. Results -> output_gpu.txt\n");
    printf("GPU Execution Time: %.3f ms\n", gpuTime);

    free(h_A); free(h_x); free(h_y);
    cudaFree(d_A); cudaFree(d_x); cudaFree(d_y);
    return 0;
}

