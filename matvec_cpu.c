#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void matVecMulCPU(float *A, float *x, float *y, int n) {
    for (int i = 0; i < n; i++) {
        float sum = 0.0f;
        for (int j = 0; j < n; j++)
            sum += A[i * n + j] * x[j];
        y[i] = sum;
    }
}

int main() {
    FILE *fin = fopen("input_multiple.txt", "r");
    FILE *fout = fopen("output_cpu.txt", "w");
    if (!fin) { printf("Error: input.txt not found\n"); return 1; }
    if (!fout) { printf("Error: Cannot open output_cpu.txt\n"); return 1; }

    int n;
    fscanf(fin, "%d", &n);
    float *A = (float*)malloc(n * n * sizeof(float));
    float *x = (float*)malloc(n * sizeof(float));
    float *y = (float*)malloc(n * sizeof(float));

    for (int i = 0; i < n * n; i++) fscanf(fin, "%f", &A[i]);
    for (int i = 0; i < n; i++) fscanf(fin, "%f", &x[i]);
    fclose(fin);

    clock_t start = clock();
    matVecMulCPU(A, x, y, n);
    clock_t end = clock();
    double ms = 1000.0 * (end - start) / CLOCKS_PER_SEC;

    fprintf(fout, "Matrix size: %d x %d\n\n", n, n);
    fprintf(fout, "CPU Result (Matrix Form n x 1):\n");
    for (int i = 0; i < n; i++) fprintf(fout, "%.2f\n", y[i]);
    fprintf(fout, "\nCPU Execution Time: %.3f ms\n", ms);
    fclose(fout);

    printf("CPU execution complete. Results -> output_cpu.txt\n");
    printf("CPU Execution Time: %.3f ms\n", ms);

    free(A); free(x); free(y);
    return 0;
}
