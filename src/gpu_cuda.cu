#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "common.h"

#define TILE 32
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__global__ void k_naive(const real *A, const real *B, real *C, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n)
    {
        real s = 0;
        for (int k = 0; k < n; k++) s += A[(size_t)row * n + k] * B[(size_t)k * n + col];
        C[(size_t)row * n + col] = s;
    }
}

__global__ void k_tiled(const real *A, const real *B, real *C, int n)
{
    __shared__ real sA[TILE][TILE], sB[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
    real s = 0;
    for (int t = 0; t < (n + TILE - 1) / TILE; t++)
    {
        int ac = t * TILE + threadIdx.x, br = t * TILE + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < n && ac < n) ? A[(size_t)row * n + ac] : 0;
        sB[threadIdx.y][threadIdx.x] = (br < n && col < n) ? B[(size_t)br * n + col] : 0;
        __syncthreads();
        for (int k = 0; k < TILE; k++) s += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < n && col < n) C[(size_t)row * n + col] = s;
}

static void blas(cublasHandle_t h, const real *A, const real *B, real *C, int n)
{
    real one = 1, zero = 0;
#ifdef USE_DOUBLE
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n);
#else
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n);
#endif
}

static float timeit(cudaEvent_t a, cudaEvent_t b) { float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms; }

int main(int argc, char **argv)
{
    if (argc < 3) { printf("usage: gpu_cuda N reps\n"); return 1; }
    int n = atoi(argv[1]), reps = atoi(argv[2]);
    size_t bytes = (size_t)n * n * sizeof(real);
    real *hA = (real *)malloc(bytes), *hB = (real *)malloc(bytes), *hC = (real *)malloc(bytes);
    init_matrices(hA, hB, n);
    real *dA, *dB, *dC;
    CK(cudaMalloc(&dA, bytes)); CK(cudaMalloc(&dB, bytes)); CK(cudaMalloc(&dC, bytes));
    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    cublasHandle_t h; cublasCreate(&h);
    dim3 blk(TILE, TILE), grd((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);

    const char *names[3] = {"cuda_naive", "cuda_tiled", "cublas"};
    for (int v = 0; v < 3; v++)
    {
        std::vector<double> th2d, tk, td2h;
        for (int r = -1; r < reps; r++)
        {
            cudaEventRecord(e0);
            CK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
            cudaEventRecord(e1);
            if (v == 0) k_naive<<<grd, blk>>>(dA, dB, dC, n);
            else if (v == 1) k_tiled<<<grd, blk>>>(dA, dB, dC, n);
            else blas(h, dA, dB, dC, n);
            CK(cudaGetLastError());
            cudaEventRecord(e2);
            CK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
            cudaEventRecord(e3);
            CK(cudaEventSynchronize(e3));
            if (r < 0) continue;
            th2d.push_back(timeit(e0, e1)); tk.push_back(timeit(e1, e2)); td2h.push_back(timeit(e2, e3));
        }
        double err = check(hA, hB, hC, n);
        double mk = median(tk), mh = median(th2d), md = median(td2h);
        printf("%s_kernel,%s,%d,0,%.3f,%.3f,%.2e\n", names[v], PREC, n, mk, gflops(n, mk), err);
        printf("%s_total,%s,%d,0,%.3f,%.3f,%.2e\n", names[v], PREC, n, mh + mk + md, gflops(n, mh + mk + md), err);
        if (v == 0) printf("cuda_transfer,%s,%d,0,%.3f,0,0\n", PREC, n, mh + md);
    }
    return 0;
}


