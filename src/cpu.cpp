#include <immintrin.h>
#include <omp.h>
#include <string.h>
#include "common.h"

#define BS 64

/* MSVC does not auto-vectorise the loops of the optimised variant, so AVX2/FMA intrinsics are used */
#ifdef USE_DOUBLE
typedef __m256d vec;
#define VW 4
#define VSET _mm256_set1_pd
#define VLOAD _mm256_loadu_pd
#define VSTORE _mm256_storeu_pd
#define VFMA _mm256_fmadd_pd
#else
typedef __m256 vec;
#define VW 8
#define VSET _mm256_set1_ps
#define VLOAD _mm256_loadu_ps
#define VSTORE _mm256_storeu_ps
#define VFMA _mm256_fmadd_ps
#endif

static void mul_ijk(const real *A, const real *B, real *C, int n)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
        {
            real s = 0;
            for (int k = 0; k < n; k++) s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = s;
        }
}

static void mul_ikj(const real *A, const real *B, real *C, int n)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        real *c = C + (size_t)i * n;
        for (int j = 0; j < n; j++) c[j] = 0;
        for (int k = 0; k < n; k++)
        {
            real a = A[(size_t)i * n + k];
            const real *b = B + (size_t)k * n;
            for (int j = 0; j < n; j++) c[j] += a * b[j];
        }
    }
}

static void mul_opt(const real *A, const real *B, real *C, int n)
{
    memset(C, 0, (size_t)n * n * sizeof(real));
#pragma omp parallel
    {
        int nt = omp_get_num_threads(), id = omp_get_thread_num();
        int i0 = (int)((long long)n * id / nt), i1 = (int)((long long)n * (id + 1) / nt);
        for (int jj = 0; jj < n; jj += 512)
        {
            int jm = std::min(jj + 512, n);
            for (int kk = 0; kk < n; kk += 128)
            {
                int km = std::min(kk + 128, n);
                for (int i = i0; i < i1; i++)
                {
                    real *c = C + (size_t)i * n;
                    int k = kk;
                    for (; k + 4 <= km; k += 4)
                    {
                        real a0 = A[(size_t)i * n + k], a1 = A[(size_t)i * n + k + 1], a2 = A[(size_t)i * n + k + 2], a3 = A[(size_t)i * n + k + 3];
                        const real *b0 = B + (size_t)k * n, *b1 = b0 + n, *b2 = b1 + n, *b3 = b2 + n;
                        vec v0 = VSET(a0), v1 = VSET(a1), v2 = VSET(a2), v3 = VSET(a3);
                        int j = jj;
                        for (; j + VW <= jm; j += VW)
                        {
                            vec x = VLOAD(c + j);
                            x = VFMA(v0, VLOAD(b0 + j), x);
                            x = VFMA(v1, VLOAD(b1 + j), x);
                            x = VFMA(v2, VLOAD(b2 + j), x);
                            x = VFMA(v3, VLOAD(b3 + j), x);
                            VSTORE(c + j, x);
                        }
                        for (; j < jm; j++) c[j] += a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
                    }
                    for (; k < km; k++)
                    {
                        real a = A[(size_t)i * n + k];
                        const real *bk = B + (size_t)k * n;
                        vec v = VSET(a);
                        int j = jj;
                        for (; j + VW <= jm; j += VW) VSTORE(c + j, VFMA(v, VLOAD(bk + j), VLOAD(c + j)));
                        for (; j < jm; j++) c[j] += a * bk[j];
                    }
                }
            }
        }
    }
}

static void mul_blk(const real *A, const real *B, real *C, int n)
{
    memset(C, 0, (size_t)n * n * sizeof(real));
#pragma omp parallel for schedule(static)
    for (int ii = 0; ii < n; ii += BS)
        for (int kk = 0; kk < n; kk += BS)
            for (int jj = 0; jj < n; jj += BS)
            {
                int im = std::min(ii + BS, n), km = std::min(kk + BS, n), jm = std::min(jj + BS, n);
                for (int i = ii; i < im; i++)
                    for (int k = kk; k < km; k++)
                    {
                        real a = A[(size_t)i * n + k];
                        for (int j = jj; j < jm; j++) C[(size_t)i * n + j] += a * B[(size_t)k * n + j];
                    }
            }
}

int main(int argc, char **argv)
{
    if (argc < 5) { printf("usage: cpu variant(ijk|ikj|blk|opt) N threads reps\n"); return 1; }
    const char *var = argv[1];
    int n = atoi(argv[2]), th = atoi(argv[3]), reps = atoi(argv[4]);
    omp_set_num_threads(th);
    real *A = (real *)malloc((size_t)n * n * sizeof(real)), *B = (real *)malloc((size_t)n * n * sizeof(real)),
         *C = (real *)malloc((size_t)n * n * sizeof(real));
    init_matrices(A, B, n);
    void (*f)(const real *, const real *, real *, int) = !strcmp(var, "ijk") ? mul_ijk : !strcmp(var, "ikj") ? mul_ikj : !strcmp(var, "opt") ? mul_opt : mul_blk;
    f(A, B, C, n);
    std::vector<double> t;
    for (int r = 0; r < reps; r++)
    {
        double t0 = omp_get_wtime();
        f(A, B, C, n);
        t.push_back((omp_get_wtime() - t0) * 1000.0);
    }
    char name[32];
    snprintf(name, sizeof(name), "cpu_%s", var);
    report(name, n, th, t, check(A, B, C, n));
    free(A); free(B); free(C);
    return 0;
}
