#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>
#include <vector>

#ifdef USE_DOUBLE
typedef double real;
#define PREC "fp64"
#else
typedef float real;
#define PREC "fp32"
#endif

static inline void init_matrices(real *A, real *B, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
        {
            A[(size_t)i * n + j] = (real)(((i * 7 + j * 3) % 10) / 10.0);
            B[(size_t)i * n + j] = (real)(((i * 5 + j * 11) % 10) / 10.0);
        }
}

/* max relative error on 16 sample rows against a double-precision reference */
static inline double check(const real *A, const real *B, const real *C, int n)
{
    double maxerr = 0.0;
    for (int s = 0; s < 16; s++)
    {
        int i = (int)(((long long)s * (n - 1)) / 15);
        for (int j = 0; j < n; j++)
        {
            double ref = 0.0;
            for (int k = 0; k < n; k++) ref += (double)A[(size_t)i * n + k] * (double)B[(size_t)k * n + j];
            double e = fabs(ref - (double)C[(size_t)i * n + j]) / (fabs(ref) > 1e-12 ? fabs(ref) : 1.0);
            if (e > maxerr) maxerr = e;
        }
    }
    return maxerr;
}

static inline double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static inline double gflops(int n, double ms) { return 2.0 * n * (double)n * n / (ms * 1e6); }

/* one CSV line: median time plus spread over all repetitions */
static inline void report(const char *name, int n, int threads, const std::vector<double> &t, double err)
{
    double ms = median(t), mean = 0, var = 0;
    for (double x : t) mean += x / t.size();
    for (double x : t) var += (x - mean) * (x - mean);
    double sd = t.size() > 1 ? sqrt(var / (t.size() - 1)) : 0;
    printf("%s,%s,%d,%d,%.4f,%.3f,%.2e,%.4f,%.4f,%.4f,%d\n", name, PREC, n, threads, ms, gflops(n, ms), err,
           *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end()), sd, (int)t.size());
}
