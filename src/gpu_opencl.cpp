#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <string.h>
#include "common.h"

#ifndef TILE
#define TILE 16
#endif
#define CKC(x) do { cl_int e = (x); if (e != CL_SUCCESS) { printf("OpenCL error %d line %d\n", e, __LINE__); exit(1); } } while (0)

static const char *src =
"#ifdef USE_DOUBLE\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\ntypedef double real;\n#else\ntypedef float real;\n#endif\n"
"__kernel void naive(__global const real* A, __global const real* B, __global real* C, int n){\n"
"  int col=get_global_id(0), row=get_global_id(1);\n"
"  if(row<n && col<n){ real s=0; for(int k=0;k<n;k++) s+=A[row*n+k]*B[k*n+col]; C[row*n+col]=s; }\n"
"}\n"
"__kernel void tiled(__global const real* A, __global const real* B, __global real* C, int n){\n"
"  __local real sA[TILE][TILE]; __local real sB[TILE][TILE];\n"
"  int lx=get_local_id(0), ly=get_local_id(1);\n"
"  int col=get_group_id(0)*TILE+lx, row=get_group_id(1)*TILE+ly; real s=0;\n"
"  for(int t=0;t<(n+TILE-1)/TILE;t++){\n"
"    int ac=t*TILE+lx, br=t*TILE+ly;\n"
"    sA[ly][lx]=(row<n&&ac<n)?A[row*n+ac]:0; sB[ly][lx]=(br<n&&col<n)?B[br*n+col]:0;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for(int k=0;k<TILE;k++) s+=sA[ly][k]*sB[k][lx];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if(row<n&&col<n) C[row*n+col]=s;\n"
"}\n";

static double evms(cl_event e)
{
    cl_ulong a, b;
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof(a), &a, NULL);
    clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof(b), &b, NULL);
    return (b - a) * 1e-6;
}

int main(int argc, char **argv)
{
    if (argc < 3) { printf("usage: gpu_opencl N reps\n"); return 1; }
    int n = atoi(argv[1]), reps = atoi(argv[2]);
    size_t bytes = (size_t)n * n * sizeof(real);
    real *hA = (real *)malloc(bytes), *hB = (real *)malloc(bytes), *hC = (real *)malloc(bytes);
    init_matrices(hA, hB, n);

    cl_uint np; clGetPlatformIDs(0, NULL, &np);
    std::vector<cl_platform_id> pl(np); clGetPlatformIDs(np, pl.data(), NULL);
    cl_device_id dev = 0;
    for (cl_uint i = 0; i < np && !dev; i++) if (clGetDeviceIDs(pl[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS) dev = 0;
    if (!dev) { printf("no OpenCL GPU\n"); return 1; }
    char nm[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(nm), nm, NULL);
    fprintf(stderr, "OpenCL device: %s\n", nm);
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CKC(err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err); CKC(err);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err); CKC(err);
    char opts[64];
#ifdef USE_DOUBLE
    snprintf(opts, sizeof(opts), "-DTILE=%d -DUSE_DOUBLE", TILE);
#else
    snprintf(opts, sizeof(opts), "-DTILE=%d", TILE);
#endif
    if (clBuildProgram(prog, 1, &dev, opts, NULL, NULL) != CL_SUCCESS)
    {
        char log[4096]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL); printf("%s\n", log); return 1;
    }
    cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, NULL, &err), dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, NULL, &err),
           dC = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, NULL, &err);
    const char *names[2] = {"naive", "tiled"};
    size_t gs[2] = {(size_t)((n + TILE - 1) / TILE) * TILE, (size_t)((n + TILE - 1) / TILE) * TILE}, ls[2] = {TILE, TILE};
    for (int v = 0; v < 2; v++)
    {
        cl_kernel k = clCreateKernel(prog, names[v], &err); CKC(err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &dA); clSetKernelArg(k, 1, sizeof(cl_mem), &dB);
        clSetKernelArg(k, 2, sizeof(cl_mem), &dC); clSetKernelArg(k, 3, sizeof(int), &n);
        std::vector<double> tt, tk;
        for (int r = -1; r < reps; r++)
        {
            cl_event e1, e2, e3, e4;
            CKC(clEnqueueWriteBuffer(q, dA, CL_FALSE, 0, bytes, hA, 0, NULL, &e1));
            CKC(clEnqueueWriteBuffer(q, dB, CL_FALSE, 0, bytes, hB, 0, NULL, &e2));
            CKC(clEnqueueNDRangeKernel(q, k, 2, NULL, gs, ls, 0, NULL, &e3));
            CKC(clEnqueueReadBuffer(q, dC, CL_TRUE, 0, bytes, hC, 0, NULL, &e4));
            if (r < 0) continue;
            tk.push_back(evms(e3));
            tt.push_back(evms(e1) + evms(e2) + evms(e3) + evms(e4));
        }
        double err2 = check(hA, hB, hC, n);
        char name[32];
        snprintf(name, sizeof(name), "opencl_%s_kernel", names[v]); report(name, n, 0, tk, err2);
        snprintf(name, sizeof(name), "opencl_%s_total", names[v]); report(name, n, 0, tt, err2);
    }
    return 0;
}
