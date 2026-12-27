# Dense matrix multiplication on CPU (OpenMP) and GPU (CUDA, cuBLAS, OpenCL)

Source code and raw measurements for the paper
"Performance of Dense Matrix Multiplication on Multicore CPUs and GPUs:
A Comparative Study of OpenMP, CUDA and OpenCL".

## Layout

- `src/cpu.cpp` - CPU variants (ijk, ikj, blocked, optimised with AVX2/FMA intrinsics) parallelised with OpenMP
- `src/gpu_cuda.cu` - CUDA naive and tiled kernels, cuBLAS (SGEMM/DGEMM)
- `src/gpu_opencl.cpp` - OpenCL naive and tiled kernels
- `src/common.h` - matrix initialisation, correctness check, median, GFLOPS
- `src/build.bat` - Windows build script (MSVC, CUDA Toolkit, OpenCL)
- `src/run_experiments.py`, `run_opt.py`, `run_small.py`, `clean_opt.py` - experiment drivers
- `results/results.csv`, `results_small.csv`, `results_tile.csv` - raw measurements
- `scripts/make_figures.py` - regenerates the figures from the CSV files

CSV columns: `impl,prec,N,threads,ms,gflops,relerr,ms_min,ms_max,ms_std,reps` (`ms` is the median).

## Reproduce

Requirements: Windows, Visual Studio 2022 (cl with OpenMP), NVIDIA CUDA Toolkit
(nvcc, cuBLAS, OpenCL), Python 3 with matplotlib.

1. Adjust the CUDA path and `-arch` in `src/build.bat`, then run it.
2. Run `python src/run_experiments.py`.
3. Run `python scripts/make_figures.py` to build the figures into `figures/`.

Reference platform: AMD Ryzen 5 7500F, NVIDIA GeForce RTX 4060 Ti,
Windows 10 Pro, CUDA Toolkit 13.5.
