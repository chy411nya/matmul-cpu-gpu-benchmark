@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5
set PATH=%CUDA%\bin;%PATH%
cd /d %~dp0
mkdir bin 2>nul
cl /nologo /O2 /openmp /EHsc cpu.cpp /Febin\cpu32.exe /Fobin\cpu32.obj || exit /b 1
cl /nologo /O2 /openmp /EHsc /DUSE_DOUBLE cpu.cpp /Febin\cpu64.exe /Fobin\cpu64.obj || exit /b 1
nvcc -O3 -arch=sm_89 -allow-unsupported-compiler gpu_cuda.cu -o bin\cuda32.exe -lcublas || exit /b 1
nvcc -O3 -arch=sm_89 -allow-unsupported-compiler -DUSE_DOUBLE gpu_cuda.cu -o bin\cuda64.exe -lcublas || exit /b 1
cl /nologo /O2 /EHsc /I"%CUDA%\include" gpu_opencl.cpp /Febin\ocl32.exe /Fobin\ocl32.obj /link /LIBPATH:"%CUDA%\lib\x64" OpenCL.lib || exit /b 1
cl /nologo /O2 /EHsc /DUSE_DOUBLE /I"%CUDA%\include" gpu_opencl.cpp /Febin\ocl64.exe /Fobin\ocl64.obj /link /LIBPATH:"%CUDA%\lib\x64" OpenCL.lib || exit /b 1
cl /nologo /O2 /openmp /EHsc /arch:AVX2 cpu.cpp /Febin\cpu32_avx2.exe /Fobin\cpu32_avx2.obj || exit /b 1
echo BUILD OK
