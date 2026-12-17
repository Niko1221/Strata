@echo off
rem PP890-MOE: the microbench (+ wmma_gemm.cu for path A's pf_gemm) linked with the engine objects of build_engine_objs.cmd.
rem usage: build_bench.cmd [full path of the env cmd] [exe name] [engine objs tag] [extra clang flags]       exe: OUT\name.exe
call %1
if errorlevel 1 exit /b 1
set NAME=%2
set EO=%OUT%\eng_%3
shift
shift
shift
set XF=%1 %2 %3 %4 %5 %6
set CF=-x hip --offload-arch=%ARCH% --rocm-path=%R% --rocm-device-lib-path=%R%/lib/llvm/amdgcn/bitcode -O3 -std=c++20 -D__HIP_PLATFORM_AMD__ -DSTRATA_USE_HIP=1 -DSTRATA_WMMA_GFX11=1 %EXTRA_DEFS% -DSTRATA_Q4_OPT=1 -DSTRATA_WITH_LOOP=1 -DSTRATA_Q4_PLE_BATCH_BUILD=1 -DSTRATA_HALO_Q4_BUILD=1 -DSTRATA_HAVE_Q4S=1 -DSTRATA_KV_FP8=1 -DGGML_USE_HIP=1 -I%S%\tests\hip\pp890\geo -I%S%\include -I%S%\third_party\ggml -I%R%\include -Wno-unused-command-line-argument -Wno-everything
set USRC=%S%\src\kernels\hip\hip_unsloth_wmma.cu
if "%NO_UNSLOTH%"=="1" set USRC=
echo building %NAME% (%ARCH%)
clang++ %CF% -DPP890_WITH_ENGINE %XF% %S%\tests\hip\pp890\pp890_moe_bench.cpp %S%\src\prefill\wmma_gemm.cu %S%\tests\hip\pp890\engine_stubs.cpp %USRC% %S%\src\quant\types.cpp -x none %EO%\moe_fused.o %EO%\moe_fused_iq.o %EO%\moe_f16_kq.o %EO%\moe_p1a.o %EO%\moe_helpers.o %EO%\mmq_absent.o %EO%\moe_fp4_tc_absent.o %EO%\moe_fp8_mxf_tc_absent.o -o %OUT%\%NAME%.exe -L%R%\lib -lamdhip64 -lrocblas
if errorlevel 1 ( echo BENCH-BUILD-FAILED & exit /b 1 )
echo BENCH-BUILD-OK %NAME%
