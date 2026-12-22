@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\CMake\bin\cmake.EXE" -G Ninja -DCMAKE_MAKE_PROGRAM=C:/Users/downl/AppData/Local/Programs/Python/Python312/Scripts/ninja.exe -S C:\Users\downl\Documents\ChatGPT\Strata\engine -B C:\Users\downl\Documents\ChatGPT\Strata\terminal\build -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=86;120 "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe" "-DCUDAToolkit_ROOT=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5" || exit /b 1
"C:\Program Files\CMake\bin\cmake.EXE" --build C:\Users\downl\Documents\ChatGPT\Strata\terminal\build --target strata -j 6 && exit /b 0
echo   (the build stopped - trying it once more)
"C:\Program Files\CMake\bin\cmake.EXE" --build C:\Users\downl\Documents\ChatGPT\Strata\terminal\build --target strata -j 6 || exit /b 1
