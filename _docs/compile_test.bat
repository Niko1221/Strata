@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /std:c++20 /O2 C:\Users\downl\Documents\ChatGPT\Strata\_docs\fwht_counterexample_test.cpp /Fe:C:\Users\downl\Documents\ChatGPT\Strata\_docs\fwht_counterexample_test.exe