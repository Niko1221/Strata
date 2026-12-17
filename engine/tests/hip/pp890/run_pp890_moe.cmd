@echo off
rem PP890-MOE microbench run (mini PC).  usage: run_pp890_moe.cmd <exe name> [bench args]   (layer 5 of GSQ-RCO-IQ3_S: gate/up/down IQ3_S)
set L=C:\strata-lanes\gfx1150
set R=%L%\tc\rocm-venv\Lib\site-packages\_rocm_sdk_devel
set PATH=%R%\bin;%R%\lib;%PATH%
set NAME=%1
shift
%L%\pp\moe\out\%NAME%.exe --gguf %L%\data\gsq\trunk40-GSQ-RCO-IQ3_S.gguf --gate 3075126080 --up 3193688896 --down 2958668608 %1 %2 %3 %4 %5 %6 %7 %8 %9
