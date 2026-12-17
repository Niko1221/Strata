@echo off
set D=C:\strata-lanes\gfx1150\pp\moe
call %D%\src\tests\hip\pp890\build_pp890_moe.cmd v1 > %D%\out\build_v1.log 2>&1
if errorlevel 1 ( type %D%\out\build_v1.log & exit /b 1 )
type %D%\out\build_v1.log
call %D%\src\tests\hip\pp890\run_pp890_moe.cmd v1 --iters 3
