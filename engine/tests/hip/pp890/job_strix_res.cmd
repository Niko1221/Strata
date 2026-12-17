@echo off
rem Strix Halo (gfx1151), own folder: rebuild the bench with "-Rpass-analysis=kernel-resource-usage" and print the PP890 kernels' VGPR / SGPR / scratch / LDS / occupancy.
set P=C:\strata-lanes\pp890-moe
set S=%P%\src
set E=%S%\tests\hip\pp890\env_strix.cmd
cd /d %P%
tar -xf ppmoe_src.tar -C src
call %S%\tests\hip\pp890\build_bench.cmd %E% bench_res s1 "-Rpass-analysis=kernel-resource-usage" > %P%\out\bench_res_build.log 2>&1
powershell -NoProfile -Command "$t = Get-Content %P%\out\bench_res_build.log; $n = $t.Count; for ($i=0; $i -lt $n; $i++) { if ($t[$i] -match 'Function Name: .*(gen_kernel|iq3s_kernel)') { $t[$i..([Math]::Min($i+14,$n-1))] -join ' | ' } }"
