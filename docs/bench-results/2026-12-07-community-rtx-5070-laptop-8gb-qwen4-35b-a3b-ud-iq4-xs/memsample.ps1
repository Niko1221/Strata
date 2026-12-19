param([string]$Out, [string]$Proc)
"time,avail_gib,commit_used_gib,proc_ws_gib,proc_priv_gib,gpu_used_mib,gpu_power_w,gpu_temp_c,gpu_clock_mhz" | Set-Content -Encoding ascii $Out
while ($true) {
  $a = (Get-Counter '\Memory\Available MBytes','\Memory\Committed Bytes' -ErrorAction SilentlyContinue).CounterSamples
  $p = Get-Process $Proc -ErrorAction SilentlyContinue | Measure-Object WorkingSet64,PrivateMemorySize64 -Sum
  $g = (nvidia-smi --query-gpu=memory.used,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits) -replace ' ',''
  $ws = if ($p) { [math]::Round(($p | Where-Object Property -eq WorkingSet64).Sum/1GB,2) } else { '' }
  $pv = if ($p) { [math]::Round(($p | Where-Object Property -eq PrivateMemorySize64).Sum/1GB,2) } else { '' }
  "{0},{1},{2},{3},{4},{5}" -f (Get-Date -Format 'HH:mm:ss'), [math]::Round($a[0].CookedValue/1024,2), [math]::Round($a[1].CookedValue/1GB,2), $ws, $pv, $g | Add-Content -Encoding ascii $Out
  Start-Sleep -Seconds 2
}
