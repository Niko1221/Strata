#!/bin/bash
# host_probe.sh - READ-ONLY snapshot of what runs beside the engine and how the host is set (LEADS.md Part Z Z5, spec 802 box plan).
# Changes nothing, needs no root.  Run it twice: idle, and while a request decodes (the second run shows the foreign CPU).
#   bash host_probe.sh [seconds=10] > host_probe.tsv
# Rows: section <TAB> key <TAB> value
S=${1:-10}
row() { printf '%s\t%s\t%s\n' "$1" "$2" "$3"; }
row meta date "$(date -Is)"
row meta uptime "$(uptime | sed 's/^ *//')"
row meta nproc "$(nproc)"
# huge pages and compaction
for f in enabled defrag shmem_enabled khugepaged/defrag khugepaged/scan_sleep_millisecs; do
  [ -r /sys/kernel/mm/transparent_hugepage/$f ] && row thp "$f" "$(tr '\n' ' ' < /sys/kernel/mm/transparent_hugepage/$f)"
done
for k in vm.swappiness vm.compaction_proactiveness vm.watermark_scale_factor vm.min_free_kbytes vm.vfs_cache_pressure kernel.numa_balancing kernel.timer_migration kernel.sched_autogroup_enabled; do
  row sysctl "$k" "$(sysctl -n $k 2>/dev/null)"
done
grep -E 'thp_|compact_(stall|success|fail)|pgmajfault' /proc/vmstat | while read k v; do row vmstat "$k" "$v"; done
grep -E 'MemTotal|MemAvailable|Cached|SwapTotal|SwapFree|AnonHugePages|HugePages_Total|Mlocked|Dirty' /proc/meminfo | tr -s ' ' | while read k v u; do row meminfo "${k%:}" "$v $u"; done
row disk root "$(df -h / | tail -1 | tr -s ' ')"
for d in /home/dan/clone-of-d /mnt/pancake; do [ -d $d ] && row disk "$d" "$(df -h $d | tail -1 | tr -s ' ')"; done
# governor, SMT, irq affinity of the NVMe and the GPU
row cpu governor "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
row cpu smt "$(cat /sys/devices/system/cpu/smt/control 2>/dev/null)"
row cpu cmdline "$(cat /proc/cmdline)"
grep -E 'nvme|amdgpu' /proc/interrupts | while read irq rest; do
  n=${irq%:}
  row irq "$n $(echo "$rest" | awk '{print $NF}')" "affinity=$(cat /proc/irq/$n/smp_affinity_list 2>/dev/null)"
done
row irq irqbalance "$(pgrep -x irqbalance >/dev/null && echo running || echo not-running)"
# processes: CPU time over S seconds, per process name, for everything that is not the engine's own threads
t0=$(mktemp); t1=$(mktemp)
snap() { for p in /proc/[0-9]*; do
  [ -r $p/stat ] || continue
  awk -v pid="${p#/proc/}" '{c=$0; sub(/^[^(]*\(/,"",c); n=c; sub(/\).*$/,"",n); sub(/^.*\) /,"",c); split(c,a," "); print pid, n, a[12]+a[13]}' $p/stat 2>/dev/null
done; }
snap > $t0; sleep "$S"; snap > $t1
HZ=$(getconf CLK_TCK)
join -j1 <(sort $t0) <(sort $t1) 2>/dev/null | awk -v hz="$HZ" -v s="$S" '{d=($6-$4); if (d>0) printf "%s %s %.2f\n", $1, $2, d/hz/s*100}' | sort -k3 -n -r | head -15 | while read pid name pct; do
  row cpu_share "$name pid=$pid" "${pct}% of one CPU over ${S}s"
done
rm -f $t0 $t1
for n in kcompactd0 kswapd0 khugepaged; do
  p=$(pgrep -x $n | head -1); [ -n "$p" ] && row kthread "$n cpu_ticks" "$(awk '{print $14+$15}' /proc/$p/stat)"
done
# long-session health of the engine and the server: fds, threads, resident set, log sizes
for pat in 'strata --serve' 'serve/server.py'; do
  for p in $(pgrep -f "$pat" | head -3); do
    row proc "$pat pid=$p fds" "$(ls /proc/$p/fd 2>/dev/null | wc -l)"
    row proc "$pat pid=$p threads" "$(ls /proc/$p/task 2>/dev/null | wc -l)"
    row proc "$pat pid=$p rss_kb" "$(awk '/VmRSS/{print $2}' /proc/$p/status)"
    row proc "$pat pid=$p affinity" "$(taskset -cp $p 2>/dev/null | sed 's/.*: //')"
  done
done
for l in /home/dan/.local/share/strata/*.log /home/dan/.strata/*.log ./*.log; do [ -f "$l" ] && row log "$l" "$(stat -c %s "$l") bytes"; done 2>/dev/null
