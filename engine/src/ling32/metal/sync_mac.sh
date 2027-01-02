#!/bin/bash
# sync_mac.sh (runs on the Windows box in Git Bash): copies the sources the Ling-3.2 Metal build needs to m1002:~/strata-mac/ling32/src/wt
set -e
R=${L32_WT:-/c/w-ling32-metal}
cd "$R"
tar -cf - engine/include engine/src/artifact engine/src/ling32 engine/metal/src engine/third_party/zstd-dec engine/third_party/stb engine/CMakeLists.txt tools/packaging/ling32/engine_version.py | ssh m1002 'mkdir -p ~/strata-mac/ling32/src/wt && cd ~/strata-mac/ling32/src/wt && tar -xf -'
echo synced
