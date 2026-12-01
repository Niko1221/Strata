#!/bin/sh
# usage: build.sh SRC BUILD TESTS(ON|OFF)   HIP gfx1100 Release, the flags of updated-strata's build_updated.sh
SRC=$1; BUILD=$2; TESTS=$3
ROCM=${ROCM:-/opt/rocm/core-10.0}; CM=/home/linuxbrew/.linuxbrew/bin/cmake; NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib HIP_VISIBLE_DEVICES=0
mkdir -p $BUILD
$CM -S $SRC/engine -B $BUILD -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_BUILD_TESTS=$TESTS -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM > $BUILD/configure.log 2>&1 || { echo CONFIGURE_FAILED; tail -20 $BUILD/configure.log; exit 1; }
if [ $TESTS = ON ]; then nice -n 10 $CM --build $BUILD -j8 -- -k 0 > $BUILD/build.log 2>&1; else nice -n 10 $CM --build $BUILD -j8 --target strata > $BUILD/build.log 2>&1; fi
rc=$?; echo BUILD_RC=$rc; grep -E "error:|^FAILED|undefined (reference|symbol)" $BUILD/build.log | head -40 | cut -c1-260; exit $rc
