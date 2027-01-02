# Strata's Qwen4-35B-A3B GGUF builds (ISTA-DASLab GSQ-RCO, Unsloth UD) on the main `strata` engine, for the Radeon 780M / 760M (gfx1103), on ROCm 10.1.
# Experimental: Strata 0.2.35 does not offer Qwen4 on gfx1103 (setup stops there); this image builds the engine for it from the checkout.
#
#   docker build -t strata-780m-qwen4-gguf:0.2.35 -f tools/docker/gfx1103-qwen4-gguf/Dockerfile .

ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:10.1.0-full

# ---- 1. compile `strata` (Qwen4 geometry) for gfx1103
FROM ${ROCM_IMAGE} AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY engine engine
COPY terminal/tools terminal/tools
ARG HIP_ARCH=gfx1103
ARG JOBS=8
# extra CMake options, for example -DSTRATA_HIP_PP890_GFX1103=ON where the engine has it
ARG CMAKE_EXTRA=
RUN cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
        -DCMAKE_HIP_ARCHITECTURES=${HIP_ARCH} -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF ${CMAKE_EXTRA} \
    && cmake --build build --target strata -j ${JOBS} \
    && LD_LIBRARY_PATH=/opt/rocm/lib build/strata --version
# the picture reader (Strata's own tower, terminal/tools/vision): strata-vision-hip on the GPU, strata-vision on the CPU
RUN cmake -S terminal/tools/vision -B build-vision-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF \
        -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=${HIP_ARCH} -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm \
    && cmake --build build-vision-hip --target strata-vision -j ${JOBS} \
    && cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF \
    && cmake --build build-vision --target strata-vision -j ${JOBS}

# ---- 2. the runtime: the same ROCm image, Strata's server and the engine
FROM ${ROCM_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv tini \
    && rm -rf /var/lib/apt/lists/* \
    && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig
COPY terminal/requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
COPY terminal /opt/strata/terminal
COPY --from=build /src/build/strata /opt/strata/bin/strata
COPY --from=build /src/build-vision-hip/bin/strata-vision-hip /src/build-vision/bin/strata-vision /opt/strata/bin/
COPY tools/docker/gfx1103-qwen4-gguf/start.py /opt/strata/start.py
ENV HOME=/data/home XDG_STATE_HOME=/data/state XDG_CONFIG_HOME=/data/config PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
    LANG=C.UTF-8 STRATA_IN_DOCKER=1
VOLUME ["/data"]
EXPOSE 8080
LABEL org.opencontainers.image.title="Strata Qwen4-35B-A3B GGUF for Radeon 780M (gfx1103)"
HEALTHCHECK --interval=30s --timeout=8s --start-period=10m --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import json,urllib.request,sys; h=json.load(urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=5)); sys.exit(0 if h.get('loaded') else 1)"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/venv/bin/python", "/opt/strata/start.py"]
