# Strata's Qwen4-35B-A3B (.strata builds, standalone strata-q4-lite engine) for the Radeon 780M / 760M (gfx1103), on ROCm 10.1.
# Experimental: Strata 0.2.28 does not offer Qwen4 on gfx1103 (setup stops there); this image builds the engine for it from the checkout.
#
# Build once on the host, from the repository root (Dockhand only starts the image):
#
#   docker build -t strata-780m-qwen4:0.2.28 -f tools/docker/gfx1103-qwen4/Dockerfile .

ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:10.1.0-full

# ---- 1. compile strata-q4-lite for gfx1103
FROM ${ROCM_IMAGE} AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY engine engine
ARG HIP_ARCH=gfx1103
ARG JOBS=8
RUN cmake -S engine/src/q4lite -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=${HIP_ARCH} -DQ4LITE_VENDORED_ZSTD=ON \
        -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm \
    && cmake --build build --target strata-q4-lite -j ${JOBS} \
    && LD_LIBRARY_PATH=/opt/rocm/lib build/strata-q4-lite --version

# ---- 2. the runtime: the same ROCm image, Strata's server and the engine
FROM ${ROCM_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv tini \
    && rm -rf /var/lib/apt/lists/* \
    && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig
COPY terminal/requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
COPY terminal /opt/strata/terminal
COPY --from=build /src/build/strata-q4-lite /opt/strata/bin/strata-q4-lite
COPY tools/docker/gfx1103-qwen4/start.py /opt/strata/start.py
# The engine runs with its own defaults for gfx11 (int8 prompt batches, MTP drafts on graphs).  Any STRATA_* switch set in the stack's environment reaches it.
ENV HOME=/data/home XDG_STATE_HOME=/data/state XDG_CONFIG_HOME=/data/config PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
    LANG=C.UTF-8 STRATA_IN_DOCKER=1
VOLUME ["/data"]
EXPOSE 8080
LABEL org.opencontainers.image.title="Strata Qwen4-35B-A3B for Radeon 780M (gfx1103)"
HEALTHCHECK --interval=30s --timeout=8s --start-period=10m --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import json,urllib.request,sys; h=json.load(urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=5)); sys.exit(0 if h.get('loaded') else 1)"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/venv/bin/python", "/opt/strata/start.py"]
