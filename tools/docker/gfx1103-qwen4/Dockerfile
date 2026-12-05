# Strata's Qwen4-35B-A3B (.strata builds, standalone strata-q4-lite engine) for the Radeon 780M / 760M (gfx1103), on ROCm 10.1.
# Experimental: 0.2.26 does not offer Qwen4 on gfx1103; this image builds the engine for it and turns on the 780M prompt and MTP paths.
#
# Build once on the host, from the repository root (Dockhand only starts the image):
#
#   docker build -t strata-780m-qwen4:0.2.26 -f tools/docker/gfx1103-qwen4/Dockerfile .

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
# The 780M paths of the q4-780m branch (all opt-in in the engine; on here).  Override any of them in the stack's environment.
ENV HOME=/data/home XDG_STATE_HOME=/data/state XDG_CONFIG_HOME=/data/config PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
    LANG=C.UTF-8 STRATA_IN_DOCKER=1 \
    STRATA_Q4_SPEC_WIN=eager STRATA_Q4_MTP_TAIL=1024 \
    STRATA_HIP_WMMA=1 STRATA_Q4_SMALL_ROWS=1 STRATA_Q4_SH_W2=1 STRATA_Q4_TRUNK_TILE=1 STRATA_Q4_MOE_TC_MODE=4 STRATA_GDN_FWD2=2
VOLUME ["/data"]
EXPOSE 8080
LABEL org.opencontainers.image.title="Strata Qwen4-35B-A3B for Radeon 780M (gfx1103)"
HEALTHCHECK --interval=30s --timeout=8s --start-period=10m --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import json,urllib.request,sys; h=json.load(urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=5)); sys.exit(0 if h.get('loaded') else 1)"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/venv/bin/python", "/opt/strata/start.py"]
