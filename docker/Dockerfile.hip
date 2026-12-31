# One image for every supported Radeon: the engine and the image encoder carry code objects for all of these.
# --build-arg TINTERO_VISION=yes adds tintero-vision (docs/HIP-PORT.md#multi-container-service); the default stays
# text-only so the release image and `docker compose --profile hip` build as they did.
ARG GPU_ARCHS="gfx1100;gfx1151;gfx1201"
ARG TINTERO_VISION=no
ARG LLAMA_CPP_REF=2d4f84836c8c1d1722496b9eb3d5d99dd1ed1ba5

FROM rocm/dev-ubuntu-24.04:7.2.1-complete AS build
ARG GPU_ARCHS
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src/ src/
COPY include/ include/
COPY third_party/ third_party/
RUN cmake -S . -B /build -G Ninja -DTINTERO_BUILD_TESTS=OFF \
      -DTINTERO_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES="${GPU_ARCHS}" -DGPU_TARGETS="${GPU_ARCHS}" \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm && \
    cmake --build /build --target tintero nemo-mtp-hip tintero-lfm3-hip --parallel 2 && \
    mkdir -p /links/build /links/build-hip && \
    ln -s ../build-ik2/tintero /links/build/tintero && \
    ln -s ../build-ik2/tintero /links/build-hip/tintero

# The image encoder: llama.cpp's mtmd on the CPU (also the fallback when no GPU encoder is wanted) and on HIP with the
# encoder weights staged from host RAM (2d4f84836, supporting both Qwen4 and Inkling-2-Mini). ROCm 7.2.1 fixes the
# 7.2.0 AMDGPU backend bug on gfx1100/gfx1151 in fattn-mma-f16 ncols2=1 instances (llama.cpp #34167). STRATA_PORTABLE
# keeps the CPU code at an AVX2 baseline: one image runs on the Ryzen of the Radeon PC and on the Strix Halo, not only
# on the machine that built it.
FROM rocm/dev-ubuntu-24.04:7.2.1-complete AS vision-build
ARG GPU_ARCHS
ARG LLAMA_CPP_REF
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ git patch && rm -rf /var/lib/apt/lists/*
RUN git init /llama.cpp && \
    git -C /llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_REF" && \
    git -C /llama.cpp checkout --detach FETCH_HEAD
WORKDIR /src
COPY tools/vision/ tools/vision/
RUN cmake -S tools/vision -B /build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/llama.cpp -DSTRATA_PORTABLE=ON && \
    cmake --build /build-cpu --target tintero-vision --parallel 2
RUN cmake -S tools/vision -B /build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/llama.cpp -DSTRATA_PORTABLE=ON \
      -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HOST_WEIGHTS=ON -DSTRATA_VISION_HIP_TARGETS="${GPU_ARCHS}" \
      -DCMAKE_HIP_ARCHITECTURES="${GPU_ARCHS}" -DGGML_HIP_NO_VMM=ON \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm && \
    cmake --build /build-hip --target tintero-vision --parallel 2
FROM scratch AS vision-yes
COPY --from=vision-build /build-cpu/bin/tintero-vision /vision/tintero-vision-cpu
COPY --from=vision-build /build-hip/bin/tintero-vision /vision/tintero-vision-hip
FROM scratch AS vision-no
WORKDIR /vision
FROM vision-${TINTERO_VISION} AS vision

FROM scratch AS bundle
COPY --from=build /build/tintero /build/nemo-mtp-hip /build-ik2/
COPY --from=build /build/tintero-lfm3-hip /build/tintero-lfm3-hip
COPY --from=build /links/ /
COPY docs/nemochonk/ /docs/nemochonk/
COPY VERSION LICENSE* tintero.py tintero.sh maya.py maya.sh setup.sh /
COPY third_party/ggml/LICENSE /LICENSE.ggml
COPY third_party/ciru/LICENSE /LICENSE.ciru
COPY third_party/ciru/NOTICE /NOTICE.ciru
COPY serve/ /serve/
COPY tools/ /tools/
COPY ref/ /ref/
COPY tests/ /tests/
COPY data/ /data/
COPY docs/inkling2-mini/ /docs/inkling2-mini/
COPY docs/qwen4/ /docs/qwen4/
COPY docs/systemone/ /docs/systemone/
COPY docs/PRESETS.md docs/DOCTOR.md /docs/
COPY docker/requirements.txt docker/entrypoint.sh /
COPY docker/prepare-config.py docker/healthcheck.py /docker/

FROM rocm/dev-ubuntu-24.04:7.2.1
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv libgomp1 hipblas && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/tintero
COPY --from=bundle / ./
COPY --from=vision /vision/ ./vision/
# The Qwen4 presets name build/tintero and build-vision/bin/tintero-vision; the Inkling ones build-ik2/tintero.
RUN mkdir -p build-vision/bin && \
    if [ -e vision/tintero-vision-cpu ]; then ln -s ../../vision/tintero-vision-cpu build-vision/bin/tintero-vision; fi
ENV PATH="/opt/venv/bin:$PATH" \
    TINTERO_BACKEND=hip \
    TINTERO_CONFIG=docs/inkling2-mini/ik2-mini-gfx1100.json
RUN python3 -m venv /opt/venv && pip install --no-cache-dir -r requirements.txt && python3 serve/server.py --help >/dev/null
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=15m --start-interval=2s \
    CMD ["python3", "docker/healthcheck.py"]
ENTRYPOINT ["/opt/tintero/entrypoint.sh"]
