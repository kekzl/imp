# syntax=docker/dockerfile:1

# =============================================================================
# Stage 1: Build imp from source
# =============================================================================
# Native CUDA 13.5.1 devel image: nvcc 13.5 (V13.5.79) is on PATH at
# /usr/local/cuda (-> /usr/local/cuda-13.5) out of the box, no apt toolkit
# install needed. sm_120: no new tensor-core HW (still mma.sync, no tcgen05/wgmma).
# Ubuntu 26.04 LTS host userland → GCC 15.2 / libstdc++ 15. GCC 15 no longer
# pulls <algorithm>/<numeric> in transitively through other headers, so it
# catches the missing-include class of bugs at build time (see #903) that the
# older GCC 13 toolchain silently accepted.
# Split into `toolchain` (compiler + pinned deps, no source) and `builder`
# (toolchain + this checkout). The split is what makes `make dev` possible:
# that target mounts the working tree into the toolchain image and runs an
# INCREMENTAL ninja build against a persistent build dir, so a one-file edit
# costs seconds instead of the full-image rebuild's minutes. The final image is
# byte-for-byte what it was — `builder` still starts from exactly these layers.
# Digest-pinned (AUDIT_ARCH_2026 H-6): a tag is a mutable ref, so the same
# Dockerfile built two different base layers on two different days. Refresh
# with `docker buildx imagetools inspect nvidia/cuda:<tag>` (the index digest,
# not a per-platform one) and keep the five ci.yml `image:` lines in step.
FROM nvidia/cuda:13.5.1-devel-ubuntu26.04@sha256:4fcaea0ce0bf767a67ba2f7cb6be1f667692d8c90fbb68279fff2597ce305f62 AS toolchain

ARG CMAKE_BUILD_TYPE=Release

# The CUDA apt source is dropped before every apt-get update in this file: nothing installed
# here comes from it, and its index shipped malformed on 2026-09-16 (sections without a
# Package: header), which failed the build in both stages.
RUN { sed -i 's|archive.ubuntu.com|de.archive.ubuntu.com|g; s|security.ubuntu.com|de.archive.ubuntu.com|g' \
          /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true; } \
    && rm -f /etc/apt/sources.list.d/cuda*.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        g++ git ninja-build ca-certificates python3 wget ccache libcurl4-openssl-dev libjpeg-turbo8-dev \
    && wget -qO /tmp/cmake.sh https://github.com/Kitware/CMake/releases/download/v4.5.1/cmake-4.5.1-linux-x86_64.sh \
    && echo 'dfda9187d1ee3e95f77742365d9387aa7310c3da6ebdcaa793572cd5383cb043  /tmp/cmake.sh' | sha256sum -c - \
    && sh /tmp/cmake.sh --skip-license --prefix=/usr/local \
    && rm /tmp/cmake.sh \
    && rm -rf /var/lib/apt/lists/*

# Hint CMake's find_package(CUDAToolkit) at the toolkit (nvcc is already on PATH).
ENV CUDA_HOME=/usr/local/cuda

# Pre-clone third-party deps into their own layer. Only invalidated when the
# pins below change - code-only edits keep this layer cached, saving the
# FetchContent git-clone step (~30-60s) on every Docker rebuild.
# Pins are authoritative in cmake/imp-deps.cmake; `make build` injects them as
# --build-arg from that file. The defaults below keep a bare `docker build .`
# working and MUST match cmake/imp-deps.cmake.
# Fetched by COMMIT, not by tag (AUDIT_ARCH_2026 H-8): `git clone --branch` takes
# a mutable ref, so an upstream re-tag silently changed what this layer contains.
# GitHub serves a depth-1 fetch of any reachable SHA, so the pin costs nothing.
# The tag is carried only as the human label and lands in /deps/PINS.
ARG IMP_DEP_GOOGLETEST_TAG=v1.18.0
ARG IMP_DEP_HTTPLIB_TAG=v0.70.0
ARG IMP_DEP_NLOHMANN_JSON_TAG=v3.12.0
ARG IMP_DEP_PCRE2_TAG=pcre2-10.49
ARG IMP_DEP_GOOGLETEST_SHA=063de7e9578f82b369302001269680b4b1553359
ARG IMP_DEP_HTTPLIB_SHA=1f59c57662156cc07bd7638b68534d90b430dff1
ARG IMP_DEP_NLOHMANN_JSON_SHA=55f93686c01528224f448c19128836e7df245f72
ARG IMP_DEP_PCRE2_SHA=6f9d7c1373262c541324a16a358785b33ef116cf
RUN set -eu; \
    pin() { mkdir -p "$4"; git -C "$4" init -q; git -C "$4" fetch -q --depth=1 "$1" "$3"; \
            git -C "$4" checkout -q FETCH_HEAD; printf '%s %s %s\n' "$1" "$2" "$3" >> /deps/PINS; }; \
    pin https://github.com/google/googletest.git   ${IMP_DEP_GOOGLETEST_TAG}    ${IMP_DEP_GOOGLETEST_SHA}    /deps/googletest; \
    pin https://github.com/yhirose/cpp-httplib.git ${IMP_DEP_HTTPLIB_TAG}       ${IMP_DEP_HTTPLIB_SHA}       /deps/httplib; \
    pin https://github.com/nlohmann/json.git       ${IMP_DEP_NLOHMANN_JSON_TAG} ${IMP_DEP_NLOHMANN_JSON_SHA} /deps/json; \
    pin https://github.com/PCRE2Project/pcre2.git  ${IMP_DEP_PCRE2_TAG}         ${IMP_DEP_PCRE2_SHA}         /deps/pcre2

# clang-format + clang-tidy + clangd for `make format`, `make tidy`, `make refs`. Pin: scripts/install_llvm.sh.
FROM toolchain AS lint
COPY scripts/install_llvm.sh /tmp/install_llvm.sh
RUN bash /tmp/install_llvm.sh clang-format clang-tidy clangd \
    && rm -rf /var/lib/apt/lists/* /tmp/install_llvm.sh
# jq: tests/test_gate_liveness.sh runs GPU gate scripts against stubs.
RUN rm -f /etc/apt/sources.list.d/cuda*.list && apt-get update \
    && apt-get install -y --no-install-recommends jq curl && rm -rf /var/lib/apt/lists/*

FROM toolchain AS builder

WORKDIR /src
COPY . .

# Historical no-op kept as a guard: cmake/CompilerFlags.cmake pins
# -march=x86-64-v3 directly now. If a `-march=native` ever comes back, this
# rewrites it so the shipped image stays portable — and, just as importantly,
# so `make dev` (which does NOT run this) keeps producing identical codegen to
# the image. Two build paths that disagree on -march would silently confound
# every A/B measured on one and compared against the other.
RUN sed -i 's/-march=native/-march=x86-64-v3/g' cmake/CompilerFlags.cmake

ARG IMP_BUILD_TESTS=OFF
ARG IMP_BUILD_BENCH=OFF
ARG IMP_EXTRA_CMAKE=
# Recorded in imp-quantize export recipes (#2481); scripts/build_image.sh passes it.
ARG IMP_TREE_ID=
# ON keeps /src/build in the layer (scripts/coverage_server.sh needs the .gcno files).
# OFF drops it after the binaries are copied to /tmp: 312 of 476 MB per cached layer.
ARG IMP_KEEP_BUILD_DIR=OFF

# ccache in a BuildKit cache mount. Content-addressed: a hit is keyed on the
# preprocessed source, the flags and the compiler binary, so it IS the object a
# fresh compile would emit. The build dir is never cached (03a2cc19: a cache
# mount on /src/build let ninja reuse stale objects). The mount is not part of
# the layer key: an unchanged tree still resolves to a CACHED layer.
ENV CCACHE_DIR=/ccache CCACHE_MAXSIZE=2G
RUN --mount=type=cache,id=imp-ccache,target=/ccache \
    ccache -z \
    && cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        -DIMP_BUILD_TESTS=${IMP_BUILD_TESTS} \
        -DIMP_BUILD_BENCH=${IMP_BUILD_BENCH} \
        -DIMP_BUILD_TOOLS=ON \
        -DIMP_BUILD_SERVER=ON \
        -DIMP_TREE_ID=${IMP_TREE_ID} \
        ${IMP_EXTRA_CMAKE} \
        -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/deps/googletest \
        -DFETCHCONTENT_SOURCE_DIR_HTTPLIB=/deps/httplib \
        -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/json \
        -DFETCHCONTENT_SOURCE_DIR_PCRE2=/deps/pcre2 \
    && cmake --build build -j"$(bash scripts/build_jobs.sh)" \
    && ccache -s \
    && cp build/imp-server build/imp-cli /tmp/ \
    && ([ -f build/imp-quantize ] && cp build/imp-quantize /tmp/ || true) \
    && if [ -f build/imp-tests ]; then \
           cp build/imp-tests build/imp-tests-unit /tmp/ \
           && for b in test-core test-text test-compute test-attention test-bench \
                       test-quant test-kv test-moe-gdn test-e2e; do \
                  [ -f "build/$b" ] && cp "build/$b" /tmp/; \
              done; \
       fi \
    && ([ -f build/imp-bench ] && cp build/imp-bench /tmp/ || true) \
    && ([ -f build/test-gdn ] && cp build/test-gdn /tmp/ || true) \
    && if [ "${IMP_KEEP_BUILD_DIR}" != "ON" ]; then rm -rf build; fi

# Release tarball without Docker (roadmap row 55): `docker build --target bundle -o dist .`
# writes imp-<version>-linux-x86_64.tar.gz (+ .sha256); scripts/bundle_release.sh.
FROM builder AS bundle-build
RUN bash scripts/bundle_release.sh /dist /tmp/imp-server /tmp/imp-cli /tmp/imp-quantize /tmp/imp-bench

FROM scratch AS bundle
COPY --from=bundle-build /dist/*.tar.gz* /

# =============================================================================
# Stage 2: Minimal runtime image
# =============================================================================
# CUDA `base` (cudart only) + cuBLASLt from the toolchain stage: every binary links
# exactly libcudart.so.13 + libcublasLt.so.13 (ldd); `runtime` carried 2.1 GB of
# CUDA libs, 1.6 GB unused (cuFFT, cuSPARSE, cuSOLVER, NPP, nvrtc, ...).
FROM nvidia/cuda:13.5.1-base-ubuntu26.04@sha256:60d3d6ccdb4693d4d03ddbbfad23aa49a230f4fe9811010e5d60f889966a85c8

# OCI image metadata — GHCR renders org.opencontainers.image.description on the
# package page (https://github.com/kekzl/imp/pkgs/container/imp). Hardcoded here
# (not only via docker/metadata-action) so local builds carry it too.
LABEL org.opencontainers.image.title="imp" \
      org.opencontainers.image.description="LLM inference engine in C++/CUDA for NVIDIA Blackwell sm_120 (GeForce RTX 50 series, RTX PRO Blackwell). Native NVFP4 + GGUF, OpenAI/Anthropic-compatible server. Written entirely by Claude Code." \
      org.opencontainers.image.source="https://github.com/kekzl/imp" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0 AND MPL-2.0"

# Fingerprint of the tree + build args this image was built from (empty for a
# dirty tree). scripts/build_image.sh reads it back to skip a rebuild of the
# same tree.
ARG IMP_TREE_ID=
LABEL imp.tree="${IMP_TREE_ID}"

# curl and jq come from Ubuntu; the CUDA apt source is dropped first (see the toolchain stage).
# libcurl4t64 is linked by imp-server/imp-cli for hf:// fetches (src/model/hf_fetch.cpp).
# libjpeg-turbo8: JPEG decode bit-identical to Pillow (src/vision/image_decode.cpp, #2381).
# libssl3t64: https image_url (httplib SSLClient, HTTPLIB_REQUIRE_OPENSSL, #2429).
RUN rm -f /etc/apt/sources.list.d/cuda*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        curl \
        libcurl4t64 \
        libjpeg-turbo8 \
        libssl3t64 \
        jq \
    && rm -rf /var/lib/apt/lists/*

# The same bytes the binaries were linked against: cudart is re-copied too (identical
# today, guaranteed if the base and devel tags ever drift). ldconfig -n adds the
# SONAME links.
COPY --from=toolchain /usr/local/cuda/lib64/libcudart.so.13.* /usr/local/cuda/lib64/libcublasLt.so.13.* /usr/local/cuda/lib64/
RUN ldconfig -n /usr/local/cuda/lib64 && ldconfig

# Copy built binaries
COPY --from=builder /tmp/imp-server /usr/local/bin/imp-server
COPY --from=builder /tmp/imp-cli /usr/local/bin/imp-cli
# Apache-2.0 section 4(a): the licence text travels with every distribution
# (src/compute/nvfp4_quant_hw.cu is adapted from SageAttention).
COPY LICENSE THIRD_PARTY_LICENSES.md /usr/share/doc/imp/
COPY --from=builder /tmp/imp-quantiz[e] /usr/local/bin/
COPY --from=builder /tmp/imp-test[s] /usr/local/bin/
COPY --from=builder /tmp/imp-tests-uni[t] /usr/local/bin/
COPY --from=builder /tmp/test-cor[e] /usr/local/bin/
COPY --from=builder /tmp/test-tex[t] /usr/local/bin/
COPY --from=builder /tmp/test-comput[e] /usr/local/bin/
COPY --from=builder /tmp/test-attentio[n] /usr/local/bin/
COPY --from=builder /tmp/test-quan[t] /usr/local/bin/
COPY --from=builder /tmp/test-k[v] /usr/local/bin/
COPY --from=builder /tmp/test-moe-gd[n] /usr/local/bin/
COPY --from=builder /tmp/test-e2[e] /usr/local/bin/
COPY --from=builder /tmp/test-benc[h] /usr/local/bin/
COPY --from=builder /tmp/imp-benc[h] /usr/local/bin/
COPY --from=builder /tmp/test-gd[n] /usr/local/bin/
# Fixture files the test binaries read by absolute path (IMP_TEST_FIXTURES_DIR,
# CMakeLists.txt): the builder tree is /src, so the same path here.
COPY --from=builder /src/tests/fixtures /src/tests/fixtures

# Copy entrypoint
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
# Fails the build when any shipped binary misses a shared library.
RUN chmod +x /usr/local/bin/docker-entrypoint.sh \
    && for b in /usr/local/bin/imp-* /usr/local/bin/test-*; do \
           [ -f "$b" ] || continue; \
           if ldd "$b" | grep -q "not found"; then echo "missing lib: $b"; ldd "$b" | grep "not found"; exit 1; fi; \
       done

# Non-root user with write access to /models and to the cache directory.
#
# The cache dir must EXIST in the image and be owned by imp, even though nothing
# is shipped in it: Docker only copies ownership into a fresh named volume from
# a directory that is already there. Mounting a volume over a path the image
# does not create yields a root-owned mount that `imp` cannot write, which
# silently disables both caches that live here — the library-reserve
# measurement (A1.5) and the warm weight cache (#956). Measured: with the volume
# and without this line, "library reserve: could not write" and "Warm cache: not
# writable — skipping", i.e. mounting the volume was WORSE than not mounting it.
RUN useradd -m -s /bin/bash imp \
    && mkdir -p /models /home/imp/.cache/imp \
    && chown imp:imp /models \
    && chown -R imp:imp /home/imp/.cache

USER imp
WORKDIR /home/imp

# hf://org/repo downloads land in the mounted /models volume (HF cache layout), so a
# restart loads from disk. HUGGINGFACE_HUB_CACHE or HF_HOME at run time override it.
ENV HF_HOME=/models/huggingface

EXPOSE 8080
VOLUME /models

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -sf http://localhost:${IMP_PORT:-8080}/health || exit 1

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["imp-server"]
