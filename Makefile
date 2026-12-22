# imp test runner targets
# Usage: make test-unit, make test-gpu, make test-all, make bench

# Fail loudly: a failure anywhere in a piped recipe (e.g. `cmd | tee`) must
# propagate, never get masked by the exit code of the last pipe stage.
SHELL := bash
.SHELLFLAGS := -o pipefail -c

# One tag per worktree (scripts/image_tag.sh): main checkout imp:test, linked worktree
# imp:test-<dir>-<hash8>. Exported so scripts run from here use the same image.
ifeq ($(origin DOCKER_IMG),undefined)
DOCKER_IMG := $(shell bash scripts/image_tag.sh)
endif
IMP_TEST_IMG ?= $(DOCKER_IMG)
export DOCKER_IMG IMP_TEST_IMG
# Runner refuses an image whose imp.tree label is not this tree (IMP_ALLOW_FOREIGN_IMAGE=1).
IMG_CHECK = bash scripts/image_tag.sh check $(DOCKER_IMG)
# Every GPU container runs under scripts/gpu_lock.sh: refused while another worktree holds it.
GPU_LOCKED = bash scripts/gpu_lock.sh run "make $@" --
GPU_DOCKER = $(GPU_LOCKED) docker run --rm --gpus all
# Mount $(HOME)/models, not $(PWD)/models: the repo's models/ holds ABSOLUTE
# symlinks into $(HOME)/models, which dangle inside the container. Every path
# under $(PWD)/models therefore misses, and a missing model is a skip, so the
# whole model suite went silently green. test-vision already mounts $(HOME).
# Test runs keep ~/.cache/imp (warm weight cache, library reserve) in a named volume across --rm;
# not the compose imp-cache. bench/test-perf stay on BENCH_DOCKER_RUN (no volume): KV block
# counts differ by library-reserve state (docs/internals/BENCHMARKING.md, 716 blocks on Qwen3-8B).
IMP_TEST_CACHE_VOL ?= imp-test-cache
DOCKER_RUN = $(IMG_CHECK) && $(GPU_DOCKER) -v $(HOME)/models:/models \
             -v $(IMP_TEST_CACHE_VOL):/home/imp/.cache/imp $(DOCKER_IMG)
BENCH_DOCKER_RUN = $(IMG_CHECK) && $(GPU_DOCKER) -v $(HOME)/models:/models $(DOCKER_IMG)
BUILD_ARGS = --build-arg IMP_BUILD_TESTS=ON
# Dependency pins live once in cmake/imp-deps.cmake; inject them into the Docker
# build so the tags are not duplicated (bump that file only). Extraction is in a
# script — inlining the sed breaks make's $(shell ...) paren matching.
DEP_ARGS = $(shell scripts/dep_build_args.sh)

.PHONY: bench-serve bench-serve-mock chat-goldens jinja-parity kernel-resources kernel-resources-dump kernel-resources-update kernel-resources-stats check-ptx-fallback check-alloc-pairs alloc-pairs-list check-test-lanes check-dead-inline check-log-fatal check-alloc-interpose interpose-build bench-competitive check-deps check-deps-online roofline-measure roofline-pin roofline-regress build bundle test-unit test-gpu test-fast test-all test-e2e test-device-fault test-server test-vision test-quantize test-quantize-repro test-perf test-bench test-golden test-agents test-agents-external test-niah test-rerank test-embed bench bench-agentic check-gpu verify verify-fast verify-inkling vram-touch-audit verify-chunked verify-north-star gen-perf-baseline install-hooks lint-image format format-check tidy sanitize asan coverage

# Check that nothing else is using the GPU. Delegates to
# scripts/require_free_gpu.sh, the same guard the git hooks use, because
# OCCUPIED MEMORY is the tell and the process list is not: on WSL2 nvidia-smi
# shows no process for a container holding the card, so `--query-compute-apps`
# reports an idle GPU while a neighbour is measuring on it. This target used to
# ask exactly that blind question, and a co-tenant run on 2026-08-20 produced
# decode 30.39 tok/s against a 287.19 baseline with peak VRAM at 28259 MiB
# (WDDM spill), which reads as a catastrophic regression and was the host.
check-gpu:
	@scripts/require_free_gpu.sh "check-gpu"
	@GPU_UTIL=$$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1); \
	if [ "$$GPU_UTIL" -gt 5 ] 2>/dev/null; then \
		echo "WARNING: GPU utilization at $${GPU_UTIL}% — results may be noisy"; \
	fi; \
	echo "GPU is free (utilization: $${GPU_UTIL:-0}%)"

# Dependency-pin gate. Local builds run the OFFLINE half (Dockerfile ARG
# defaults vs cmake/imp-deps.cmake): it is instant and cannot fail because the
# network is down, which matters since the pre-commit hook reaches `build`
# through `test-gpu`. CI's Lint job runs it with --online, which additionally
# resolves every tag upstream -- that is the check that would have caught the
# CUTLASS `4.7.0` vs `v4.7.0` break before a cold cache did.
check-deps:
	@bash scripts/check_dep_pins.sh

check-deps-online:
	@bash scripts/check_dep_pins.sh --online

# scripts/build_image.sh skips the build when $(DOCKER_IMG) already carries
# this tree (label imp.tree); IMP_FORCE_BUILD=1 builds anyway.
build: check-deps
	@bash scripts/build_image.sh $(DOCKER_IMG) $(BUILD_ARGS) $(DEP_ARGS)

# Release tarball without Docker (scripts/bundle_release.sh): dist/imp-<version>-linux-x86_64.tar.gz.
bundle: check-deps
	docker build $(BUILD_ARGS) $(DEP_ARGS) --build-arg IMP_BUILD_BENCH=ON --target bundle -o dist .

# ---------------------------------------------------------------------------
# Fast inner loop (`make dev`) — incremental compile, seconds not minutes.
#
# `make build` copies the tree into an image and compiles from scratch every
# time: correct, reproducible, ~6 min cold and ~40 s from a warm ccache. That is
# the right gate before a PR and the wrong tool for iterating.
#
# `make dev` mounts the working tree into the toolchain image and runs ninja
# against a PERSISTENT build dir, so only what changed recompiles. After `make dev-clean`
# the ccache volume rebuilds all 673 steps in 7 s (645/645 hits) vs 334 s cold. Codegen is
# identical to the image build (both -march=x86-64-v3, same toolchain layers),
# so a dev binary is a valid thing to run tests against.
#
# NOT a replacement for `make build`:
#   - benchmarks and the perf gate run against the IMAGE, never build-dev/ —
#     an incremental tree is exactly where a stale object hides, and this repo
#     re-pins baselines off measured numbers.
#   - `make verify-fast` / CI build the image. Green here is not green there.
# Use it to compile, run unit tests and iterate; then `make build` once.
#
# build-dev/ is root-owned (container writes it) — remove via the dev-clean
# target, never `sudo` on the host.
DEV_IMG ?= imp:toolchain
DEV_DIR ?= build-dev
# ccache in a named volume, shared by all worktrees: content-addressed like the image's
# imp-ccache mount, so a hit is the object a fresh compile emits. build-dev/ stays uncached.
DEV_CCACHE_VOL ?= imp-dev-ccache
DEV_CCACHE_SIZE ?= 2G
DEV_RUN = docker run --rm -v $(PWD):/src -w /src -v $(DEV_CCACHE_VOL):/ccache \
          -e CCACHE_DIR=/ccache -e CCACHE_MAXSIZE=$(DEV_CCACHE_SIZE) $(DEV_IMG)
# Python tools never run on the host: plain python3 inside a container or CI, else $(PY_IMG).
PY_IMG ?= python:3.13-slim
ifneq ($(wildcard /.dockerenv)$(GITHUB_ACTIONS),)
PY_RUN = python3
else
PY_RUN = docker run --rm -i -u $(shell id -u):$(shell id -g) --network host -v $(PWD):/src -w /src --entrypoint python3 $(PY_IMG)
endif
DEV_CMAKE_ARGS = -DCMAKE_BUILD_TYPE=Release -DIMP_BUILD_TESTS=ON -DIMP_BUILD_TOOLS=ON \
                 -DIMP_BUILD_SERVER=ON \
                 -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
                 -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
                 -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/deps/googletest \
                 -DFETCHCONTENT_SOURCE_DIR_HTTPLIB=/deps/httplib \
                 -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/json \
                 -DFETCHCONTENT_SOURCE_DIR_PCRE2=/deps/pcre2

.PHONY: dev dev-image dev-test dev-clean test-spec-fidelity test-hybrid-restore

# Toolchain-only image (compiler + pinned deps, no source). Always re-runs
# rather than guarding on `docker image inspect`: fully cached this costs ~1 s,
# and the guard would silently keep a stale toolchain after a dependency-pin
# bump — the exact class of "green build, wrong inputs" this repo keeps paying
# for elsewhere.
dev-image:
	@docker build $(DEP_ARGS) --target toolchain -t $(DEV_IMG) . >/dev/null

# Incremental build. `cmake -B` on an existing dir is a fast reconfigure, so
# this is safe to run every time.
dev: dev-image
	$(DEV_RUN) bash -c 'cmake -B $(DEV_DIR) -G Ninja $(DEV_CMAKE_ARGS) >/dev/null \
	  && cmake --build $(DEV_DIR) -j$$(nproc)'

# CPU unit lane against the dev build. Mirrors what CI's `ctest -L unit` runs,
# so a failure here is a real failure there — but the reverse does not hold
# (CI builds the image from a clean tree).
dev-test: dev
	$(DEV_RUN) ctest --test-dir $(DEV_DIR) -L unit --output-on-failure

# Invariant I2 has a gate now. -DIMP_ALLOC_INTERPOSE=ON is a measurement build
# (--wrap on the CUDA allocators), so it gets its own build dir and never
# stands in for the shipping image - never benchmark it (AUDIT G16).
INTERPOSE_DIR ?= build-interpose
interpose-build: dev-image
	$(DEV_RUN) bash -c 'cmake -B $(INTERPOSE_DIR) -G Ninja $(DEV_CMAKE_ARGS) \
	  -DIMP_ALLOC_INTERPOSE=ON >/dev/null \
	  && cmake --build $(INTERPOSE_DIR) --target imp-server -j$$(nproc)'
check-alloc-interpose: interpose-build
	bash scripts/check_alloc_interpose.sh
# verify / verify-fast run it as their I2 row (scripts/verify.sh); IMP_VERIFY_SKIP_INTERPOSE=1 skips build and row.
VERIFY_INTERPOSE = $(if $(filter 1,$(IMP_VERIFY_SKIP_INTERPOSE)),,interpose-build)

dev-clean:
	docker run --rm -v $(PWD):/src -w /src $(DEV_IMG) rm -rf $(DEV_DIR)

# Unit tests: CPU-only, no GPU, no model, < 5s
# Mirrors `ctest -L unit`. Filter is sourced from CMakeLists.txt (_unit_e2e_filter).
test-unit: build
	$(DOCKER_RUN) imp-tests-unit

# GPU tests: everything including CUDA kernels. ~4-5 min without models —
# 7 of 8 binaries finish in <11s, but test-attention alone is ~241s (the
# paged-/crosspath-oracle sweeps, TEST_AUDIT (retired) §8). The old "<30s" note was
# stale.
test-gpu: build
	@$(GPU_LOCKED) $(MAKE) --no-print-directory test-gpu-suite

.PHONY: test-gpu-suite
# The suite body; test-gpu holds the GPU lock across all three runs.
test-gpu-suite:
	@# The 9 model suites below read /models defaults here and run again, with their own
	@# checkpoints, in the make test-e2e groups (448.75 s per run, TEST_SUITE_AUDIT P3): test-e2e
	@# runs them, test-gpu does not.
	$(DOCKER_RUN) imp-tests --gtest_filter="-ServingSignalsTest.*:MtpGreedyIdentityTest.*:SpecCaptureFidelityTest.*:BatchInvarianceTest.*:MtpQwen4ExpReference.*:DegenerationTest.*:DSparkDrafterTest.*:DFlashDrafterTest.*:DeviceFaultSignalTest.*"
	@# #1575: DetEvalE2ETest is the only end-to-end determinism gate in the
	@# tree, and it takes its GTEST_SKIP branch unless a model env var is set.
	@# DOCKER_RUN carries none, so the pre-commit hook's "full suite" stage ran
	@# it as a skip - the gate existed and never executed. It runs here
	@# explicitly, with only the two variables it needs, rather than handing
	@# test-gpu the whole model battery.
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL=/models/Qwen3-8B-NVFP4-cortecs \
		-e IMP_TEST_MOE_MODEL=$(MOE_MODEL) \
		$(DOCKER_IMG) imp-tests --gtest_filter="*DetEvalE2ETest*"
	@# Same shape as the line above: the Qwen3.8 tokenizer parity battery skips
	@# unless IMP_TEST_MODEL_QWEN38 is set, and nothing else sets it. It needs no
	@# GPU (it reads tokenizer.json only, ~0.4 s), but it needs the models mount,
	@# so this is where it can actually run. A set-but-wrong path FAILS rather
	@# than skipping. The suite lives in test-e2e: this line named test-text
	@# until 2026-09-05 and ran "0 tests, PASSED" on every commit
	@# (AUDIT_ARCH_2026 I-7; guard_makefile_filters now pins every filter here).
	docker run --rm -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_QWEN38=/models/Qwen3.8-27B-NVFP4-vllm \
		$(DOCKER_IMG) test-e2e --gtest_filter="*Qwen38TokenizerParity*"
	@# Same shape again for the Kimi tiktoken parity battery (4 tests, reads tiktoken.model
	@# and tokenizer_config.json only): set by no target until 2026-11-24 (X-1).
	docker run --rm -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_KIMI=/models/Kimi-Linear-48B-A3B-Instruct-nvfp4 \
		$(DOCKER_IMG) test-e2e --gtest_filter="KimiTiktokenParityTest.*"
	@# Qwen4 chat ids vs encoding_qwen4.py (tokenizer-compat/ + tokenizer_config.json only).
	docker run --rm -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_QWEN4=/models/Qwen4-35B-A3B-NVFP4 \
		$(DOCKER_IMG) test-e2e --gtest_filter="Qwen4ChatParity.*"
	@# Everything else that reads IMP_TEST_MODEL* skips here by design: this
	@# target carries no model env (DOCKER_RUN has none), so "full suite" means
	@# every macro, not every checkpoint. The model battery is `make test-e2e`
	@# (AUDIT_ARCH_2026 I-8: three checkpoints in one process hit the VRAM
	@# ceiling, TEST_INVENTORY.md section 5, so they are not added here).

# Stage 3 — the SERVER stage (local, GPU-only). Boots a real imp-server against
# a live model and GATES on the OpenAI+Anthropic wire batteries (endpoints,
# robustness #712, logprobs, /v1/messages stream, embed/chat interleave,
# 0-token #710). CI has no GPU runner, so this is the only place handlers.cpp /
# batching_engine run end-to-end. See the script header for env knobs.
test-server: build
	$(GPU_LOCKED) bash scripts/test_server.sh

# Measured gcov line coverage of tools/imp-server/ over an end-to-end GPU run
# (builds an instrumented imp-server, drives every endpoint + the manual server
# batteries, reports coverage). Needs a GPU + a local model. See the script header.
coverage:
	bash scripts/coverage_server.sh

# Fast: unit tests only (no Docker GPU needed if built already)
test-fast: test-unit

# All tests including standalone GDN kernel test
test-all: build
	$(DOCKER_RUN) imp-tests
	$(DOCKER_RUN) test-gdn

# E2E model tests: load real models, generate, verify output
# Uses Qwen3-8B NVFP4 (dense) + Qwen3.8-27B NVFP4 (GDN hybrid) + Gemma-4-26B-A4B NVFP4 (MoE), SafeTensors only
#
# IMP_TEST_MOE_MODEL drives the deterministic-mode suite. It was set in exactly
# one place — tests/.env.test, which nothing sources — so DetEvalE2ETest skipped
# on every invocation the repo knew how to launch, from #542 until #1299 found
# it red (escape class E3). Setting it here is what makes that suite runnable.
# Override with `make test-e2e MOE_MODEL=/models/<other>`. A path that is not
# there FAILS rather than skips: this line always sets the variable, so a name
# that is not in the container is a misconfiguration, not a missing
# prerequisite. Unset is still a skip - that, not a wrong path, is what kept the
# suite dead until #1299.
# NOTE: the *DetEvalE2ETest* form is required — it is a TEST_P suite, so
# `DetEvalE2ETest.*` matches nothing and gtest calls that PASSED.
# guard_det_suite_filter (CMakeLists.txt, unit lane) holds both to that.
MOE_MODEL ?= /models/Gemma-4-26B-A4B-it-NVFP4
HYBRID_RESTORE_RUN = $(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL=/models/Qwen3.8-27B-NVFP4-vllm \
		-e IMP_TEST_MODEL_GDN=/models/Qwen3.8-27B-NVFP4-vllm \
		$(DOCKER_IMG) test-e2e --gtest_filter="PrefixCacheE2ETest.HybridSnapshotRestoreMatchesFresh:PrefixCacheE2ETest.HybridInPassSnapshotMatchesSplit:PrefixCacheE2ETest.HybridTranscriptRestoreContinuesAtReplyEnd:PrefixCacheE2ETest.HybridInPassRestoreWithinNumerics:PrefixCacheE2ETest.HybridSplitRestoreFirstStepExact:GdnGraphBucketTest.*:*HybridRestoreChainTest*:HybridBatchedDecodeTest.*:CancelLifecycleHybridTest.*:HybridSharedScoreTest.*"
# The hybrid group of test-e2e alone: scripts/check-release.sh runs it (red 2026-10-04 to #2820 unblocked).
test-hybrid-restore: build
	$(HYBRID_RESTORE_RUN)
# Every group runs even after a red one: the first red line used to end the target and hide the three
# groups after it (#3188). The target fails at the end and names the red groups.
E2E_FAILED = /tmp/imp-test-e2e-failed.$(shell id -u)
# D-1 device-fault contract (DeviceFaultSignalTest): the child writes through a null pointer, a real MMU
# fault the kernel logs as Xid 31 on the GPU the desktop runs on. Opt-in: no other target runs it.
test-device-fault: build
	$(GPU_DOCKER) -v $(HOME)/models:/models -e IMP_TEST_MODEL=/models/Qwen3-8B-NVFP4-cortecs \
		-e IMP_TEST_DEVICE_FAULT=1 $(DOCKER_IMG) test-e2e --gtest_filter="DeviceFaultSignalTest.*"
	$(GPU_DOCKER) -e IMP_TEST_DEVICE_FAULT=1 $(DOCKER_IMG) test-compute --gtest_filter="CudaFaultSignalTest.*"

test-e2e: build
	@: > $(E2E_FAILED)
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL=/models/Qwen3-8B-NVFP4-cortecs \
		-e IMP_TEST_MODEL_GDN=/models/Qwen3.8-27B-NVFP4-vllm \
		-e IMP_TEST_MODEL_GEMMA4_NVFP4=/models/Gemma-4-26B-A4B-it-NVFP4 \
		-e IMP_TEST_MODEL_GEMMA4=/models/Gemma-4-26B-A4B-it-NVFP4 \
		-e IMP_TEST_MOE_MODEL=$(MOE_MODEL) \
		-e IMP_TEST_MODEL_MODELOPT_CODER=/models/Qwen3-Coder-30B-A3B-Instruct-FP4 \
		-e IMP_TEST_MODEL_SSM=/models/Nemotron-3-Nano-30B-A3B-NVFP4 \
		-e IMP_TEST_MODEL_NVFP4_MOE=/models/Qwen3-30B-A3B-NVFP4-Modelopt \
		$(DOCKER_IMG) imp-tests --gtest_filter="PrimaryModelTest.*:GDNModelTest.*:EndToEndModelTest.*:Gemma4ModelTest.*:Gemma4GraphsTest.*:Gemma4SafeTensorsTest.*:SpecCaptureFidelityTest.*:ServingSignalsTest.*:SamplerRowBansTest.*:*DetEvalE2ETest*:*MoePrefixHitE2ETest*:Mamba2BatchedDecodeTest.*:DecodeGraphCtxGrowthTest.*:PromptLogprobsE2ETest.*" \
		|| echo model-battery >> $(E2E_FAILED)
	@# The greedy regression locks, the degeneration battery, the prefix-cache
	@# equivalence and the tokenizer/tensor-kind parity suites ran from NO
	@# target until 2026-09-05 (AUDIT_ARCH_2026 I-1 = D-3): the filter above
	@# never named them, and the lock table (tests/refs/e2e_greedy_locks.h) has
	@# rows per checkpoint. Own container, own checkpoint (the NVFP4 SafeTensors
	@# one, the loader + RoPE path the #503 class shipped prompt-blind on).
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL=/models/Qwen3-8B-NVFP4-cortecs \
		-e IMP_TEST_TOKENIZER_QWEN3=/models/Qwen3-8B-NVFP4-cortecs \
		-e IMP_TEST_FIM_TOKENIZER=/models/Qwen3-Coder-30B-A3B-Instruct-FP4 \
		-e IMP_TEST_NOFIM_TOKENIZER=/models/Gemma-4-26B-A4B-it-NVFP4 \
		-e IMP_TEST_GEMMA4_E4B_TOKENIZER=/models/gemma-4-E4B-it \
		$(DOCKER_IMG) test-e2e --gtest_filter="GreedyLockTest.*:DegenerationTest.*:PrefixCacheE2ETest.*:TokenizerCompatTest.*:CancelLifecycleTest.*:CandidateTokenGuardTest.*:FimRealTokenizer.*:Gemma4vPromptTokens.*" \
		|| echo locks-degeneration-prefix >> $(E2E_FAILED)
	@# The hybrid recurrent paths: the snapshot restore and the decode-graph
	@# buckets. Both skip on a dense checkpoint, and every line above loads a
	@# dense one, so without this container they run from NO target - the
	@# AUDIT_ARCH_2026 I-1 escape class again. Own container, GDN checkpoint.
	@# HybridSnapshotRestoreMatchesFresh needs a prompt past 512 tokens and
	@# asserts that rather than skipping, so a wrong checkpoint fails here.
	@# HybridRestoreChainTest is a TEST_P suite: the *...* form is required
	@# (tests/CLAUDE.md - a bare Suite.* on a TEST_P matches nothing and gtest
	@# calls that PASSED). It chains 30 restores against a cold prefill of the
	@# same prompt and compares the recurrent slab, not the tokens.
	$(HYBRID_RESTORE_RUN) || echo hybrid-restore >> $(E2E_FAILED)
	@# The batch-invariance instrument (AUDIT_ARCH_2026 D-2): teacher-forced
	@# M=1 vs M=32 on a DENSE native-NVFP4 checkpoint, own container because it
	@# needs ~14 GiB free and its own deterministic-mode process state.
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_NVFP4=$(BATCH_INVARIANCE_MODEL) \
		-e IMP_TEST_MODEL_FP8=$(BATCH_INVARIANCE_FP8_MODEL) \
		$(DOCKER_IMG) test-e2e --gtest_filter="BatchInvarianceTest.*" \
		|| echo batch-invariance >> $(E2E_FAILED)
	@# The three groups below ran from NO target until 2026-11-24: the AUDIT_ARCH_2026 I-1
	@# escape class a third time (AUDIT_ARCH_2026_11_24 X-1), 16 model variables set nowhere.
	@# tools/check_test_model_env.py now fails a variable read under tests/ that no target sets.
	@# Inkling lives in test-compute: one process, one 17.61 GiB load (tests/inkling_fixture.h), a test
	@# with its own load fails here. 8 of its 30 model tests need the checkpoint alone; 22 also
	@# need the transformers reference dumps, which are not in the model store: pass
	@# INKLING_ORACLE=<dir> (21 tests, tools/analysis/inkling_parity_oracle.py: {sky,paris}_* text dumps,
	@# vis_{a,b}_{rgb,features}.npy for InklingVisionParity) and INKLING_KLD=<dir> (1 test,
	@# tools/analysis/inkling_kld_oracle.py).
	@# 5 kernel tests (InklingAttnPaged, InklingDecode, InklingAttention, InklingPrefill) need neither.
	@[ -n "$(INKLING_ORACLE)" ] || echo "test-e2e: inkling: INKLING_ORACLE unset, 21 of 30 model tests SKIP"
	@[ -n "$(INKLING_KLD)" ] || echo "test-e2e: inkling: INKLING_KLD unset, InklingQuality SKIPS"
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_INKLING=$(INKLING_MODEL) \
		$(if $(INKLING_ORACLE),-v $(INKLING_ORACLE):/inkling_oracle:ro -e IMP_TEST_INKLING_ORACLE=/inkling_oracle) \
		$(if $(INKLING_KLD),-v $(INKLING_KLD):/inkling_kld:ro -e IMP_TEST_INKLING_KLD=/inkling_kld) \
		$(DOCKER_IMG) test-compute --gtest_filter="InklingDraftModel.*:*InklingParity*:InklingRewind.*:InklingCrossSlot.*:InklingLookahead.*:InklingVisionParity.*:InklingPrefill.*:InklingQuality.*:InklingServePath.*:InklingPagedKv.*:InklingAttnPaged.*:InklingDecode.*:InklingAttention.*:InklingLora.*:InklingPhraseRewind.*:InklingSlotBatch.*" \
		|| echo inkling >> $(E2E_FAILED)
	@# MTP greedy identity on the hybrid checkpoint: two 20 GiB loads back to back, and the
	@# suite skips below 24000 MiB free, so it gets a fresh process (free VRAM only falls).
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_MTP=/models/Qwen3.8-27B-NVFP4-vllm \
		$(DOCKER_IMG) test-e2e --gtest_filter="MtpGreedyIdentityTest.MtpDoesNotChange*:MtpGreedyIdentityTest.NgramDoesNotChangeGreedyTokensHybrid" \
		|| echo mtp-identity >> $(E2E_FAILED)
	@# Block drafters on the dense 8B target (12000 MiB precondition), plus the two MTP head
	@# checks that read tensors without loading a model.
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_DSPARK_TARGET=/models/Qwen3-8B-NVFP4-cortecs \
		-e IMP_TEST_MODEL_DSPARK=/models/dflash_qwen3_8b_block7 \
		-e IMP_TEST_MODEL_DFLASH=/models/Qwen3-8B-DFlash-b16 \
		-e IMP_TEST_MODEL_DFLASH2=/models/Qwen4-35B-A3B-Dflash2 \
		-e IMP_TEST_MODEL_DFLASH2_TARGET=/models/Qwen4-35B-A3B-NVFP4 \
		-e IMP_TEST_MODEL_DFLASH2_NVFP4=/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
		-e IMP_TEST_MODEL_DFLASH2_NVFP4_TARGET=/models/Muse-Glimmer-1.5-30B-NVFP4 \
		-e IMP_TEST_MODEL_MTP_QWEN4EXP=/models/Qwen3.8-Flash-Next-NVFP4 \
		-e IMP_MTP_MODEL=/models/Qwen3.8-27B-NVFP4-vllm \
		$(DOCKER_IMG) test-e2e --gtest_filter="DSparkDrafterTest.*:DFlashDrafterTest.*:DFlash2DrafterTest.*:MtpGreedyIdentityTest.NgramDoesNotChangeGreedyTokensDense:MtpGreedyIdentityTest.DSparkDoesNotChangeGreedyTokens:MtpGreedyIdentityTest.DFlashDoesNotChangeGreedyTokens:MtpQwen4ExpReference.*:MtpProbe.FindsTheHeadInARealCheckpoint" \
		|| echo drafters >> $(E2E_FAILED)
	@if [ -s $(E2E_FAILED) ]; then echo "test-e2e: FAIL, red group(s): $$(tr '\n' ' ' < $(E2E_FAILED))"; exit 1; fi
	@echo "test-e2e: PASS, 7 groups green"

BATCH_INVARIANCE_MODEL ?= /models/Qwen3-14B-NVFP4
BATCH_INVARIANCE_FP8_MODEL ?= /models/Qwen3-8B-FP8
INKLING_MODEL ?= /models/Inkling-2-Mini
# Host directories with the Inkling reference dumps; empty = the tests that need them skip.
INKLING_ORACLE ?=
INKLING_KLD ?=

# Speculative capture fidelity (gate 3). Its own container because the check
# runs a second full forward per verify step against a 20 GiB checkpoint: after
# the model battery has loaded anything, a 32 GiB card has ~15.7 GiB free and the
# case skips on its VRAM precondition, the same way MtpForwardTest does. ~70 s.
#   IMP_TEST_MODEL_SPEC_FIDELITY=<dir>  point it at another checkpoint; a
#   nemotron_h one is expected to FAIL (13.4 % of replays disagree, see
#   docs/LIMITATIONS.md).
test-spec-fidelity: build
	$(GPU_DOCKER) -v $(HOME)/models:/models \
		-e IMP_TEST_MODEL_SPEC_FIDELITY=$(SPEC_FIDELITY_MODEL) \
		-e IMP_TEST_SPEC_FIDELITY_SET=$(SPEC_FIDELITY_SET) \
		$(DOCKER_IMG) test-e2e --gtest_filter="SpecCaptureFidelityTest.CachedGraphMatchesEagerForward"

SPEC_FIDELITY_MODEL ?= /models/Qwen3.8-27B-NVFP4-vllm
# Comma-separated runtime overrides, e.g. moe.force_host_experts=40 (Qwen4-35B-A3B: experts fill the card).
SPEC_FIDELITY_SET ?=

# imp-quantize round trip (AUDIT_ARCH_2026 I-6): BF16 SafeTensors -> NVFP4
# with the shipped tool, loaded back through imp-cli, one greedy answer.
# Opt-in like test-server. Without $(HOME)/models/Qwen3-0.6B both print SKIP and exit 77 (red);
# IMP_ALLOW_SKIP=1 makes that SKIP exit 0.
test-quantize-repro: build
	IMP_TEST_IMG=$(DOCKER_IMG) $(GPU_LOCKED) bash scripts/test_quantize_repro.sh

test-quantize: build
	IMP_TEST_IMG=$(DOCKER_IMG) $(GPU_LOCKED) bash scripts/test_quantize.sh

# Vision GPU golden (R9 / #583): SigLIP + gemma4v encoder + projector tail.
# Mounts $(HOME)/models (symlink targets resolve) + the committed fixture.
# Set IMP_VISION_GOLDEN_DUMP=1 to regenerate goldens instead of asserting.
test-vision: build
	@# VisionGolden needs IMP_TEST_MMPROJ / IMP_TEST_MMPROJ_GEMMA4 (mmproj GGUFs, deleted
	@# 2026-10-30): it skips here; pass them with -e to run it against your own files.
	$(GPU_DOCKER) -v $(HOME)/models:/models -v $(PWD)/tests/fixtures:/fixtures \
		-e IMP_VISION_TEST_IMAGE=/fixtures/vision_test_64.png \
		-e IMP_VISION_GOLDEN_DUMP=$(IMP_VISION_GOLDEN_DUMP) \
		$(DOCKER_IMG) imp-tests --gtest_filter="VisionGolden.*"
	@# Qwen3VLPipelineTest was runnable from no target at all: its env var was
	@# set nowhere, and it resolves the fixture RELATIVELY, so it needs the repo
	@# mounted as the working directory (the image ships no tests/). Until this
	@# line existed, "Qwen3-VL runs end to end" rested on one manual run.
	$(GPU_DOCKER) -v $(HOME)/models:/models -v $(PWD):/work -w /work \
		-e IMP_TEST_MODEL_QWEN3VL=/models/Qwen3-VL-4B-Instruct \
		-e IMP_TEST_IMAGE_ALT=/work/tests/fixtures/vision_test_green_bar.png \
		$(DOCKER_IMG) test-e2e --gtest_filter="*Qwen3VLPipeline*:MropeDecodeGraphTest.*"
	@# Video: 8 client frames through imp-cli and imp-server, both answers must name a red panda.
	$(GPU_LOCKED) bash tools/qwen3vl_video_fixture/red_panda_e2e.sh $(DOCKER_IMG)
	@# InternVL3.5: encoder per stage vs HF FP32, then bus/cat/pizza through imp-cli and imp-server.
	$(GPU_DOCKER) -v $(HOME)/models:/models -e IMP_TEST_MODEL_INTERNVL=/models/InternVL3_5-2B-HF \
		-e IMP_TEST_IMAGE_CAT=/models/gemma-3-4b-vl/test_cat_pil.png \
		-e IMP_TEST_IMAGE_CAT_JPG=/models/gemma-3-4b-vl/test_cat.jpg $(DOCKER_IMG) test-e2e --gtest_filter="InternVLEncoder.*"
	$(GPU_LOCKED) bash tools/internvl_fixture/internvl_e2e.sh $(DOCKER_IMG)
	@# Gemma-4-26B-A4B NVFP4: SafeTensors tower vs HF fp32 (tests/fixtures/gemma4v), then 9 image requests (one 1024 x 576) + sight check.
	$(GPU_DOCKER) -v $(HOME)/models:/models -e IMP_TEST_MODEL_GEMMA4_NVFP4=/models/Gemma-4-26B-A4B-it-NVFP4 \
		$(DOCKER_IMG) test-e2e --gtest_filter="Gemma4vVisionSafeTensors.*"
	@# gemma-4-E4B-it: the clipped-linear tower (use_clipped_linears) vs HF fp32 (tests/fixtures/gemma4v_e4b), then the same e2e.
	$(GPU_DOCKER) -v $(HOME)/models:/models -e IMP_TEST_MODEL_GEMMA4_NVFP4=/models/gemma-4-E4B-it \
		-e IMP_TEST_GEMMA4V_REF_DIR=/src/tests/fixtures/gemma4v_e4b $(DOCKER_IMG) test-e2e --gtest_filter="Gemma4vVisionSafeTensors.*"
	$(GPU_LOCKED) bash tools/gemma4v_fixture/gemma4v_e2e.sh $(DOCKER_IMG)
	IMP_E2E_MODEL=gemma-4-E4B-it $(GPU_LOCKED) bash tools/gemma4v_fixture/gemma4v_e2e.sh $(DOCKER_IMG)
	@# Muse-Glimmer-1.5-30B: MXFP8 + NVFP4 tower vs the FP32 CPU reference (tests/fixtures/muse_vision).
	$(GPU_DOCKER) -v $(HOME)/models:/models -v $(PWD)/tests/fixtures:/src/tests/fixtures \
		-e IMP_TEST_MODEL_MUSE_GLIMMER=/models/Muse-Glimmer-1.5-30B-NVFP4 $(DOCKER_IMG) test-e2e --gtest_filter="MuseVision.*"

# Full benchmark suite: all baseline models (requires GPU to be free)
bench: build check-gpu
	@echo "=== imp benchmark suite (RTX 5090) ==="
	@echo ""
	@echo "--- Qwen3-8B NVFP4 ---"
	$(BENCH_DOCKER_RUN) imp-cli --model /models/Qwen3-8B-NVFP4-cortecs --bench --bench-pp 512 --bench-reps 5 --max-tokens 256 --temperature 0
	@echo ""
	@echo "--- Qwen3-14B NVFP4 ---"
	$(BENCH_DOCKER_RUN) imp-cli --model /models/Qwen3-14B-NVFP4 --bench --bench-pp 512 --bench-reps 5 --max-tokens 256 --temperature 0
	@echo ""
	@# GDN coverage moved from Qwen3.5-4B-Q8_0 to the mxfp4 checkpoint: the Q8_0
	@# one is not on this host, and it is the mxfp4 that the E2E battery already
	@# drives (IMP_TEST_MODEL_GDN). The label follows the file, because a
	@# different quant is a different measurement. Consequence, stated rather
	@# than hidden: the Qwen3.5-4B/9B Q8_0 rows in docs/performance.md were
	@# measured on checkpoints this target can no longer reproduce.
	@echo "--- Qwen3.8-27B GDN NVFP4 ---"
	$(BENCH_DOCKER_RUN) imp-cli --model /models/Qwen3.8-27B-NVFP4-vllm --bench --bench-pp 512 --bench-reps 5 --max-tokens 256 --temperature 0
	@# Dropped: Qwen3.5-9B GDN Q8_0 (no 9B checkpoint of any quant on this host)
	@# and Qwen3-4B MXFP4 (qwen3-4b-instruct-2507-mxfp4.gguf is not here either).
	@# Both were dead paths, and each recipe line aborts the target, so `make
	@# bench` died at the first of them and never reached the MXFP4 line at all.

# Single model benchmark (quick check), then the kernel timing module.
test-perf: build check-gpu
	$(BENCH_DOCKER_RUN) imp-cli --model /models/Qwen3-8B-NVFP4-cortecs --bench --bench-pp 512 --bench-reps 5 --max-tokens 256 --temperature 0
	$(BENCH_DOCKER_RUN) test-bench

# Kernel timing, probe and bandwidth-floor cases (test-bench, TEST_SUITE_AUDIT P1/P2): the floors
# assert wall-clock bounds, so they run only here, on a quiet card, not in make test-gpu.
test-bench: build check-gpu
	$(BENCH_DOCKER_RUN) test-bench

# Agentic benchmarks: boot a real imp-server and drive the two agent-shaped
# harnesses — concurrency TTFT/ITL (agent_bench.py) and growing-transcript
# per-turn TTFT with prefix cache on/off (agent_replay_bench.py). The metrics a
# coding agent actually feels (see docs/GOAL.md "Agentic surface"). Override the
# model with MODEL=<name-under-$HOME/models>.
AGENTIC_MODEL ?= Qwen3-8B-NVFP4-cortecs
bench-competitive: build check-gpu
	@echo "Competitive decode sweep vs vLLM on SafeTensors heroes (image pinned by digest in the script)"
	bash scripts/bench_competitive.sh

# agent_bench.py and agent_replay_bench.py shell out to curl: python:3.13-slim has none, imp:lint has.
bench-agentic: PY_IMG = $(LINT_IMG)
bench-agentic: build check-gpu lint-image
	@echo "=== imp agentic bench (RTX 5090) — model=$(AGENTIC_MODEL) ==="
	@docker rm -f imp-agentic-bench >/dev/null 2>&1 || true
	@docker run -d --name imp-agentic-bench --gpus all -p 8080:8080 \
		-v $(HOME)/models:/models $(DOCKER_IMG) \
		imp-server --host 0.0.0.0 --model /models/$(AGENTIC_MODEL) >/dev/null
	@echo "waiting for server..."; \
	for i in $$(seq 1 90); do curl -sf http://localhost:8080/health >/dev/null 2>&1 && break; sleep 2; done; \
	trap 'docker rm -f imp-agentic-bench >/dev/null 2>&1' EXIT; \
	echo "--- concurrency TTFT/ITL ---"; \
	$(PY_RUN) tools/agent_bench.py --url http://localhost:8080 --model $(AGENTIC_MODEL) --concurrency 1,4,16; \
	echo "--- multi-turn replay ---"; \
	$(PY_RUN) tools/agent_replay_bench.py --url http://localhost:8080 --model $(AGENTIC_MODEL) --turns 16

# Server-level serving benchmark (#2202): imp-server in Docker, streaming concurrency sweep,
# results/bench_serve_<sha>_<model>.json + table. Usage:
#   make bench-serve MODEL=Qwen3-8B-NVFP4-cortecs CONC="1 8 32" [PROMPT_LEN=128 OUT_LEN=128 N=64]
# bench-serve-mock runs the same harness against tests/api/mock_server.py (no GPU, no image).
bench-serve: build check-gpu
	@test -n "$(MODEL)" || { echo "bench-serve: MODEL=<file under ~/models> required"; exit 2; }
	$(GPU_LOCKED) env IMG=$(DOCKER_IMG) MODEL="$(MODEL)" CONC="$(CONC)" PROMPT_LEN="$(PROMPT_LEN)" \
		OUT_LEN="$(OUT_LEN)" N="$(N)" bash scripts/bench_serve.sh

bench-serve-mock:
	CONC="$(or $(CONC),1 4)" PROMPT_LEN="$(PROMPT_LEN)" OUT_LEN="$(OUT_LEN)" N="$(N)" \
		bash scripts/bench_serve.sh --mock

# Agent-harness E2E battery (#1007): boots a real imp-server and drives the
# wire patterns real agent harnesses generate — multi-turn tool loops in the
# Anthropic (/v1/messages), OpenAI chat and /v1/responses dialects, with
# cache_control reuse, FSM-enforced tool_choice and streaming delta assembly.
# Gates on every check (exit 1 on failure). GPU + local model, like test-server.
test-agents: build check-gpu
	@echo "=== imp agent-loop battery — model=$(AGENTIC_MODEL) ==="
	@docker rm -f imp-agent-suite >/dev/null 2>&1 || true
	@docker run -d --name imp-agent-suite --gpus all -p 8080:8080 \
		-v $(HOME)/models:/models $(DOCKER_IMG) \
		imp-server --host 0.0.0.0 --model /models/$(AGENTIC_MODEL) >/dev/null
	@echo "waiting for server..."; \
	for i in $$(seq 1 90); do curl -sf http://localhost:8080/health >/dev/null 2>&1 && break; sleep 2; done; \
	trap 'docker rm -f imp-agent-suite >/dev/null 2>&1' EXIT; \
	echo "--- stage 1: wire-conformance (forced flows, 3 dialects) ---"; \
	$(PY_RUN) tools/analysis/agent_loop_suite.py --url http://localhost:8080; \
	echo "--- stage 2: real model-driven loop (auto tool_choice, real tools) ---"; \
	$(PY_RUN) tools/analysis/agent_task_loop.py --url http://localhost:8080 --model $(AGENTIC_MODEL)

# Needle-in-a-haystack retrieval gate past 16K (#1022): boots a model that fits
# a long context and asserts a planted needle is retrieved at 16K and 32K across
# depths. A CORRECTNESS gate (retrieval success), independent of timing — safe on
# any host. The TTFT timing gates at 32K-64K need a verified-healthy host to pin
# their numbers (benchmarking contract) and are run separately.
# Rerank gate (#roadmap gap 9): boots a cross-encoder reranker and asserts the
# /v1/rerank contract, semantics (the relevant document wins) and stability.
# Pass COMPARE_URL=http://host:port to also diff against a reference reranking
# server (vLLM /v1/rerank) running the SAME model.
# Qwen3-Reranker-0.6B (SafeTensors, Qwen/Qwen3-Reranker-0.6B): 16/16 checks 2026-10-30.
RERANK_MODEL ?= Qwen3-Reranker-0.6B
test-rerank: build check-gpu
	@docker rm -f imp-rerank >/dev/null 2>&1 || true
	@docker run -d --name imp-rerank --gpus all -p 8080:8080 \
		-v $(HOME)/models:/models $(DOCKER_IMG) \
		imp-server --host 0.0.0.0 --model /models/$(RERANK_MODEL) >/dev/null
	@echo "waiting for server..."; \
	for i in $$(seq 1 90); do curl -sf http://localhost:8080/health >/dev/null 2>&1 && break; sleep 2; done; \
	trap 'docker rm -f imp-rerank >/dev/null 2>&1' EXIT; \
	docker run --rm --network host -v $(PWD)/tools/analysis:/t:ro imp:toolchain \
		python3 /t/rerank_check.py --url http://localhost:8080 $(if $(COMPARE_URL),--compare $(COMPARE_URL),)

# Embedding gate, cos >= 0.9999 per text against HF goldens in tests/refs/, one server per model:
# Qwen3-Embedding-0.6B (last-token pooling from 1_Pooling/config.json, qwen3_embedding_ref.json) and
# Qwen3-0.6B (mean pooling over last_hidden_state, qwen3_meanpool_ref.json). The wrong pooling on
# either model measured cos 0.23-0.57, pooling before the final norm 0.38-0.51.
EMBED_MODEL ?= Qwen3-Embedding-0.6B
EMBED_MEAN_MODEL ?= Qwen3-0.6B
test-embed: build check-gpu
	@set -e; trap 'docker rm -f imp-embed >/dev/null 2>&1' EXIT; \
	for pair in $(EMBED_MODEL):qwen3_embedding_ref.json $(EMBED_MEAN_MODEL):qwen3_meanpool_ref.json; do \
		docker rm -f imp-embed >/dev/null 2>&1 || true; \
		docker run -d --name imp-embed --gpus all -p 8080:8080 \
			-v $(HOME)/models:/models $(DOCKER_IMG) \
			imp-server --host 0.0.0.0 --model /models/$${pair%%:*} >/dev/null; \
		echo "waiting for server ($${pair%%:*})..."; \
		for i in $$(seq 1 90); do curl -sf http://localhost:8080/health >/dev/null 2>&1 && break; sleep 2; done; \
		docker run --rm --network host -v $(PWD)/tools/analysis:/t:ro -v $(PWD)/tests/refs:/r:ro imp:toolchain \
			python3 /t/embed_check.py http://localhost:8080 /r/$${pair##*:}; \
	done

NIAH_MODEL ?= Qwen3-14B-NVFP4
test-niah: build check-gpu
	@docker rm -f imp-niah >/dev/null 2>&1 || true
	@docker run -d --name imp-niah --gpus all -p 8080:8080 \
		-v $(HOME)/models:/models $(DOCKER_IMG) \
		imp-server --host 0.0.0.0 --model /models/$(NIAH_MODEL) --set runtime.max_seq_len=40000 >/dev/null
	@echo "waiting for server..."; \
	for i in $$(seq 1 90); do curl -sf http://localhost:8080/health >/dev/null 2>&1 && break; sleep 2; done; \
	trap 'docker rm -f imp-niah >/dev/null 2>&1' EXIT; \
	$(PY_RUN) tools/analysis/niah_check.py --url http://localhost:8080 --model $(NIAH_MODEL) \
		--lengths 16000,32000 --depths 0.1,0.5,0.9

# #1007 stage-2 EXTERNAL gate (opt-in): REAL third-party agent binaries driving
# imp-server through a genuine edit loop — proves the whole loop survives an
# ACTUAL agent, not just our own driver. Two legs: aider over the OpenAI dialect
# and Claude Code over the Anthropic one (ANTHROPIC_BASE_URL), the latter being
# the demanding client — ~20K system prompt, 25 tools, cache_control, streaming.
# Heavier than `test-agents` (builds harness images, uses --network host), so it
# is a separate opt-in target rather than part of the default agent battery.
# GPU + local model.  Third arg selects a leg: all (default) | aider | claude-code
test-agents-external: build check-gpu
	bash tools/analysis/agent_external_smoke.sh $(AGENTIC_MODEL) 8080

# Golden output comparison (greedy, temp=0)
test-golden: build
	@echo "Golden output tests require running server — use pytest tests/api/ instead"

# All four verify targets take `build`, like test-e2e/test-server/bench do.
# Without it they measured whatever `imp:test` happened to hold: this host has
# no cmake, so scripts/verify.sh re-execs into the EXISTING image with
# IMP_VERIFY_SKIP_BUILD=1 and its own log says `SKIP build`. The docker-build
# branch at verify.sh:206 cannot cover it either, because inside the container
# cmake is present. A perf gate that never compiles the change it is gating is
# the third instance of the class already recorded in this repo (#1474, and the
# json_schema case in check-release.sh's header). The layer cache makes the
# prerequisite nearly free when nothing changed, which is the common case on a
# pre-push run.

# verify: full pre-merge gate (~5 min). ctest + perf + smoke, then `make test-vision` (V-12: the
# vision goldens and Qwen3-VL / InternVL e2e ran from no gate); IMP_VERIFY_SKIP_VISION=1 drops it.
verify: build $(VERIFY_INTERPOSE) check-gpu
	@$(GPU_LOCKED) scripts/verify.sh full
	@if [ "$(IMP_VERIFY_SKIP_VISION)" = "1" ]; then echo "SKIP test-vision (IMP_VERIFY_SKIP_VISION=1)"; \
	 else $(MAKE) --no-print-directory test-vision; fi

# verify-fast: pre-push gate. `build` + filtered tests + perf + 1 smoke + the Inkling serve smoke + the I2 row.
# Measured on an unchanged tree: 3 s cached build + 37 s script. A source
# change adds the full image build (#1587).
# Perf gate uses --prefill-chunk-size 0 to stay apples-to-apples with tests/perf_baseline.json.
# Last leg (B-142): `make verify-inkling` when the diff touches Inkling, KV, BlockPool, scheduler or
# src/memory/ paths (scripts/inkling_leg.sh), else one SKIP line; IMP_VERIFY_INKLING=1 forces it.
verify-fast: build $(VERIFY_INTERPOSE) check-gpu
	@$(GPU_LOCKED) scripts/verify.sh fast
	@MAKE="$(MAKE)" bash scripts/inkling_leg.sh run

# verify-inkling: verify-fast's Inkling-2-Mini serve smoke (scripts/inkling_smoke.sh, ~25 GB) plus its perf row:
# 2 sequence slots, 2 replies past 256 tokens, then 9 new requests; 11 of 11 served and coherent.
# Then the perf row: scripts/inkling_perf.sh against .extra_models["Inkling-2-Mini"] of $(INKLING_BASELINE), at the
# row's own thresholds (5 %); its --selftest (stub imp-cli, 5 cases) runs first.
INKLING_MODELS ?= $(HOME)/models
INKLING_BASELINE ?= tests/perf_baseline.json
verify-inkling: build check-gpu
	@$(GPU_LOCKED) docker run --rm --gpus all -v "$(CURDIR)":/src -w /src \
	 -v "$(INKLING_MODELS)":"$(INKLING_MODELS)":ro --entrypoint bash $(DOCKER_IMG) -c \
	 'bash scripts/inkling_perf.sh --selftest && bash scripts/inkling_smoke.sh /usr/local/bin/imp-server "$(INKLING_MODELS)/Inkling-2-Mini" && \
	  bash scripts/inkling_perf.sh /usr/local/bin/imp-cli "$(INKLING_MODELS)/Inkling-2-Mini" "$(INKLING_BASELINE)"'

# vram-touch-audit: MiB held against MiB written per pool for one model (docs/VRAM_AUDIT.md). The
# acceptance step of a model port and of any change to what a model allocates.
#   make vram-touch-audit MODEL=/models/<dir> [EXTRA="--set runtime.max_seq_len=..."] [UPDATE=1]
# Fails on a pool that holds 64 MiB or more mostly unwritten and is not in
# tests/vram_touch_baseline/<dir>.txt, or holds over 5 % more than its row there.
vram-touch-audit: build check-gpu
	@$(GPU_LOCKED) env MODEL="$(MODEL)" IMG="$(DOCKER_IMG)" EXTRA="$(EXTRA)" UPDATE="$(UPDATE)" tools/analysis/vram_touch_run.sh

# verify-chunked: gates chunked-prefill path (chunk=512) against tests/perf_baseline_chunked.json.
# Looser thresholds (5%/8%) cover the gather + rect-attn per-chunk overhead.
verify-chunked: build check-gpu
	@IMP_VERIFY_BASELINE=tests/perf_baseline_chunked.json \
	 IMP_VERIFY_CHUNK_SIZE=512 \
	 $(GPU_LOCKED) scripts/verify.sh fast

# verify-north-star: gates the docs/GOAL.md north-star model (Qwen4-35B-A3B-NVFP4) against
# tests/perf_baseline_north_star.json. Same 8%/8% thresholds as perf_baseline.json.
# Requires Qwen4-35B-A3B-NVFP4 in $(HOME)/models; numbers from scripts/gen_perf_baseline.sh.
verify-north-star: build check-gpu
	@IMP_VERIFY_BASELINE=tests/perf_baseline_north_star.json \
	 $(GPU_LOCKED) scripts/verify.sh fast

# verify-ab: the paired half of the perf gate (AUDIT_ARCH_2026 H-3). verify-fast
# compares one arm against a pin measured weeks earlier and cannot resolve a
# delta smaller than this host's between-session movement (4-6 % on one tree);
# this builds AB_BASE_REF (origin/main) into imp:ab-<sha> once per sha
# (scripts/ab_base_image.sh, reused afterwards) and runs the gate bench in
# alternating pairs against imp:test, so host drift hits both arms equally.
# Verdict: mean paired decode delta vs thresholds.paired_decode_regression_pct
# in tests/perf_baseline.json. The pre-push hook runs it after verify-fast on
# diffs that touch the measured paths; AB_PAIRS=3 by default.
AB_BASE_REF ?= origin/main
.PHONY: ab-base-image verify-ab
ab-base-image:
	@bash scripts/ab_base_image.sh $(AB_BASE_REF)

# AB_BASE_REF is resolved once, inside ab_base_image.sh; IMG_A is the tag it printed.
# A second rev-parse here races a concurrent `git fetch` in another worktree.
verify-ab: build check-gpu
	@$(IMG_CHECK) && AB_TAG=$$(bash scripts/ab_base_image.sh $(AB_BASE_REF)) && \
	 IMG_A=$$AB_TAG IMG_B=$(DOCKER_IMG) $(GPU_LOCKED) bash scripts/verify_ab.sh

# Regenerate tests/perf_baseline.json with the cold-median methodology (5 trials,
# 15s cooldown between, median of each metric). Resists cuBLAS-algo-state drift —
# see memory/bench_sustained_load_cublas_algo_drift_2026_05_23.md.
# Defaults to Qwen3-8B NVFP4 (cortecs); pass MODEL=… to override.
#
# Mounts the resolved model directory (defaults to ~/models so symlinks work)
# AND the repo root (so the script can write back to tests/perf_baseline.json).
# `-u` matches the host UID so the write succeeds.
MODEL ?= /models/Qwen3-8B-NVFP4-cortecs
MODELS_DIR ?= $(HOME)/models
# #1623: every other bench target takes check-gpu; this one - the one that
# re-pins what the gate compares against - did not. A baseline measured next to
# a co-tenant becomes the number every later run is judged by, and nothing
# downstream can tell.
# The runtime image has no git, nvcc or nvidia-smi: commit, GPU name, CUDA version and
# VRAM total come from the host (the script's own probes exited it under `set -e` since
# #1684, so the medians printed and the file was never written).
gen-perf-baseline: check-gpu build
	@$(GPU_DOCKER) \
		-v $(MODELS_DIR):/models \
		-v $(PWD):/src -w /src \
		-u $(shell id -u):$(shell id -g) \
		-e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
		-e IMP_BASELINE_COMMIT="$$(git rev-parse --short=8 HEAD)$$(git diff --quiet && git diff --cached --quiet || echo -dirty)" \
		-e IMP_BASELINE_GPU="$$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" \
		-e IMP_BASELINE_CUDA="$$(nvidia-smi | grep -oP 'CUDA (UMD )?Version:\s*\K[0-9.]+' | head -1)" \
		-e IMP_BASELINE_VRAM_TOTAL="$$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" \
		--entrypoint bash $(DOCKER_IMG) scripts/gen_perf_baseline.sh "$(MODEL)"

# Roofline pipeline (tools/roofline/): GPU measurement is local-only (CI has no
# GPU runner). `roofline-pin` runs the full sweep, pins the run as regression
# baseline (history/BASELINE) and leaves history ready to commit.
roofline-measure: check-gpu
	@tools/roofline/roofline measure

roofline-pin: check-gpu
	@RUN_ID=$$(tools/roofline/roofline measure | tail -1) && \
		echo "$$RUN_ID" > tools/roofline/history/BASELINE && \
		echo "pinned roofline baseline: $$RUN_ID (commit tools/roofline/history/)"

roofline-regress:
	@if [ -f tools/roofline/history/BASELINE ]; then \
		tools/roofline/roofline regress --baseline "$$(cat tools/roofline/history/BASELINE)" --run latest --threshold 5; \
	else echo "no pinned baseline — run 'make roofline-pin' first"; fi

# Install the local git hooks into the shared hooks dir (core.hooksPath or .git/hooks, all worktrees).
#   pre-commit, pre-push: make preflight (CPU, Docker, ~20 s). GPU tests / verify-fast only with
#   IMP_HOOK_GPU=1; otherwise the hook prints the GPU command it skipped. HOOKS_DIR overrides the target.
HOOKS_DIR ?= $(shell git rev-parse --path-format=absolute --git-path hooks)
install-hooks:
	@mkdir -p $(HOOKS_DIR)
	@cp scripts/pre-commit.hook $(HOOKS_DIR)/pre-commit
	@chmod +x $(HOOKS_DIR)/pre-commit
	@cp scripts/pre-push.hook $(HOOKS_DIR)/pre-push
	@chmod +x $(HOOKS_DIR)/pre-push
	@echo "hooks installed in $(HOOKS_DIR):"
	@echo "  pre-commit, pre-push: make preflight (CPU); GPU step only with IMP_HOOK_GPU=1"
	@echo "  CI runs ctest -L unit, the CPU lane"

# clang-format settings live in .clang-format. Host has no clang-format
# installed (clean-host policy), so we run it in the Dockerfile `lint` stage (LLVM pin: scripts/install_llvm.sh).
LINT_IMG ?= imp:lint
CLANG_FORMAT_IMG ?= $(LINT_IMG)
CLANG_FORMAT_RUN = docker run --rm -v $(PWD):/work -w /work $(CLANG_FORMAT_IMG) clang-format
CLANG_FORMAT_FILES = $$(find src include tools tests -name '*.cpp' -o -name '*.h' -o -name '*.cu' -o -name '*.cuh')

# compute-sanitizer (memcheck) over the GPU-numeric test binaries
# (TEST_AUDIT (retired) §4.4). Runs inside the BUILDER stage (the runtime image has
# no CUDA toolkit, hence no compute-sanitizer; the builder keeps build/).
#
# DOES NOT WORK ON WSL2: the WDDM driver model exposes no debugger interface,
# compute-sanitizer reports "Error: Failed to initialize" (verified
# 2026-06-04 on the WSL2 dev host). Run this target on a native-Linux GPU
# host (e.g. a future self-hosted CI runner). Listed here so the invocation
# is documented and ready, not because it runs on the dev box.
# Host-code ASan+UBSan over the CPU test binaries (test-core, test-text).
# Works on WSL2 (host-side sanitizers only — nvcc-compiled device code is NOT
# sanitized, see IMP_SANITIZERS in CMakeLists.txt). Suppressions live in
# tools/sanitizers/: vendored-stb unaligned stores (UBSan, #1047) and NVIDIA
# driver one-time allocations (LSan). Build tree persists in a named docker
# volume so re-runs are incremental.
asan:
	docker build --target builder $(BUILD_ARGS) $(DEP_ARGS) -t imp:builder .
	$(GPU_DOCKER) -v $(PWD):/src -v imp-asan-build:/basan -w /src imp:builder bash -c '\
	  cmake -B /basan -S /src -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIMP_SANITIZERS=ON \
	        -DIMP_BUILD_TOOLS=OFF -DIMP_BUILD_BENCH=OFF -DIMP_BUILD_SERVER=OFF > /basan/configure.log && \
	  cmake --build /basan --target test-core test-text -j$$(nproc) && \
	  for b in test-core test-text; do \
	    echo "== ASan+UBSan: $$b =="; \
	    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1:suppressions=/src/tools/sanitizers/ubsan.supp \
	    ASAN_OPTIONS=detect_leaks=1 \
	    LSAN_OPTIONS=suppressions=/src/tools/sanitizers/lsan.supp \
	    /basan/$$b || exit 1; \
	  done'

sanitize:
	docker build --target builder $(BUILD_ARGS) -t imp:sanitize .
	@for b in test-attention test-quant test-kv; do \
		echo "== compute-sanitizer memcheck: $$b =="; \
		docker run --rm --gpus all -v $(HOME)/models:/models imp:sanitize \
			/usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 1 \
			/tmp/$$b || exit 1; \
	done

# Apply clang-format in place across src/, include/, tools/, tests/.
# I1 gate (docs/internals/MEMORY.md): no direct CUDA memory API outside
# src/memory/, against a monotonically shrinking allowlist. CPU only, no GPU.
check-alloc-sites:
	@$(PY_RUN) tools/check_alloc_sites.py

# I4 gate: readings of free device memory outside src/memory/vram_query.*, shrinking allowlist.
check-live-vram-queries:
	@$(PY_RUN) tools/check_live_vram_queries.py

# X-1 gate: every model variable read under tests/ is set by a target or listed with a reason.
check-test-model-env:
	@$(PY_RUN) tools/check_test_model_env.py

# B-108 gate: ERROR/WARN line then a bare `return;` in src/exec, src/compute, src/quant, shrinking allowlist.
check-silent-void-returns:
	@$(PY_RUN) tools/check_silent_void_returns.py

# I3 gate: regrow sites, unkeyed graph captures, unwrapped StableSpan mints, shrinking allowlist.
check-graph-stability:
	@$(PY_RUN) tools/check_graph_stability.py

# I5 gate: hand-written release sites and owner-or-view flags outside src/memory/, shrinking allowlist.
check-owning-frees:
	@$(PY_RUN) tools/check_owning_frees.py

# Remaining direct allocation sites, worst files first. Never fails.
alloc-sites-stats:
	@$(PY_RUN) tools/check_alloc_sites.py --stats

# X-6 gate: a kernel that calls pdl_wait() is registered, every *_pdl_register() is called.
check-pdl-registration:
	@$(PY_RUN) tools/check_pdl_registration.py --list

# X-9 gate: every directory under src/ has a row in docs/internals/ARCHITECTURE.md and a layer rank.
check-arch-map:
	@$(PY_RUN) tools/check_arch_map.py

# Lazy device statics must register an IMP_REGISTER_CUDA_STATIC_RESET hook (or
# check engine_arena().generation()), else the second engine in a process reads
# the first one's closed arena; per static, by name. CPU only, no GPU.
check-static-reset:
	@$(PY_RUN) tools/check_static_reset.py --list

# Assemble the compute_120f PTX fallback out of a built artefact (#1650). Needs
# ptxas, not a GPU. Runs in CI's `PTX fallback` job; this target reproduces it.
# The default target is build-dev (its cache may predate the C-012 default flip); a build
# configured with IMP_DISABLE_120F_FALLBACK=ON is skipped, not failed.
check-ptx-fallback:
	@docker run --rm -v $(PWD):/src -w /src $(DEV_IMG) \
		bash scripts/check_ptx_fallback.sh $(or $(PTX_BIN),build-dev/libimp.a)

# Allocate/free API pairing: cudaMalloc<->cudaFree, cudaMallocAsync<->cudaFreeAsync,
# cudaMallocHost/cudaHostAlloc<->cudaFreeHost. CPU only, no GPU.
check-alloc-pairs:
	@$(PY_RUN) tools/check_alloc_pairs.py

# Per-kernel registers and local frame on sm_120a (#1549). cuobjdump reads the
# BUILT artifact, so this needs no GPU and no special build flags - but it does
# need the CUDA toolkit: local cuobjdump when on PATH (dev toolchain image, no
# docker CLI), else docker run $(DEV_IMG) (#2238). Uses build-dev
# (make dev) when present, build (make build) otherwise. Also reads
# libimp_test_kernels.a (test-only probe/bench kernels) when the build has tests.
KERNEL_RES_DIR = $$(test -f build/libimp.a && echo build || echo build-dev)
kernel-resources-dump:
	@test -f build/libimp.a -o -f build-dev/libimp.a || { \
	  echo "kernel-resources: no libimp.a - run 'make dev' or 'make build' first" >&2; exit 2; }
	@for lib in libimp.a libimp_test_kernels.a; do \
	  f="$(KERNEL_RES_DIR)/$$lib"; test -f "$$f" || continue; \
	  if command -v cuobjdump >/dev/null 2>&1; then \
	    cuobjdump -res-usage "$$f" 2>/dev/null || exit $$?; \
	  else \
	    docker run --rm --entrypoint bash -v $(PWD):/src $(DEV_IMG) -c \
	      "/usr/local/cuda/bin/cuobjdump -res-usage /src/$$f 2>/dev/null" || exit $$?; \
	  fi; \
	done

# kernel_resources.py demangles through c++filt / cu++filt: $(DEV_IMG) carries both.
kernel-resources kernel-resources-update kernel-resources-stats: PY_IMG = $(DEV_IMG)
kernel-resources:
	@$(MAKE) --no-print-directory kernel-resources-dump | $(PY_RUN) tools/kernel_resources.py -

kernel-resources-update:
	@$(MAKE) --no-print-directory kernel-resources-dump | $(PY_RUN) tools/kernel_resources.py - --update

kernel-resources-stats:
	@$(MAKE) --no-print-directory kernel-resources-dump | $(PY_RUN) tools/kernel_resources.py - --stats

# Re-pin tests/refs/chat_template_goldens.h from the upstream chat templates.
# Needs network (six of the nine families have no local checkpoint) and writes
# as the calling user, so the generated header does not end up root-owned.
chat-goldens:
	@docker run --rm --network host --user $$(id -u):$$(id -g) \
	  -e HOME=/tmp -e PYTHONPATH=/tmp/pylibs \
	  -v $(PWD):/src -v $(HOME)/models:/models:ro -w /src python:3.12-slim bash -c \
	  'pip install -q --target /tmp/pylibs jinja2 transformers >/dev/null 2>&1; \
	   python3 tests/refs/gen_chat_goldens.py --verify'

# tests/fixtures/jinja_parity/: upstream templates + probes rendered by transformers' Jinja env.
jinja-parity:
	@docker run --rm --network host --user $$(id -u):$$(id -g) \
	  -e HOME=/tmp -e PYTHONPATH=/tmp/pylibs \
	  -v $(PWD):/src -w /src python:3.12-slim bash -c \
	  'pip install -q --target /tmp/pylibs jinja2 >/dev/null 2>&1; \
	   python3 tests/refs/gen_jinja_parity.py'

# Every pair the checker resolved, matched or not. Never fails.
alloc-pairs-list:
	@$(PY_RUN) tools/check_alloc_pairs.py --list

# Lane census + gate: every GTest macro in a ctest lane, none demoted from `ctest -L unit`
# (docs/DESIGN_DECISIONS.md "No GPU runner in CI"). Source-derived, no build, no Docker.
check-test-lanes:
	@python3 tools/check_test_lanes.py --report

# Functions defined inline in a header that nothing in the tree mentions.
check-dead-inline:
	@$(PY_RUN) tools/check_dead_inline_accessors.py --list

# Sites that log at FATAL and then continue. IMP_LOG_FATAL does not abort.
check-log-fatal:
	@$(PY_RUN) tools/check_log_fatal.py --list

lint-image:
	@docker build $(DEP_ARGS) --target lint -t $(LINT_IMG) . >/dev/null

format: lint-image
	@$(CLANG_FORMAT_RUN) -i --style=file $(CLANG_FORMAT_FILES)
	@echo "clang-format applied"

# Check formatting without modifying files. Exits non-zero on violation.
format-check: lint-image
	@$(CLANG_FORMAT_RUN) --dry-run -Werror --style=file $(CLANG_FORMAT_FILES)

# Full clang-tidy lane (#2210): every src/tools/tests .cpp + the host side of every src/, tests/ .cu TU,
# parallel, via scripts/tidy_lane.sh. Fails on a clang error, a nonzero clang-tidy exit or a
# WarningsAsErrors finding (.clang-tidy) over its pin in tools/tidy_baseline.toml; CI runs the
# same script on changed files. Configures first so build/compile_commands.json exists, then
# generates build/generated/webui_asset.h (imp-server main.cpp includes it, #2285).
tidy: lint-image
	@docker run --rm -v $(PWD):/work -w /work $(LINT_IMG) bash -c '\
	  test -f build/compile_commands.json || cmake --preset ci \
	      -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/deps/googletest \
	      -DFETCHCONTENT_SOURCE_DIR_HTTPLIB=/deps/httplib \
	      -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/json \
	      -DFETCHCONTENT_SOURCE_DIR_PCRE2=/deps/pcre2 >/dev/null; \
	  cmake -DIN=tools/imp-server/webui/index.html -DOUT=build/generated/webui_asset.h -P cmake/embed_webui.cmake && \
	  bash scripts/tidy_lane.sh --all'

# Symbol references through clangd (tools/clangd_refs.py): resolves .cpp and .cu, aliases, no string
# or same-name-member hits. Index in build-dev/clangd: 73 s cold, 4 s warm. Needs `make dev` first.
#   make refs SYM="Speculative::mtp_k gemm_nvfp4_batched"   make refs AT=src/core/config/speculative.h:95:mtp_k
.PHONY: refs
refs: lint-image
	@test -n "$(SYM)$(AT)" || { echo 'usage: make refs SYM="name Scope::name" | AT=path:line:token'; exit 2; }
	@docker run --rm -v $(PWD):/src -w /src $(LINT_IMG) python3 -I tools/clangd_refs.py \
	  $(foreach s,$(SYM),--sym $(s)) $(foreach a,$(AT),--at $(a))

# Pre-push gate, CPU only (scripts/preflight.sh): every ci_static_gates.sh group, clang-tidy on
# changed TUs, git clang-format on changed lines, actionlint on a .github change. No GPU, no build.
.PHONY: preflight
preflight: lint-image
	@PREFLIGHT_IMG=$(LINT_IMG) bash scripts/preflight.sh
