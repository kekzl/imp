// Host half of runtime/cuda_graph.h: capture, PDL edges, CudaGraphRunner. 0 kernels; the
// conditional decode runner and its 2 kernels live in cuda_graph.cu.
#include "runtime/cuda_graph.h"
#include "core/graph_diag.h"
#include "core/pdl.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <exception>
#include <vector>

namespace imp {

void trim_graph_mem() {
    int dev = 0;
    IMP_CUDA_CHECK_VOID(cudaGetDevice(&dev));
    IMP_CUDA_CHECK_LOG(cudaDeviceGraphMemTrim(dev));
}

// Every capture (CudaGraphCapture::begin_capture, the ConditionalRunner body graph, the MTP head) runs
// relaxed: Global HUNG the CUTLASS grouped GEMM (removed #2929) under NVFP4 MoE prefill capture, and
// relaxed is a strict superset of capturable behaviour (prefill_graph_blockers_2026_05_14 Blocker B).
cudaStreamCaptureMode get_capture_mode() { return cudaStreamCaptureModeRelaxed; }

// ---------------------------------------------------------------------------
// apply_pdl_edges: convert kernel→kernel edges to PDL edges in a graph
// ---------------------------------------------------------------------------
int apply_pdl_edges(cudaGraph_t graph) {
    if (!graph)
        return 0;

    size_t num_nodes = 0;
    cudaError_t err = cudaGraphGetNodes(graph, nullptr, &num_nodes);
    if (err != cudaSuccess || num_nodes == 0)
        return 0;

    std::vector<cudaGraphNode_t> nodes(num_nodes);
    err = cudaGraphGetNodes(graph, nodes.data(), &num_nodes);
    if (err != cudaSuccess)
        return 0;

    // Build set of kernel nodes (linear scan: node counts are small).
    std::vector<cudaGraphNode_t> kernel_nodes;
    kernel_nodes.reserve(num_nodes);
    for (size_t i = 0; i < num_nodes; i++) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess && type == cudaGraphNodeTypeKernel) {
            kernel_nodes.push_back(nodes[i]);
        }
    }
    if (kernel_nodes.size() < 2)
        return 0;

    size_t num_edges = 0;
    err = cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &num_edges);
    if (err != cudaSuccess || num_edges == 0)
        return 0;

    std::vector<cudaGraphNode_t> from(num_edges), to(num_edges);
    std::vector<cudaGraphEdgeData> edge_data(num_edges);
    err = cudaGraphGetEdges(graph, from.data(), to.data(), edge_data.data(), &num_edges);
    if (err != cudaSuccess)
        return 0;

    auto is_kernel = [&](cudaGraphNode_t n) -> bool {
        for (const auto& kn : kernel_nodes) {
            if (kn == n)
                return true;
        }
        return false;
    };

    // Replace default kernel→kernel edges with PDL edges, but ONLY when the CONSUMER kernel is
    // PDL-registered: a programmatic edge lets the consumer launch before the producer completes,
    // so the consumer must call pdl_wait() before touching global memory (core/pdl_device.cuh
    // contract); registration is that promise.
    cudaGraphEdgeData pdl_edge{};
    pdl_edge.from_port = cudaGraphKernelNodePortProgrammatic;
    pdl_edge.to_port = 0;
    pdl_edge.type = cudaGraphDependencyTypeProgrammatic;

    int converted = 0;
    int skipped_non_pdl = 0;
    for (size_t i = 0; i < num_edges; i++) {
        if (edge_data[i].type != cudaGraphDependencyTypeDefault)
            continue;
        if (!is_kernel(from[i]) || !is_kernel(to[i]))
            continue;

        // Check if the source kernel has PDL enabled. cudaGraphKernelNodeGetParams returns
        // kparams.func = nullptr for driver-API kernel nodes (CUkernel handle, not a host
        // __global__ symbol pointer) and sets the CUDA last-error to "invalid device function":
        // benign here, a null func just means "not in registry, skip it". Clear the error immediately.
        cudaKernelNodeParams kparams{};
        cudaError_t kerr = cudaGraphKernelNodeGetParams(to[i], &kparams);
        if (kerr != cudaSuccess || !kparams.func || !pdl::is_enabled(kparams.func)) {
            (void)cudaGetLastError();  // swallow the per-edge "invalid device function"
            skipped_non_pdl++;
            continue;
        }

        err = cudaGraphRemoveDependencies(graph, &from[i], &to[i], &edge_data[i], 1);
        if (err != cudaSuccess)
            continue;

        err = cudaGraphAddDependencies(graph, &from[i], &to[i], &pdl_edge, 1);
        if (err != cudaSuccess) {
            // Rollback: re-add the default edge. If rollback fails the graph has lost an edge
            // entirely, surface it so the eventual instantiate/launch failure can be traced back.
            cudaError_t rb_err = cudaGraphAddDependencies(graph, &from[i], &to[i], &edge_data[i], 1);
            if (rb_err != cudaSuccess) {
                IMP_LOG_ERROR(
                    "apply_pdl_edges: rollback failed after PDL add "
                    "error (%s); dropped edge — graph is corrupted: %s",
                    cudaGetErrorString(err), cudaGetErrorString(rb_err));
            }
            continue;
        }
        converted++;
    }

    if (skipped_non_pdl > 0)
        IMP_LOG_DEBUG("apply_pdl_edges: skipped %d edges (consumer kernel not PDL-registered)",
                      skipped_non_pdl);

    return converted;
}

CudaGraphCapture::~CudaGraphCapture() { reset(); }

bool CudaGraphCapture::begin_capture(cudaStream_t stream) {
    if (!stream) {
        return false;
    }

    cudaError_t err = cudaStreamBeginCapture(stream, get_capture_mode());
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("CudaGraphCapture: begin_capture failed: %s", cudaGetErrorString(err));
        return false;
    }

    capture_stream_ = stream;
    graph_diag::g_phase = graph_diag::Phase::CAPTURE;
    return true;
}

bool CudaGraphCapture::end_capture() {
    if (!capture_stream_) {
        return false;
    }

    cudaGraph_t raw_graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(capture_stream_, &raw_graph);
    graph_diag::g_phase = graph_diag::Phase::NORMAL;
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("CudaGraphCapture: end_capture failed: %s", cudaGetErrorString(err));
        capture_stream_ = nullptr;
        return false;
    }
    graph_.reset(raw_graph);

    // Convert kernel→kernel edges to PDL edges for tail/head overlap
    if (pdl::is_available()) {
        int converted = apply_pdl_edges(graph_);
        if (converted > 0)
            IMP_LOG_DEBUG("CudaGraphCapture: %d edges converted to PDL", converted);
    }

    graph_diag::log_kernel_nodes(graph_, "capture.plain");
    graph_diag::dump_graph(graph_, "capture.plain");

    cudaGraphExec_t raw_exec = nullptr;
    err = cudaGraphInstantiate(&raw_exec, graph_, 0);
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("CudaGraphCapture: instantiate failed: %s", cudaGetErrorString(err));
        graph_.reset();
        capture_stream_ = nullptr;
        return false;
    }
    graph_exec_.reset(raw_exec);

    captured_ = true;
    capture_stream_ = nullptr;
    return true;
}

bool CudaGraphCapture::replay(cudaStream_t stream) {
    if (!captured_ || !graph_exec_) {
        return false;
    }

    graph_diag::PhaseScope scope(graph_diag::Phase::REPLAY);
    cudaError_t err = cudaGraphLaunch(graph_exec_, stream);
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("CudaGraphCapture: replay failed: %s", cudaGetErrorString(err));
        return false;
    }
    graph_diag::check_post_launch(stream, "replay");
    return true;
}

void CudaGraphCapture::drop_graph_keep_exec() {
    graph_.reset();
    capture_stream_ = nullptr;
    // graph_exec_ stays valid; captured_ stays true since the exec is usable.
}

bool CudaGraphCapture::end_capture_and_update() {
    if (!capture_stream_) {
        return false;
    }

    cudaGraph_t raw_new = nullptr;
    cudaError_t err = cudaStreamEndCapture(capture_stream_, &raw_new);
    graph_diag::g_phase = graph_diag::Phase::NORMAL;
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("CudaGraphCapture: end_capture failed: %s", cudaGetErrorString(err));
        capture_stream_ = nullptr;
        return false;
    }
    CudaGraph new_graph;
    new_graph.reset(raw_new);

    // Log node composition (gated by diagnostics.graph_diag in imp.conf). Symmetric
    // with the end_capture() / ConditionalRunner paths so prefill/decode graphs are
    // comparable. Useful for diagnosing memcpy-density across models.
    graph_diag::log_kernel_nodes(new_graph, "capture.update");

    // PDL edge conversion before update/instantiate so both paths have it.
    if (pdl::is_available()) {
        int converted = apply_pdl_edges(new_graph);
        if (converted > 0)
            IMP_LOG_DEBUG("CudaGraphCapture: %d edges converted to PDL", converted);
    }

    // Fast path: try to update existing exec in place. Avoids destroying and
    // re-allocating the graph mem pool.
    if (graph_exec_) {
        cudaGraphExecUpdateResultInfo info;
        cudaError_t ue = cudaGraphExecUpdate(graph_exec_, new_graph, &info);
        if (ue == cudaSuccess && info.result == cudaGraphExecUpdateSuccess) {
            graph_ = std::move(new_graph);
            captured_ = true;
            capture_stream_ = nullptr;
            return true;
        }
        // Update failed (topology changed): fall through to reinstantiate. Clear the sticky
        // per-thread error the failed update left behind; this fallback is expected and handled.
        (void)cudaGetLastError();
        graph_exec_.reset();
    }

    graph_ = std::move(new_graph);
    cudaGraphExec_t raw_exec = nullptr;
    err = cudaGraphInstantiate(&raw_exec, graph_, 0);
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("CudaGraphCapture: instantiate failed: %s", cudaGetErrorString(err));
        graph_.reset();
        capture_stream_ = nullptr;
        return false;
    }
    graph_exec_.reset(raw_exec);

    captured_ = true;
    capture_stream_ = nullptr;
    return true;
}

void CudaGraphCapture::abort_capture() {
    if (!capture_stream_)
        return;
    cudaGraph_t g = nullptr;
    // EndCapture on an invalidated capture returns an error and g stays null: either way the
    // stream leaves capture state, which is the point here.
    (void)cudaStreamEndCapture(capture_stream_, &g);
    graph_diag::g_phase = graph_diag::Phase::NORMAL;
    if (g)
        IMP_CUDA_CHECK_LOG(cudaGraphDestroy(g));
    (void)cudaGetLastError();  // clear the sticky capture-invalidated error
    capture_stream_ = nullptr;
}

void abort_stream_capture(cudaStream_t stream) {
    if (!stream)
        return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess || st == cudaStreamCaptureStatusNone)
        return;
    cudaGraph_t g = nullptr;
    (void)cudaStreamEndCapture(stream, &g);
    if (g)
        IMP_CUDA_CHECK_LOG(cudaGraphDestroy(g));
    (void)cudaGetLastError();
    IMP_LOG_WARN("abort_stream_capture: closed a stray open capture (stream %p)", (void*)stream);
}

void CudaGraphCapture::reset() {
    bool had_exec = static_cast<bool>(graph_exec_);
    graph_exec_.reset();
    graph_.reset();
    capture_stream_ = nullptr;
    captured_ = false;
    // Release the per-device graph memory pool. Without this, instantiated graphs (esp.
    // 128-expert MoE models) hold reserved VRAM until process exit, compounding across
    // re-captures. Trim is a no-op when the pool is already empty.
    if (had_exec) {
        trim_graph_mem();
    }
}

bool CudaGraphRunner::execute(cudaStream_t stream) {
    if (!decode_fn_) {
        IMP_LOG_ERROR("CudaGraphRunner: no decode function set");
        return false;
    }

    // I3: an address or the forward topology changed since the capture. Recapture in this call,
    // exec kept for cudaGraphExecUpdate, no eager warmup step (invalidate_for_update).
    if (graph_.is_captured() && captured_epoch_ != graph_epoch())
        invalidate_for_update();

    // Phase 1: Warmup - run without graph capture
    if (step_count_ < warmup_steps_) {
        decode_fn_(stream);
        step_count_++;
        return true;
    }

    // Phase 2: Capture - capture the graph on the first post-warmup step
    if (!graph_.is_captured()) {
        // If a previous capture attempt failed, skip further attempts
        if (capture_failed_) {
            decode_fn_(stream);
            step_count_++;
            return true;
        }

        IMP_LOG_INFO("CudaGraphRunner: capturing CUDA graph (step %d)", step_count_);

        const uint64_t epoch_at_capture = graph_epoch();
        if (!graph_.begin_capture(stream)) {
            // Capture failed -- fall back to direct execution permanently
            IMP_LOG_ERROR(
                "CudaGraphRunner: capture failed — falling back to per-step decode "
                "(up to 15x slower). Check for unsupported CUDA operations in the "
                "forward pass.");
            capture_failed_ = true;
            decode_fn_(stream);
            step_count_++;
            return true;
        }

        try {
            decode_fn_(stream);
        } catch (const std::exception& e) {
            // #874: the forward threw while the stream was capturing (e.g. the MoE host-args
            // guard, or cuBLAS failing under capture). The capture MUST be closed here: unwinding
            // past it leaves the stream capturing forever and every later op fails with a
            // capture-invalidated error.
            IMP_LOG_ERROR(
                "CudaGraphRunner: forward threw during capture (%s) — aborting "
                "capture and falling back to per-step decode.",
                e.what());
            graph_.abort_capture();
            capture_failed_ = true;
            // Nothing executed during the aborted capture; run for real now.
            decode_fn_(stream);
            step_count_++;
            return true;
        }

        // Prefer the update path so re-captures (after invalidate_for_update)
        // reuse the existing exec via cudaGraphExecUpdate. On first capture
        // (no prior exec) this degrades cleanly to instantiate.
        if (!graph_.end_capture_and_update()) {
            IMP_LOG_ERROR(
                "CudaGraphRunner: capture failed — falling back to per-step decode "
                "(up to 15x slower). Check for unsupported CUDA operations in the "
                "forward pass.");
            graph_.reset();
            capture_failed_ = true;
            // end_capture consumed the stream work; must re-execute for actual results
            decode_fn_(stream);
            step_count_++;
            return true;
        }

        capture_count_++;
        step_count_++;
        captured_epoch_ = epoch_at_capture;
        if (graph_epoch() != epoch_at_capture) {
            // I3: a buffer moved inside the capture, the graph may hold its old address. Nothing
            // ran yet: run eager, recapture on the next step; 2 in a row = eager like a failed capture.
            IMP_LOG_WARN("CudaGraphRunner: graph epoch moved inside the capture, step runs eager");
            if (++epoch_moved_in_capture_ >= 2) {
                graph_.reset();
                capture_failed_ = true;
            } else {
                invalidate_for_update();
            }
            decode_fn_(stream);
            return true;
        }
        epoch_moved_in_capture_ = 0;
        // During graph capture the kernels are recorded but NOT executed; replay immediately so
        // this step produces actual results. Short-circuit order matters: the injected failure
        // must PREVENT the replay, not follow a successful one, since launching then resetting
        // the graph destroys the graphExec while the async replay is still in flight.
        const bool inject_fail = fail_next_replay_for_test_;
        fail_next_replay_for_test_ = false;
        const bool replay_ok = !inject_fail && graph_.replay(stream);
        if (!replay_ok) {
            IMP_LOG_ERROR(
                "CudaGraphRunner: first replay after capture failed — falling back "
                "to per-step decode (up to 15x slower).");
            graph_.reset();
            // The capture recorded the launches WITHOUT executing them, so this step has produced
            // nothing yet; every failure path here re-runs decode_fn_ for that reason. Returning
            // without re-running leaves logits_out.data == nullptr, so engine_scheduler.cpp falls
            // back to the PREVIOUS step's logits (greedy repeats the token). capture_failed_ marks
            // it eager for good: a first-replay failure is structural, retrying would skip a
            // forward every step.
            capture_failed_ = true;
            decode_fn_(stream);
            return true;
        }
        replay_count_++;
        return true;
    }

    // Phase 3: Replay the captured graph
    if (!graph_.replay(stream)) {
        IMP_LOG_ERROR(
            "CudaGraphRunner: replay failed — invalidating graph and falling back "
            "to per-step decode (up to 15x slower). Will attempt re-capture.");
        graph_.reset();
        step_count_ = 0;  // restart warmup
        decode_fn_(stream);
        return true;
    }

    replay_count_++;
    step_count_++;
    return true;
}

bool CudaGraphRunner::replay_only(cudaStream_t stream) {
    if (!graph_.is_captured())
        return false;
    // I3: stale epoch = no graph for this caller; the next execute() recaptures.
    if (captured_epoch_ != graph_epoch()) {
        invalidate_for_update();
        return false;
    }
    if (!graph_.replay(stream)) {
        IMP_LOG_ERROR("CudaGraphRunner: pipelined replay failed — invalidating graph.");
        graph_.reset();
        step_count_ = 0;
        return false;
    }
    replay_count_++;
    step_count_++;
    return true;
}

void CudaGraphRunner::invalidate() {
    graph_.reset();
    step_count_ = 0;
    capture_failed_ = false;
    captured_epoch_ = 0;
    epoch_moved_in_capture_ = 0;
    last_batch_size_ = -1;
    last_max_blocks_ = -1;
}

void CudaGraphRunner::invalidate_for_update() {
    // Keep graph_exec_ alive so the next capture can run cudaGraphExecUpdate in-place. Skip
    // warmup on the next execute() by leaving step_count_ at warmup_steps_: cuBLAS autotuning
    // already ran during the prior capture.
    graph_.drop_graph_keep_exec();
    graph_.mark_needs_recapture();
    step_count_ = warmup_steps_;
    capture_failed_ = false;
}

}  // namespace imp
