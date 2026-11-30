// Per-request tracing: W3C trace-context propagation + OTLP/HTTP JSON span exporter. One request
// = one SERVER span with up to three INTERNAL children (queue, prefill, decode). A client
// traceparent supplies the trace id/parent (else a fresh trace is minted). Exported by a
// background thread in batches; export failures are logged once and dropped, never blocking the
// serving path.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Parsed W3C traceparent: `00-<32 hex trace id>-<16 hex span id>-<2 hex flags>`.
struct TraceContext {
    std::string trace_id;   // 32 lowercase hex chars
    std::string parent_id;  // 16 lowercase hex chars (the caller's span)
    bool sampled = true;
};

// Returns false (and leaves ctx untouched) on anything but a well-formed header with non-zero ids.
// Version 00 is exactly 55 chars; a higher version (not ff) parses by the 00 layout, extra fields
// after a '-' ignored (W3C trace-context, version handling).
bool parse_traceparent(const std::string& header, TraceContext& ctx);

namespace httplib {
struct Request;
}  // namespace httplib
// The request's traceparent header; "" when absent or sent more than once (W3C: two = invalid, restart).
std::string traceparent_header(const httplib::Request& req);

// False only for a well-formed traceparent whose sampled flag is clear: the
// caller decided not to record this trace, so an exported hop would dangle
// (parent-based sampling). Empty or malformed headers count as sampled.
bool traceparent_sampled(const std::string& header);

// What a request hands to the tracer at accounting time. Times are
// system_clock (unix epoch) so the spans line up with other services.
struct RequestSpan {
    std::string endpoint;  // span name: "chat.completions", "messages", ...
    std::string req_id;    // server completion / message id
    std::string client_request_id;
    std::string traceparent;  // raw incoming header, "" = none
    std::string model;
    std::chrono::system_clock::time_point t_start;
    double latency_ms = 0.0;  // t_start -> response complete
    double queue_ms = -1.0;   // admission wait (-1 = unknown)
    double ttft_ms = -1.0;    // t_start -> first token (-1 = unknown / non-stream)
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
    // Per-request speculation counters (C-6); -1 = no verify step ran, so
    // the span carries the attributes only when speculation was live.
    long long spec_drafted = -1;
    long long spec_accepted = -1;
    int spec_verify_steps = -1;
    void set_spec(long long drafted, long long accepted, int verify_steps) {
        if (verify_steps == 0 && drafted == 0)
            return;
        spec_drafted = drafted;
        spec_accepted = accepted;
        spec_verify_steps = verify_steps;
    }
    std::string finish_reason;
    bool stream = false;
};

// An exported span (root or child), already assigned ids.
struct OtlpSpan {
    std::string name;
    std::string trace_id, span_id, parent_id;
    int kind = 1;         // OTLP SpanKind: 1 = INTERNAL, 2 = SERVER
    int status_code = 1;  // OTLP StatusCode: 1 = OK, 2 = ERROR
    uint64_t start_ns = 0, end_ns = 0;
    std::vector<std::pair<std::string, std::string>> str_attrs;
    std::vector<std::pair<std::string, int64_t>> int_attrs;
    std::vector<std::pair<std::string, bool>> bool_attrs;
    std::vector<std::pair<std::string, std::vector<std::string>>> str_array_attrs;
};

std::string random_hex_id(int n_bytes);  // 8 -> span id, 16 -> trace id

// The root span plus its queue/prefill/decode children. Uses the request's
// traceparent when it parses, otherwise mints a trace id. Deterministic
// given the ids it draws (tests inject them through `root_span_id`).
std::vector<OtlpSpan> spans_for_request(const RequestSpan& r, const std::string& trace_id_override = "",
                                        const std::string& root_span_id_override = "");

// OTLP/HTTP JSON body (ExportTraceServiceRequest, proto3 JSON mapping: 64-bit
// integers and timestamps as decimal strings, ids as lowercase hex).
std::string otlp_json(const std::vector<OtlpSpan>& spans, const std::string& service_name,
                      const std::string& service_version);

class Tracer {
public:
    // Sends one OTLP JSON body, true = accepted. Default: HTTP POST to the endpoint.
    using Poster = std::function<bool(const std::string& body)>;
    static constexpr size_t kMaxBatchSpans = 512;     // spans per POST body
    static constexpr size_t kMaxPendingSpans = 8192;  // queue cap while a collector stalls; newest dropped

    ~Tracer();
    // endpoint: full OTLP traces URL, e.g. http://localhost:4318/v1/traces.
    // Empty = disabled. Only http:// is supported (no TLS in this build).
    void init(const std::string& endpoint, const std::string& service_name,
              const std::string& service_version, Poster poster = {});
    bool enabled() const { return enabled_; }
    // Returns the root span's ids (trace_id, span_id) so the caller can
    // write them next to the request log record. A request whose traceparent
    // clears the sampled flag gets ids but is not exported.
    std::pair<std::string, std::string> record(const RequestSpan& r);
    void stop();
    // Counters for /metrics (imp_otlp_*) and tests.
    uint64_t exported_spans() const { return exported_spans_; }
    uint64_t failed_batches() const { return failed_batches_; }
    uint64_t unsampled_requests() const { return unsampled_requests_; }
    uint64_t dropped_spans() const { return dropped_spans_; }

private:
    void worker_();
    void export_batch_(const std::vector<OtlpSpan>& batch);
    bool post_(const std::string& body);

    bool enabled_ = false;
    std::string host_, path_, service_, version_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<OtlpSpan> pending_;
    bool stop_ = false;
    std::thread thread_;
    Poster poster_;
    std::atomic<uint64_t> dropped_spans_{0};
    std::atomic<uint64_t> exported_spans_{0};
    std::atomic<uint64_t> failed_batches_{0};
    std::atomic<uint64_t> unsampled_requests_{0};
    bool warned_ = false;
};
