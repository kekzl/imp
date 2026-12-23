// Shared per-token SSE streaming loop (see stream_driver.h). The dialect
// adapters live in handlers_chat_stream.cpp (OpenAI chat),
// handlers_messages.cpp (Anthropic) and handlers_responses.cpp (Responses).

#include "stream_driver.h"

#include "utils.h"
#include "core/logging.h"
#include "muse_reply.h"
#include "tool_stream_filter.h"
#include "stream_pipeline.h"
#include "reasoning_split.h"
#include "request_timing_log.h"

#include "runtime/request.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>

imp::server::StreamReasoningSplitter make_think_splitter_(const ChatRequestContext& ctx, bool use_reasoning) {
    imp::server::ThinkPhase phase;
    if (ctx.snap.enable_thinking)
        phase = imp::server::ThinkPhase::REASONING;  // <think> in prefill
    else if (use_reasoning && ctx.params.think_budget > 0.0f)
        phase = imp::server::ThinkPhase::SCAN;  // model decides
    else
        phase = imp::server::ThinkPhase::CONTENT;  // no extraction
    // Tools that suppress the thinking default: the template renders a pre-closed think block, but a model
    // that reasons anyway emits only the CLOSER, so a short hold streamed the whole CoT as the answer (found
    // via Claude Code against imp-server; AUDIT_ARCH_2026 E-4): 256 tokens. Without tools, or with the
    // client's explicit enable_thinking=false, 8 tokens released on the first plain word (TTFT 99-126 ->
    // 17-43 ms, Qwen3.8-27B-NVFP4). scan_hold (reasoning_split.h) holds the rule.
    const bool explicit_off = ctx.params.enable_thinking_set && !ctx.params.enable_thinking_requested;
    const imp::server::ScanHold hold = imp::server::scan_hold(ctx.params.has_tools, explicit_off);
    imp::server::StreamReasoningSplitter split(phase, ctx.snap.think_start_id, ctx.snap.think_end_id,
                                               hold.limit);
    split.set_release_on_plain_text(hold.release_on_plain_text);
    if (ctx.params.continue_final && !ctx.snap.enable_thinking)
        split.set_continues_content();
    return split;
}

imp::server::ChannelSplitter make_channel_splitter_(const ChatRequestContext& ctx, const ServerState& state) {
    const int32_t tool_open = ctx.params.has_tools && ctx.snap.channel_open_id >= 0
                                  ? ctx.snap.tok->find_token("<|tool_call>")
                                  : -1;
    return {ctx.snap.channel_open_id, ctx.snap.channel_close_id, tool_open,
            state.default_args.reasoning_format != "none"};
}

const char* nonstream_should_stop_(ServerState& state, ServerRequest& sr,
                                   std::chrono::steady_clock::time_point start,
                                   const std::function<bool()>& client_gone) {
    const char* finish = nullptr;
    if (state.request_timeout > 0 && std::chrono::steady_clock::now() - start > std::chrono::seconds(state.request_timeout)) {
        state.metrics.requests_timed_out++;
        finish = "length";
    } else if (client_gone && client_gone()) {
        state.metrics.requests_cancelled++;
        finish = "cancelled";
    }
    if (finish) {
        sr.cancel();
        state.metrics.observe_unadmitted_queue_wait(sr.t_submit, sr.queue_ms.load(std::memory_order_relaxed));
    }
    return finish;
}

bool stops_skip_reasoning_(const ChatRequestContext& ctx, const ServerState& state) {
    return !ctx.params.stop_sequences.empty() &&
           (imp::server::channel_protocol(ctx.snap.tpl_family) ||
            (ctx.snap.channel_open_id >= 0 && state.default_args.reasoning_format != "none") ||
            ((ctx.snap.is_think_model || ctx.snap.enable_thinking) &&
             state.default_args.reasoning_format == "deepseek"));
}

bool run_stream_loop_(httplib::DataSink& sink, ChatRequestContext& ctx, ServerState& state,
                      const std::shared_ptr<ServerRequest>& server_req, StreamDialect& d,
                      StreamLoopResult& out) {
    const ServerRequestLeave leave(*server_req);
    const auto& stop_sequences = ctx.params.stop_sequences;
    // max_stop_len must come from the FINAL stop list, not ctx.params.max_stop_len: the snapshot
    // phase can inject server-side stops (e.g. the "\nHuman:" guard) after parsing computed it. A
    // stale 0 flushed one byte past pending_text's end, leaking the NUL terminator into SSE deltas.
    size_t max_stop_len = 0;
    for (const auto& s : stop_sequences)
        max_stop_len = std::max(max_stop_len, s.size());
    const bool enable_thinking = ctx.snap.enable_thinking;
    const bool has_tools = ctx.params.has_tools;
    const auto tpl_family = ctx.snap.tpl_family;
    const auto snap_tok = ctx.snap.tok;
    const bool snap_have_template = ctx.snap.have_template;
    const auto& snap_stop_token_ids = ctx.snap.stop_token_ids;
    const auto t_start = ctx.t_start;
    auto t_prev_token = t_start;  // for the per-token ITL observation (#1577)

    const char* finish = nullptr;

    // Buffer for incomplete UTF-8 sequences across token boundaries.
    std::string utf8_buf;
    // Buffered output for stop-sequence matching: text is held back until it
    // provably does not contain (a prefix of) a stop match.
    std::string pending_text;
    bool text_stop_matched = false;

    // Which token produced which bytes of the two holdback buffers (#1588).
    // See stream_pipeline.h for why the live counter cannot answer that.
    imp::stream::TokenSpans pending_spans;
    imp::stream::TokenSpans utf8_spans;

    // Streaming tool-call demux (tool_stream_filter.h): pure state machine detecting ChatML/Llama3/
    // Gemma-4 open markers, parsing completed bodies, and restoring unparseable ones to content.
    imp::server::StreamToolCallFilter tool_filter(tpl_family);
    // Muse Glimmer: headers, reasoning, content and calls from one demux; the filter above stays unused.
    std::optional<imp::server::MuseReplyFilter> muse;
    if (tpl_family == imp::ChatTemplateFamily::MUSE)
        muse.emplace(*snap_tok, ctx.snap.tokens, has_tools);
    // parallel_tool_calls=false: a second streamed call was opened by the
    // filter but is being suppressed (skip its deltas/END too).
    bool stream_call_suppressed = false;

    // Reasoning/content demux (DeepSeek <think>) — shared state machine in
    // reasoning_split.h. enable_thinking also covers text-level thinkers
    // (Nemotron: template-injected "<think>" as plain text, no special token).
    const bool use_reasoning = (state.default_args.reasoning_format == "deepseek" &&
                                (ctx.snap.is_think_model || enable_thinking));
    // reasoning_format none: the raw text, as non-streaming (vLLM without a reasoning parser).
    const bool think_active = use_reasoning;
    imp::server::StreamReasoningSplitter think_split = make_think_splitter_(ctx, use_reasoning);

    // Rejoins characters the tokenizer split across two tokens, before any
    // consumer sees the piece — the think splitter and tool filter match on raw
    // bytes, so half a character must never reach them either.
    Utf8Stitch utf8_stitch;
    OutputMarkerState marker_state;

    imp::server::ChannelSplitter channels = make_channel_splitter_(ctx, state);

    // gpt-oss Harmony streaming filter: routes analysis/commentary channels to the reasoning sink,
    // final to content, stripping control markers and <|start|>role plumbing. hm_buf holds the
    // current channel's bytes so a split multibyte char isn't emitted mid-codepoint (#760); every
    // content byte passes through one of these two sinks, so content_emitted cannot drift from the wire.
    auto send_text = [&](const std::string& chunk) -> bool {
        if (!chunk.empty())
            out.content_emitted = true;
        return d.emit_text(chunk);
    };
    auto send_content_token = [&](const std::string& chunk, int token_index) -> bool {
        if (!chunk.empty())
            out.content_emitted = true;
        return d.emit_content_token(chunk, token_index);
    };

    const bool harmony = (tpl_family == imp::ChatTemplateFamily::HARMONY);
    std::string hm_channel, hm_name, hm_buf, hm_recipient, hm_args;
    bool hm_in_msg = false, hm_reading_name = false, hm_call_open = false;
    if (harmony && ctx.snap.suppress_thinking) {  // the prompt already opened the final channel
        hm_channel = "final";
        hm_in_msg = true;
    }
    auto hm_flush = [&](bool force) -> bool {
        // force (a marker closed the block): an unfinished character is dropped, never sent as raw
        // bytes, which strict clients reject as invalid UTF-8 in the SSE JSON.
        size_t complete = utf8_complete_len(hm_buf);
        if (force && complete < hm_buf.size())
            hm_buf.resize(complete);
        if (complete == 0)
            return true;
        std::string chunk = hm_buf.substr(0, complete);
        hm_buf.erase(0, complete);
        // A channel addressed to `functions.NAME` is a tool call, not text (#1716): routing by channel
        // name alone let "commentary to=functions.X" match neither the reasoning nor content branch,
        // dropping the arguments from the stream.
        if (hm_call_open) {
            hm_args += chunk;
            return d.on_call_args_delta(chunk);
        }
        if (hm_channel == "analysis" || hm_channel == "commentary")
            return d.harmony_reasoning_on ? d.emit_reasoning(chunk) : true;
        return send_text(chunk);
    };
    // Close an open call: record the arguments and let the dialect close its
    // frame, exactly as the tag path does at CALL_END.
    auto hm_close_call = [&]() -> bool {
        if (!hm_call_open)
            return true;
        hm_call_open = false;
        if (!out.tool_calls.empty())
            out.tool_calls.back().arguments = hm_args;
        hm_args.clear();
        return d.on_call_end(out.tool_calls.empty() ? nullptr : &out.tool_calls.back());
    };

    // flush_text: emits confirmed holdback text up to a byte position, one emission per token so the
    // dialect can attach that token's logprob (#1588). `up_to` (from the stop matcher) can land
    // mid-token; the remainder then ships as one chunk with index -1 rather than a guessed index.
    auto flush_text = [&](size_t up_to) -> bool {
        up_to = std::min(up_to, pending_text.size());  // never read past the buffer
        if (up_to == 0)
            return true;
        for (const auto& e : pending_spans.flush(up_to)) {
            if (!send_content_token(pending_text.substr(e.offset, e.length), e.token_index))
                return false;
        }
        pending_text.erase(0, up_to);
        return true;
    };

    // flush_buffered_content: flushes held content before a tool call (or direct text) to preserve
    // stream order. A complete stop match cannot be pending here - the normal path already checked
    // after every append.
    auto flush_buffered_content = [&]() -> bool {
        if (stop_sequences.empty()) {
            size_t complete = utf8_complete_len(utf8_buf);
            if (complete > 0) {
                std::string chunk = utf8_buf.substr(0, complete);
                utf8_buf.erase(0, complete);
                if (!send_text(chunk))
                    return false;
            }
        } else if (!pending_text.empty()) {
            // Whole buffer: call markup follows, so a held partial stop cannot complete. Keeping
            // the "\nHuman" tail dropped up to 5 bytes before every call (#2807).
            if (!flush_text(pending_text.size()))
                return false;
        }
        return true;
    };

    // Counts one output token and takes its timing: the first sets ttft and the queue wait (#1580), every
    // later one is an ITL observation (#1577). Also for text-less ignore_eos stop tokens (ttft read 0.0).
    auto count_output_token = [&] {
        out.n_output_tokens++;
        auto t_tok = std::chrono::high_resolution_clock::now();
        if (out.n_output_tokens == 1) {
            out.ttft_ms = std::chrono::duration<double, std::milli>(t_tok - t_start).count();
            const double q = server_req->queue_ms.load(std::memory_order_relaxed);
            ctx.trace.queue_ms = q;  // the span's `queue` child
            if (q >= 0.0)
                state.metrics.record_queue_wait(ctx.log_endpoint, q / 1000.0);
        } else {
            state.metrics.record_inter_token(ctx.log_endpoint,
                                             std::chrono::duration<double>(t_tok - t_prev_token).count());
        }
        t_prev_token = t_tok;
    };

    // Reply segments in stream order. A last text segment returns in `tail` for the normal content path
    // (stop holdback, per-token logprobs); false = the client is gone.
    using SegKind = imp::server::StreamToolCallFilter::Segment::Kind;
    auto send_segments = [&](imp::server::StreamToolCallFilter::Result segs, std::string& tail) -> bool {
        for (size_t si = 0; si < segs.size(); ++si) {
            auto& seg = segs[si];
            if (seg.kind == SegKind::TEXT) {
                if (si + 1 == segs.size()) {
                    tail = std::move(seg.text);  // trailing content
                } else {
                    if (!flush_buffered_content())
                        return false;
                    if (!send_text(seg.text))
                        return false;
                }
                continue;
            }
            if (seg.kind == SegKind::REASONING) {
                if (d.harmony_reasoning_on && (!flush_buffered_content() || !d.emit_reasoning(seg.text)))
                    return false;
                continue;
            }
            // parallel_tool_calls=false: stream at most one tool call.
            // (For a streamed call the gate fires at CALL_BEGIN, so the
            // later deltas/END of a suppressed call are skipped too.)
            if (!ctx.params.parallel_tool_calls &&
                ((seg.kind == SegKind::CALL && !out.tool_calls.empty()) ||
                 (seg.kind == SegKind::CALL_BEGIN && !out.tool_calls.empty()) ||
                 (seg.kind != SegKind::CALL && stream_call_suppressed))) {
                if (seg.kind == SegKind::CALL_BEGIN)
                    stream_call_suppressed = true;
                if (seg.kind == SegKind::CALL_END)
                    stream_call_suppressed = false;
                continue;
            }

            if (seg.kind == SegKind::CALL_BEGIN) {
                // A streamed call opens its dialect frame immediately; argument bytes follow as
                // CALL_ARGS_DELTA segments while still generating - previously the whole body buffered
                // until the
                // close tag, producing 20-60s of zero SSE bytes on a large code-edit call.
                ParsedToolCall tc = std::move(seg.call);
                tc.id = next_call_id(state.next_tool_call_id);
                if (!flush_buffered_content())
                    return false;
                out.tool_calls.push_back(std::move(tc));
                out.tool_calls_emitted = true;
                if (!d.on_call_begin(out.tool_calls.back()))
                    return false;
                continue;
            }
            if (seg.kind == SegKind::CALL_ARGS_DELTA) {
                if (!d.on_call_args_delta(seg.text))
                    return false;
                continue;
            }
            if (seg.kind == SegKind::CALL_END) {
                // Deltas already on the wire — record the full arguments
                // for bookkeeping; the dialect closes its frame.
                if (!out.tool_calls.empty())
                    out.tool_calls.back().arguments = std::move(seg.call.arguments);
                if (!d.on_call_end(out.tool_calls.empty() ? nullptr : &out.tool_calls.back()))
                    return false;
                continue;
            }

            // SegKind::CALL — buffered call (non-JSON layouts): the
            // dialect emits the whole call (open + arguments + close).
            ParsedToolCall tc = std::move(seg.call);
            tc.id = next_call_id(state.next_tool_call_id);
            restore_raw_string_params(tc, ctx.params.tools);
            if (!flush_buffered_content())
                return false;
            out.tool_calls.push_back(std::move(tc));
            out.tool_calls_emitted = true;
            if (!d.on_call_buffered(out.tool_calls.back()))
                return false;
        }
        return true;
    };

    auto request_start = std::chrono::steady_clock::now();
    auto last_keepalive = request_start;
    for (;;) {
        // Re-checks `finish` here (not just at the loop's trailing break): is_last sets it, but a
        // think/reasoning/channel `continue` earlier in the per-token path can skip that trailing break,
        // leaving the terminal SSE frame ([DONE]) unsent (#755/#757).
        if (finish)
            break;

        // Check client disconnect.
        if (!sink.is_writable()) {
            server_req->cancel();
            state.metrics.requests_cancelled++;
            state.metrics.observe_unadmitted_queue_wait(server_req->t_submit,
                                                        server_req->queue_ms.load(std::memory_order_relaxed));
            finish = "cancelled";
            break;
        }

        // A server --request-timeout reports finish="length" on the wire (no OpenAI enum member for "the
        // server gave up", #1590) but is now COUNTED (#1640) - previously invisible, a timing-out server
        // under load looked identical to clients asking for short answers.
        if (state.request_timeout > 0) {
            auto elapsed = std::chrono::steady_clock::now() - request_start;
            if (elapsed > std::chrono::seconds(state.request_timeout)) {
                server_req->cancel();
                state.metrics.requests_timed_out++;
                state.metrics.observe_unadmitted_queue_wait(server_req->t_submit,
                                                            server_req->queue_ms.load(
                                                                std::memory_order_relaxed));
                IMP_LOG_WARN(
                    "request ended at --request-timeout (%d s); the client sees "
                    "finish_reason=length, which is indistinguishable from a spent "
                    "token budget - see imp_requests_timed_out_total",
                    state.request_timeout);
                finish = "length";
                out.error_type = "timeout_error";
                out.error_message = "request exceeded the server's --request-timeout of " +
                                    std::to_string(state.request_timeout) + " s";
                break;
            }
        }

        // Read next token from the batching engine (with timeout).
        TokenEvent evt{};
        if (!server_req->pop_token(evt)) {
            // Emits a dialect keepalive every ~10s while no token is ready (long prefill / queued) so
            // reverse proxies and SDK idle-timeouts don't kill the connection. A failed write means the
            // client is gone - cancel like a disconnect.
            auto now = std::chrono::steady_clock::now();
            if (now - last_keepalive > std::chrono::seconds(10)) {
                last_keepalive = now;
                if (!d.keepalive()) {
                    server_req->cancel();
                    state.metrics.requests_cancelled++;
                    state.metrics.observe_unadmitted_queue_wait(server_req->t_submit,
                                                                server_req->queue_ms.load(
                                                                    std::memory_order_relaxed));
                    finish = "cancelled";
                    break;
                }
            }
            continue;  // timeout — loop back to check disconnect/timeout
        }

        if (evt.token_id < 0) {
            // Finish event with no token.
            finish = evt.finish_reason ? evt.finish_reason : "stop";
            break;
        }

        int32_t token = evt.token_id;

        // Drops structural stop tokens that slip through: StopAndSnapshot::should_stop's think-block
        // implicit close passes one EOS-like token through to recover from empty thinking, which must not
        // render as "<|im_end|>"/"<|endoftext|>" in user-visible content.
        bool is_structural_stop = (snap_tok->is_eos(token));
        if (!is_structural_stop && snap_have_template) {
            for (int32_t stop_id : snap_stop_token_ids) {
                if (token == stop_id) {
                    is_structural_stop = true;
                    break;
                }
            }
        }
        // Thinking off keeps <think> as a provisional stop id, yet a model that always reasons
        // (Phi-4-reasoning) opens with it anyway: dropped here, the splitter never saw the opener and
        // streamed the whole chain of thought as content while non-stream split it at </think>.
        const bool think_opener = think_active && token == ctx.snap.think_start_id;
        // ignore_eos (vLLM semantics): EOS and stop tokens count as output
        // tokens and carry no text; only max_tokens ends the request.
        if (ctx.params.ignore_eos && is_structural_stop && !think_opener) {
            count_output_token();
            if (evt.is_last) {
                finish = evt.finish_reason ? evt.finish_reason : "length";
                break;
            }
            continue;
        }
        if (!evt.is_last && is_structural_stop && !think_opener)
            continue;

        // Check stop conditions (EOS/stop tokens already detected by engine).
        if (evt.is_last) {
            // The engine marked this as the last token. Don't emit EOS/stop
            // tokens — they're structural, not content.
            if (snap_tok->is_eos(token)) {
                finish = evt.finish_reason ? evt.finish_reason : "stop";
                break;
            }
            bool is_stop = false;
            if (snap_have_template) {
                for (int32_t stop_id : snap_stop_token_ids) {
                    if (token == stop_id) {
                        is_stop = true;
                        break;
                    }
                }
            }
            if (is_stop) {
                finish = evt.finish_reason ? evt.finish_reason : "stop";
                break;
            }
            // Not a stop token — emit it, then finish after this iteration.
            finish = evt.finish_reason ? evt.finish_reason : "length";
        }

        count_output_token();
        // A token can end mid-character; hold the partial bytes until the next
        // one completes them, or the delta ships half a character as U+FFFD.
        const std::string raw_piece = decode_chat_piece(*snap_tok, ctx.snap.output_aliases, token,
                                                        &marker_state);
        const bool hm_marker = harmony && (raw_piece == "<|channel|>" || raw_piece == "<|message|>" ||
                                           raw_piece == "<|end|>" || raw_piece == "<|return|>" ||
                                           raw_piece == "<|start|>" || raw_piece == "<|call|>");
        const bool marker = hm_marker || (muse && muse->is_marker(token));
        if (marker)
            utf8_stitch.discard();
        std::string piece = marker ? raw_piece : utf8_stitch.feed(raw_piece);

        // gpt-oss Harmony channel routing. Markers arrive as atomic
        // special-token pieces.
        if (harmony) {
            if (hm_marker) {
                if (hm_in_msg && !hm_flush(/*force=*/true))
                    return false;
                if (piece == "<|channel|>") {
                    hm_reading_name = true;
                    hm_in_msg = false;
                    hm_name.clear();
                } else if (piece == "<|message|>") {
                    // Harmony header shape: `NAME [to=RECIPIENT] [<|constrain|>FMT]`. Must split on
                    // whitespace to
                    // separate the channel name from the recipient - taking the whole string as the name is
                    // how a
                    // tool call used to disappear.
                    size_t s = hm_name.find_first_not_of("\n\r\t ");
                    hm_recipient.clear();
                    if (s == std::string::npos) {
                        hm_channel.clear();
                    } else {
                        size_t sp = hm_name.find_first_of("\n\r\t ", s);
                        hm_channel = hm_name.substr(s, sp == std::string::npos ? std::string::npos : sp - s);
                        const size_t to = hm_name.find("to=functions.", s);
                        if (to != std::string::npos) {
                            const size_t b = to + 13;
                            size_t e2 = hm_name.find_first_of("\n\r\t <", b);
                            hm_recipient = hm_name.substr(b, e2 == std::string::npos ? std::string::npos
                                                                                     : e2 - b);
                        }
                    }
                    hm_reading_name = false;
                    hm_in_msg = true;
                    if (!hm_recipient.empty()) {
                        ParsedToolCall tc;
                        tc.name = hm_recipient;
                        tc.id = next_call_id(state.next_tool_call_id);
                        if (!flush_buffered_content())
                            return false;
                        out.tool_calls.push_back(std::move(tc));
                        out.tool_calls_emitted = true;
                        hm_call_open = true;
                        hm_args.clear();
                        if (!d.on_call_begin(out.tool_calls.back()))
                            return false;
                    }
                } else {  // <|end|> / <|return|> / <|start|> / <|call|>: close
                    if (!hm_close_call())
                        return false;
                    hm_in_msg = false;
                    hm_reading_name = false;
                    hm_channel.clear();
                    hm_recipient.clear();
                }
                continue;
            }
            if (hm_reading_name) {  // channel name between <|channel|> and <|message|>
                hm_name += piece;
                continue;
            }
            if (!hm_in_msg)  // role text / inter-block plumbing
                continue;
            if (hm_call_open || hm_channel != "final") {
                out.n_reasoning_tokens += !hm_call_open && d.harmony_reasoning_on ? 1 : 0;
                hm_buf += piece;
                if (!hm_flush(/*force=*/false))
                    return false;
                continue;
            }
            // Final channel = the answer: the normal content path below, so stop sequences and
            // per-token logprobs apply (both skipped Harmony: stop never matched, logprobs empty).
        }

        // Gemma-4 channels: the thought is reasoning, header and markers go.
        if (channels.active()) {
            auto ch = channels.feed(std::move(piece), token);
            if (channels.splits())
                out.n_reasoning_tokens = channels.reasoning_tokens();
            if (!ch.reasoning.empty() && !d.emit_reasoning(ch.reasoning))
                return false;
            if (ch.content.empty())
                continue;
            piece = std::move(ch.content);
        }

        // Reasoning/content demux (DeepSeek <think>): routes reasoning to the dialect's reasoning sink,
        // returns the user-visible content for this step (empty when the whole piece was reasoning or
        // still held for boundary detection).
        if (think_active && !harmony) {
            const bool held = piece.empty() && utf8_stitch.holding();
            auto rs = think_split.feed(std::move(piece), token, held);
            out.n_reasoning_tokens += rs.reasoning_tokens;
            if (!rs.reasoning.empty() && !d.emit_reasoning(rs.reasoning))
                return false;
            if (rs.content.empty()) {
                // A tool-call opener while SCAN is still holding output settles the question (a call is never
                // reasoning): release the hold immediately, or the whole call would buffer and its argument
                // deltas would never stream.
                if (has_tools && think_split.phase() == imp::server::ThinkPhase::SCAN &&
                    scan_tool_tag(think_split.held(), tpl_family).kind == ToolTagScan::Kind::OPEN) {
                    rs = think_split.flush_scan();
                }
                if (rs.content.empty())
                    continue;
            }
            piece = std::move(rs.content);
        }

        // With tools present, the streaming tool-call filter returns user-visible content and completed
        // calls in stream order; content after the last call falls through to the normal emission path.
        if ((has_tools && !harmony) || muse) {
            auto segs = muse ? muse->feed(token, piece) : tool_filter.feed(std::move(piece));
            piece.clear();
            if (muse)
                out.n_reasoning_tokens = muse->reasoning_tokens();
            if (!send_segments(std::move(segs), piece))
                return false;
            if (piece.empty())
                continue;
        }

        // Normal content emission (no tool tag detected).
        if (stop_sequences.empty()) {
            // No stop sequences: stream directly (with UTF-8 buffering).
            utf8_buf += piece;
            utf8_spans.append(piece.size(), static_cast<int>(evt.pos));
            size_t complete = utf8_complete_len(utf8_buf);
            if (complete > 0) {
                for (const auto& e : utf8_spans.flush(complete)) {
                    if (!send_content_token(utf8_buf.substr(e.offset, e.length), e.token_index))
                        return false;
                }
                utf8_buf.erase(0, complete);
            }
        } else {
            // Buffer text and check for stop matches via the pure holdback
            // pipeline (stream_pipeline.h). It returns the safe-to-emit prefix
            // and whether a complete stop sequence is present.
            pending_text += piece;
            pending_spans.append(piece.size(), static_cast<int>(evt.pos));
            auto hd = imp::stream::holdback_decision(pending_text, max_stop_len, stop_sequences);
            if (!flush_text(hd.flush_len))
                return false;
            if (hd.complete_match) {
                text_stop_matched = true;
                server_req->end_answered();
                if (hd.matched_index >= 0 && static_cast<size_t>(hd.matched_index) < stop_sequences.size())
                    out.stop_sequence = stop_sequences[hd.matched_index];
                finish = "stop";
                break;
            }
        }

        // Break after processing the last non-EOS token from batching engine.
        if (finish)
            break;
    }

    // Harmony: flush the final channel's tail (the final block usually ends at
    // EOS/<|return|> with no trailing <|end|>). The other buffers below stay
    // empty for harmony, so they're no-ops.
    if (harmony && !hm_buf.empty())
        hm_flush(/*force=*/true);

    // Flush the splitter's held tail at stream end: buffered reasoning -> the
    // reasoning sink, any held/undecided content -> the content flush below.
    // No token span for these bytes: the splitter reorders bytes between its sinks (token_index -1).
    std::string think_tail;
    if (think_active) {
        auto rs = think_split.finish();
        if (!rs.reasoning.empty())
            d.emit_reasoning(rs.reasoning);
        think_tail = std::move(rs.content);
    }

    // reasoning_truncated: max_tokens exhausted while still reasoning, no content produced
    // (finish=="length" only - a model that hit EOS naturally mid-think already delivered its
    // reasoning). The chat dialect surfaces a notice on this flag.
    const bool still_reasoning = channels.in_reasoning() ||
                                 (think_active && think_split.phase() == imp::server::ThinkPhase::REASONING);
    out.reasoning_truncated = still_reasoning && !(channels.active() && out.content_emitted) &&
                              utf8_buf.empty() && think_tail.empty() && pending_text.empty() && finish &&
                              std::strcmp(finish, "length") == 0;

    // SCAN never decided (a short reply with tools): its text is the answer and met no stop check yet.
    if (!think_tail.empty() && !stop_sequences.empty() && !text_stop_matched && !tool_filter.mid_tool()) {
        const auto hd = imp::stream::holdback_decision(think_tail, 0, stop_sequences);
        if (hd.complete_match) {
            think_tail.resize(hd.flush_len);
            out.stop_sequence = stop_sequences[static_cast<size_t>(hd.matched_index)];
            finish = "stop";
        }
    }

    // Held bytes leave in stream order: the stop holdback (oldest), then the tool filter's unclosed
    // call text, then the splitter tail (newest). The holdback went last before: an unclosed call
    // after "in `/work`." shipped as "in `/wor" + call text + "k`.\n\n" (Codex, Qwen3.8-Flash-Next).
    if (!pending_text.empty() && !text_stop_matched)
        flush_text(pending_text.size());

    if (muse && !text_stop_matched) {
        std::string tail;
        (void)send_segments(muse->finish(finish), tail);
        utf8_buf += tail;
    }

    // A buffered call the model ended at EOS without its close marker is still a call; one cut by
    // max_tokens ships with its closed parameters and finish "length" (tool_use + max_tokens, as
    // vLLM streams it). Anything else restores as text below.
    ParsedToolCall eos_call;
    if (has_tools && tool_filter.mid_tool() && !text_stop_matched &&
        (ctx.params.parallel_tool_calls || out.tool_calls.empty()) &&
        tool_filter.finish_unclosed_call(finish, eos_call)) {
        eos_call.id = next_call_id(state.next_tool_call_id);
        restore_raw_string_params(eos_call, ctx.params.tools);
        flush_buffered_content();
        out.tool_calls.push_back(std::move(eos_call));
        out.tool_calls_emitted = true;
        d.on_call_buffered(out.tool_calls.back());
    } else if (has_tools && tool_filter.mid_tool() && !out.tool_calls_emitted) {
        // Handle incomplete tool call at end (max_tokens hit while in tag/body):
        // release the held raw text as content, finish_reason stays "length".
        std::string leftover = tool_filter.finish();
        if (!leftover.empty())
            utf8_buf += leftover;
    }
    utf8_buf += think_tail;
    // A STREAMED call cut off mid-arguments: its open frame + deltas are
    // already on the wire (nothing restorable) — record what was streamed for
    // bookkeeping; the client sees finish_reason=length.
    if (has_tools && tool_filter.call_open() && !out.tool_calls.empty() &&
        out.tool_calls.back().arguments.empty()) {
        out.tool_calls.back().arguments = tool_filter.streamed_arguments();
    }

    // Flush any remaining buffers (skip after a text-level stop match or when
    // tool calls were emitted).
    // Held tails go out after a tool call too: the text before them already streamed (#2807).
    if (!utf8_buf.empty() && !text_stop_matched) {
        for (const auto& e : utf8_spans.flush(utf8_buf.size()))
            send_content_token(utf8_buf.substr(e.offset, e.length), e.token_index);
    }
    if (!pending_text.empty() && !text_stop_matched)
        flush_text(pending_text.size());

    if (!finish)
        finish = out.tool_calls_emitted ? "tool_calls" : "length";
    else if (out.tool_calls_emitted && std::strcmp(finish, "stop") == 0)
        finish = "tool_calls";

    // "capacity" (a KV drop after the 200 went out) and "internal_error" (a failed step, D-1) end the
    // stream on an error event carrying the non-streaming body; no dialect has a finish for them (#1552).
    if (!out.error_type) {
        out.error = engine_finish_error_(state, server_req->request.get(), finish);
        if (out.error.status) {
            const json& e = out.error.envelope["error"];
            out.error_type = anthropic_error_type_for(e.value("type", ""), out.error.status);
            out.error_message = e.value("message", "");
        }
    }
    out.finish = finish;
    return true;
}

void write_openai_stream_error_(httplib::DataSink& sink, const EngineFinishError& err) {
    const std::string frame = "data: " + dump_safe(err.envelope) + "\n\ndata: [DONE]\n\n";
    sink.write(frame.data(), frame.size());
    sink.done();
}

void finish_stream_accounting_(ServerState& state, ChatRequestContext& ctx,
                               const std::shared_ptr<imp::Request>& active_req, const StreamLoopResult& out,
                               const std::string& req_id, const char* label) {
    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - ctx.t_start).count();
    int cached = (active_req && active_req->cached_tokens > 0) ? active_req->cached_tokens : 0;
    int n_prompt_tokens = ctx.snap.n_prompt_tokens;
    IMP_LOG_INFO("[%s] %s%d prompt + %d completion tokens, %.1f ms (%s)", req_id.c_str(), label,
                 n_prompt_tokens, out.n_output_tokens, ms,
                 imp_server::request_timing_fields(out.n_output_tokens > 0 ? out.ttft_ms : -1.0,
                                                   ctx.trace.queue_ms, cached, ctx.log_client_request_id)
                     .c_str());
    state.metrics.record_completion(ctx.log_endpoint, ms, out.n_output_tokens > 0 ? out.ttft_ms : -1.0,
                                    n_prompt_tokens, out.n_output_tokens, cached);

    // Inter-token latency is observed per token inside the loop (#1577).

    // Streaming response content is not accumulated across SSE chunks, so the
    // JSONL `response` field stays null. The request body, token counts,
    // finish reason, and latency still reflect everything the client did.
        ctx.trace.model = ctx.snap.model_name;
    ctx.trace.stream = true;
    ctx.trace.ttft_ms = out.n_output_tokens > 0 ? out.ttft_ms : -1.0;
    ctx.trace.cached_tokens = cached;
    if (active_req)
        ctx.trace.set_spec(active_req->spec_drafted, active_req->spec_accepted, active_req->spec_verifies);
    log_request_jsonl(state, ctx.log_skip, ctx.t_log_start, req_id, ctx.log_endpoint, ctx.log_client_ip,
                      ctx.log_raw_body, ms, n_prompt_tokens, out.n_output_tokens, out.finish, json(),
                      ctx.log_client_request_id, &ctx.trace);
}
