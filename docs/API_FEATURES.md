<!--
layer: L1
audience: operators
verified: 2026-12-07
commit: 83cc897b
-->

# API features

Constrained decoding, tool calling, thinking/reasoning, images and fill-in-the-middle; audio input (`input_audio`): [`MODELS.md`](MODELS.md#audio). Endpoints, sampling fields, metrics, prompt caching, request tracing, errors: [`API.md`](API.md).

## Constrained decoding

Four flavours, all enforced by masking at decode time rather than by
post-validation.

| form | status |
|---|---|
| `response_format: {"type": "json_object"}` | ✅ |
| `response_format: {"type": "json_schema", ...}` | ✅ whole-token validated. An `integer` is bounded at 19 digits (int64's width): unbounded, the sampler could stay in the digit state above temperature 0 and emit a 40-digit population (#1540). `enum`/`const` members may be strings, numbers, booleans or `null`; a non-string member is emitted exactly as written (`1.0` does not match `1`). Pydantic / Zod shapes: `anyOf`/`oneOf`, type arrays and `nullable` (`Optional[T]`), `$ref`/`$defs`, `allOf` over objects or one `$ref`, `prefixItems` (tuples), `additionalProperties` schemas (`Dict[str, T]`), `minProperties`/`maxProperties`, `minimum`/`maximum`/`exclusive*` (exact decimal); a schema without a type (`Any`) and an array without `items` take any JSON value |
| `response_format: {"type": "regex"}` / `guided_regex` | ✅ |
| `response_format: {"type": "grammar"}` / `grammar` / `guided_grammar` | ✅ GBNF, a pushdown simulator, so recursive and bracket-balanced formats work |

**A constraint imp cannot compile is a `400`, not an unconstrained answer.** That changed in v0.23.0 and it is a breaking difference from servers that log the rejection and answer anyway.

- Left recursion, undefined rules and a missing `root` are rejected at compile time.
- Since #1567, the JSON-Schema assertion keywords imp does not enforce are rejected too.
- Which ones, and the three shapes accepted with a weaker guarantee than asked for: [`LIMITATIONS.md`](LIMITATIONS.md#known-bad-and-known-limited-behaviour).

All four forms are carried by `/v1/responses` as `text.format` too.

- Until #1930 that transform mapped only `json_object` and `json_schema` and wrote nothing for the rest, so the same `regex` or `grammar` request was constrained on `/v1/chat/completions` and free text on `/v1/responses`, at 200.
- A `text.format` or a `tool_choice` shape the transform cannot map is now a `400` naming it, rather than a field deleted before the parser's own check could see it.
- `/v1/chat/completions` answers the same way since 2026-12-07: a `tool_choice` object with a `type` other than `function` (`allowed_tools`, `custom`) is a `400`; it ran as `auto` before (Qwen4 `allowed_tools` mode `required`: 0/3 calls).

Schema, regex and grammar inputs are bounded: nesting past 64 levels, a `{n,m}`
repeat above 1024, or a pattern needing more than 100k NFA states is a `400`
rather than a stack overflow or an allocation storm (#1608, #1609).

Constrained replies parse even when they hit `max_tokens`: the closer-narrowing
and the no-closer-after-comma rules used to cancel each other out and release the
constraint entirely.

## Tool calling

✅. Tested: `make test-agents-external` (aider on OpenAI, Claude Code on Anthropic, Agents SDK on `/v1/responses`).

`tool_choice` that contradicts the request is a `400`: naming a function absent
from `tools`, or `"required"` with no tools. Since 2026-12-07 (B-179) also: a function choice without a name, a non-string non-object `tool_choice`, a string other than `auto` / `none` / `required`, a forced name `tools` lists twice, an Anthropic `tool_choice` of unknown type or `{"type":"tool"}` without `name`, and a forced / required call whose tool `parameters` the constraint builder cannot bind (an unresolvable `$ref`, a key the XML dialect cannot write): each ran as `auto` or a prompt hint with 200 before.

`tool_choice: "none"` keeps the tool definitions in the prompt, as vLLM does by default, and no call is parsed: the prompt prefix stays the one of the `auto` turns, so the prefix cache holds (before 2027-01-01 the definitions were dropped and the whole conversation ran through prefill again).

**`tool_choice` that this server cannot enforce is also a `400`** (#1592), with
`code: "tool_choice_unenforceable"`. The decode FSM constrains the tool envelope
only where the loaded model's chat template has a grammar for it:

| `tool_choice` | enforced on |
|---|---|
| `"required"` | `chatml`, `muse` |
| a named function | `chatml`, `llama3`, `harmony` (gpt-oss), `muse` |
| `"auto"` / `"none"` / absent | nothing to enforce, every family |

Gemma-4 (`gemma` with the `<|tool_call>` token) serves `"required"` and a named function unconstrained and parses the reply as `"auto"`, as vLLM's `gemma4` parser does (`supports_required_and_named = False`, B-143): a call to another declared function comes back as that call, a reply without a call as content. gemma-3 has no `<|tool_call>` token: both stay a 400 there, the body naming the family and the families that enforce.

Named-function envelopes forced on the bare-args families (#2279), body = the function's `parameters` schema as JSON; a function without `properties` takes exactly `{}` (every enforcing family; before #3611 / #3614 it fell back to a prompt hint with 200):

| family | forced open literal | close |
|---|---|---|
| `llama3` | `<function=NAME>` | `</function>` |
| `harmony` | `<\|channel\|>commentary to=functions.NAME <\|constrain\|>json<\|message\|>` | `<\|call\|>` |

`muse` (Muse Glimmer), forced call = regex over the whole reply (`tools/imp-server/tool_call_atem_pattern.cpp`):

| item | rule |
|---|---|
| shape | one `to=NAME` message with one `<atem:function_calls>` block, no reasoning before it |
| parameters | required ones present, scalars and enums typed, strings free, arrays / objects from their bracket on |
| pattern above 8 KiB | one untyped body for all tools |
| `response_format` / regex / grammar together with tools | 400 |

On every other family (measurement: 10 requests @ temperature 0.7 with one `get_weather` function):

| model | family | `tool_choice` | tool calls |
|---|---|---|---|
| gemma-3-12b Q4_K_M | `gemma` | `required` / named | **0 / 10** each |
| gemma-4-26B Q4_K_M | `gemma` | `required` | **0 / 10** (before B-143: now runs as `auto`) |
| gpt-oss-20b MXFP4 | `harmony` | `required` / named | **0 / 10** each |
| Qwen3-4B Q8_0 | `chatml` | `required` / named | 10 / 10 each |

`"auto"` is not enforced: a best-effort call is what `auto` asks for. Gemma-4 (26B-A4B NVFP4, E4B BF16): 20 of 20 since B-143, 0 of 20 while the engine banned `<|tool_call>`.

Opt-in: a tool with `strict: true` (OpenAI `function.strict`, Anthropic tool `strict` on `/v1/messages`) under `auto` on a `<tool_call>` family constrains the call body once the model opens `<tool_call>` (`collect_strict_tool_constraint`, `tools/imp-server/tool_call.cpp`).

- A strict tool whose schema cannot be constrained is a 400 (`param: tools`).
- On an XML dialect (Qwen3.6, Qwen4) a non-strict tool next to a strict one is held to its declared parameter names only. If it declares none (`{"type":"object"}`) or allows more (`additionalProperties`), the whole set runs unconstrained.
- Together with `response_format` `json_object` / `json_schema` (as vLLM): after the think block the reply is tool calls or that JSON, no free text around either.
- Families without that wrapper (Llama 3, gpt-oss, Gemma, Muse) constrain a call only when it is forced. Under `auto` they log one WARN and run it unconstrained.

**`response_format` JSON beside tools under `auto` needs a strict tool for calls (as vLLM).** Without a tool that has `strict: true` the reply is always the JSON and the model cannot call a tool; imp logs one WARN. `"required"` or a named function drops the response format.

**One whole-reply constraint per request.** Two of `response_format` JSON, `guided_regex` and `grammar` are a 400. A regex or grammar beside tools under `auto` masks from the first token (as vLLM), so a call fits only if the pattern spells it; imp logs one WARN.

**gpt-oss calls tools** (#1716). Envelope: channel with recipient, not tag:

```
<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city":"Berlin"}<|call|>
```

Measurement on `gpt-oss-20b-mxfp4`, `tool_choice: "auto"` (10 requests each):

| path | before | after |
|---|---|---|
| `/v1/chat/completions` | 0 / 10 | **10 / 10** |
| the same, streaming | 0 / 10 | **10 / 10** |

`tool_choice: "required"` on `harmony` and `gemma` is still a 400 (the name sits in the envelope header and the FSM has no name enum there); a named function is forced (#2279).
A call cut off by `max_tokens` still arrives as `tool_calls` / `tool_use` with `finish_reason: "length"` / `stop_reason: "max_tokens"`, as vLLM streams it: a JSON body carries the arguments sent so far, an XML `<parameter=` or GLM `<arg_key>` body its closed parameters (a cut freeform body is `{}`); a call cut before its name closes stays text.

Muse Glimmer, thinking off (`enable_thinking: false`, `think_budget: 0`, `reasoning_effort` `none` / `off`, Anthropic `disabled`):

| request | prompt | reasoning |
|---|---|---|
| no tools, or `tool_choice: "none"` | opens the answer; the effort line stays the one of the other turns (Anthropic: send the same `output_config.effort`), so the prefix cache holds | none |
| callable tools | effort `low`, the template has no off | runs; `enable_thinking: false` drops it (as gpt-oss) |

Muse `reasoning_effort` `minimal` = `low`; outside `low`..`xhigh` it is a 400.

Reasoning models separate their chain of thought into `reasoning_content` (Anthropic: `thinking`) rather than emitting it as the answer.

- On streaming, with thinking off: stream scans first tokens for `<think>` the model may open anyway.
- Without tools: releases on first word (client-side TTFT on Qwen3.8-27B-NVFP4, 27-token prompt, 97-105 -> 32-62 ms).
- With tools: holds up to 256 tokens so chain of thought does not stream as answer.

**On `/v1/messages`, thinking follows vLLM** (`serving.py` `_handle_thinking`; opt-in from #1541 until 2026-11).

- Without `thinking` field: the template default; a model that reasons returns a thinking block first.
- `{"type":"disabled"}` / `"between_tools"`: `reasoning_effort` `"none"` (stamps `enable_thinking=false`), over `output_config.effort`. Probed at load like vLLM's `DisabledThinkingEffortResolver`: `"low"` where the template rejects `"none"` (Harmony) or renders it like a thinking effort. The startup log names the pick. Whatever a model reasons anyway comes back as a thinking block.
- `output_config.effort` picks the template's `reasoning_effort`: the same level, else the next higher one listed, else the highest. Qwen3.8 (`xhigh`, `medium`, `low`): `high` and `max` render `xhigh`. It changes the system prompt, so keep it fixed within a session or the prefix cache misses.
- `output_config.format` (and the deprecated top-level `output_format`) `{"type":"json_schema","schema":...}` is the chat `response_format` json_schema; another format type is a `400`. Read by nothing before 2026-12-07: the reply came back unconstrained.
- A tool with a `type` other than `custom` (Anthropic-defined `bash_20250124`, `text_editor_*`, server tools such as `web_search_*`) is a `400`. Before, it became a function without a schema.
- Measured 2026-11-29, 20 prompts, temperature 0, same on both transports:

| model, `max_tokens` | request `thinking` | empty text | thinking block | output tokens |
|---|---|---|---|---|
| Qwen3-8B-NVFP4-cortecs, 512 | absent | 0/20 | 20/20 | 6770 |
| | `{"type":"disabled"}` | 0/20 | 0/20 | 1812 |
| | `{"type":"adaptive","display":"omitted"}` | 0/20 | 20/20 | 6770 |
| Inkling-2-Mini, 200 | absent | 0/20 | 20/20 | 2596 |
| | `{"type":"disabled"}` (effort `none`) | 0/20 | 20/20 | 1844 |

Inkling-2-Mini reasons at effort `none` too (marker protocol); while the opt-in dropped that block, absent and disabled returned 2/20 empty texts (3160 output tokens).
On `/v1/chat/completions` the reasoning is a separate `reasoning_content` field; `reasoning_effort: "none"` also turns thinking off there unless `enable_thinking` is set (vLLM).

A prior assistant message may carry its `reasoning_content` back (the Anthropic dialect folds `thinking` blocks into it); the Jinja template decides whether to render it (Qwen3.8 keeps it, `preserve_thinking`).

- Sending it back is what lets a hybrid (GDN) model restore its recurrent state at the end of the previous reply instead of at the prompt boundary (transcript snapshot, always on).
- The reply then re-tokenizes exactly, a forced think end included (it emits `"\n"` before `</think>` like the model's own close).
- Where the model wrote a non-canonical BPE split, the server splices the ids it forwarded instead of re-encoding the text (transcript token reuse, 256 transcripts).
- The built-in web UI sends it.

**When the model reasons, `content[0]` is not the text.** Select by
`type` rather than by index:

```python
text = "".join(b["text"] for b in resp["content"] if b["type"] == "text")
```

Verified on Qwen3-8B-Q8_0: `content` = `[{type: thinking, ...}, {type: text,
text: "The capital of France is Paris."}]`.

### Turning thinking on and off

On both dialects the template default and the server's `--think-budget` (0.5)
apply; these fields turn it off - **either one alone is enough**:

| field | dialect | effect |
|---|---|---|
| `think_budget` | OpenAI | fraction of `max_tokens` reserved for reasoning. **0 disables thinking** |
| `enable_thinking` | OpenAI | `false` disables thinking; `chat_template_kwargs.enable_thinking` (vLLM/SGLang form) is read when the top-level field is absent. Set either way, it reaches a template that reads it also without a `<think>` token (Gemma-4, Nemotron), as vLLM passes it; unset, Gemma-4 thinks with `tools` only |
| `stop` | OpenAI | matched against the answer only, never the reasoning, on both transports |
| `reasoning_effort: "none"` | OpenAI | `enable_thinking=false` unless the request sets it (vLLM) |
| `thinking: {type: "disabled"\|"between_tools"}` | Anthropic | `reasoning_effort` `"none"`, or `"low"` where the template cannot render it off; reasoning the model does anyway is returned |
| `thinking: {type: "enabled"\|"adaptive"}` | Anthropic | thinking on; `adaptive` is what current SDKs send |
| `thinking: {budget_tokens: N}` | Anthropic | reasoning stops at N tokens. `0` disables thinking outright |
| `thinking: {display: ...}` | Anthropic | ignored, as in vLLM: reasoning is always returned |
| `POST /v1/requests/{id}/end_thinking` | all | ends a running request's think block, the answer continues: [`API_CONTROL.md`](API_CONTROL.md) |

### The reasoning budget, and what the answer gets

Three knobs, and only one of them caps tokens:

| knob | dialect | what it does |
|---|---|---|
| `think_budget` / `--think-budget` | OpenAI | FRACTION of `max_tokens` (default 0.5) the model may spend reasoning |
| `thinking_token_budget` / `thinking.budget_tokens` | OpenAI (vLLM field) / Anthropic | a token count: reasoning is force-closed at N, no answer-reserve floor, capped at `runtime.think_max_tokens`; `budget_tokens: 0` disables thinking |
| `reasoning_effort` / `reasoning.effort` | OpenAI / Responses | a TEMPLATE instruction, no token cap of its own. Identical prompt-token counts across efforts mean it never reached the template. On `/v1/responses` the effort additionally maps to a think-budget fraction (0.0 / 0.25 / 0.5 / 0.8 / 0.9) and snaps to the template's list as `output_config.effort` does (`minimal` renders `low`); before 2026-12-07 it set only the fraction (B-180). The loaded model's values: `/v1/models` `meta.reasoning_effort` |

Without a token count the engine enforces an answer reserve: reasoning force-closed (injected `</think>`) when it reaches `max_tokens - max(runtime.think_answer_reserve, max_tokens / 4)` or the fraction, whichever is later, capped at `runtime.think_max_tokens` (32768).

- `runtime.think_answer_reserve` default 256.
- Example: `max_tokens: 260` + 0.5 default = `max(130, 4) = 130` reasoning tokens max.

When answer never starts, response signals it:

| field | where |
|---|---|
| `usage.completion_tokens_details.reasoning_tokens` | OpenAI, non-stream and `include_usage` chunk |
| `usage.output_tokens_details.reasoning_tokens` | Anthropic (`message_delta` streaming), `/v1/responses` |
| `imp_finish_detail: "reasoning_budget_exhausted"` | beside `finish_reason` / `stop_reason` (imp-namespaced extra, same shape as `imp_spec_*` usage keys); appears only when `content` empty, no tool call, non-empty reasoning channel |
| `imp_requests_reasoning_exhausted_total` | `/metrics` |

`thinking` blocks carry `signature`, stream emits `signature_delta` before
`content_block_stop` (deterministic digest of block text, not attestation).
Prior-turn block with mismatched signature: `400`.

Stream holds back up to 256 tokens with tools
to scan for reasoning model (`<think>`). Without tools: holds 8 tokens, releases on first word.

On `/v1/chat/completions` at `max_tokens: 400` with JSON prompt, `think_budget: 0` and `enable_thinking: false` both fully disable reasoning.

Structured output disables thinking on its own: `json_mode`, `json_schema`, `regex`, `grammar` and a forced tool call (`tool_choice` `"required"` or a named function) all suppress it without either field. `tools` with `tool_choice` `"auto"` keep the template default, as vLLM does.

- Answer and thinking share the token budget: a small `max_tokens` on a thinking model can be spent before the reply starts (empty `content`, `finish_reason: stop`).
- For short structured calls, disable thinking instead of raising every budget; see [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

## Images

✅ on `/v1/chat/completions`, as `image_url` content parts.

- Multiple images encoded in prompt order, max `--max-images-per-request` (default 8): Qwen3-VL / InternVL, the Gemma-4 SafeTensors towers (Gemma-4-26B-A4B-it-NVFP4, gemma-4-E4B-it), Muse Glimmer 1.5 and the GGUF mmproj towers (Gemma-3, Gemma-4); a Gemma-4 SafeTensors tower keeps each picture's aspect ratio (768 x 768: 256 tokens, 480 x 640: 266, at most the checkpoint's `max_soft_tokens`, B-175), the GGUF mmproj towers a fixed 256.
  - Qwen3-VL / InternVL: each picture sits where its part is in its turn, so a later screenshot leaves the earlier prompt (and its prefix cache) untouched; tool definitions render as in a text request.
  - Gemma-4 SafeTensors: the same, through the model's own chat template, each picture as HF Gemma4Processor expands it (`<|image>` + one `<|image|>` per soft token + `<image|>`, the whitespace beside it trimmed); `tools`, `enable_thinking` and `reasoning_effort` render as in a text request.
  - Muse Glimmer 1.5: the same, through the model's own chat template, each picture as `<|image_start|>` + one `<|patch|>` per token + `<|image_end|>`; a `<|patch|>` typed into the text stays text.
  - GGUF mmproj towers: all pictures ride the first user turn, in content order; image parts outside the first user message, `tools`, `enable_thinking` or `reasoning_effort` together with images: `400`.
  - An image token typed into the text (`<image_soft_token>`, `<|image|>`) makes the placeholder count differ from the pictures: `400`. Image parts on a server without a chat template (`--chat-template none`): `400`.
- Picture wider or taller than 16384 px: `400`.
- Formats: JPEG and PNG. GIF, BMP, WebP and every other format: `400` (#2401).

`http(s)` URLs require `--allow-remote-images` (#1610); destination refused if loopback, link-local, RFC1918, CGNAT or ULA. `https` verifies the server certificate against the system CA bundle (a self-signed host is refused, #2429).

- No redirects.
- Body cap 32 MiB, 10 s read timeout.
- Data URIs work by default.

Refusal rules:

- Unreadable content part or block: `400` naming it, all three dialects.
| Endpoint | Reads |
|---|---|
| `/v1/chat/completions`, `/v1/responses` | chat: `text`, `image_url`, `input_audio`, `video`; responses: `input_text`, `input_image` with `image_url` (URL or `data:` URI), not `file_id` or `input_file` |
| `/v1/messages` | `text`, `image` (base64 or url), `tool_use`, `tool_result`, `thinking` |

- On `/v1/messages` the `system` field takes string or array of `text` blocks.
- Unreadable `image_url`: `400`, not skipped (would misalign later images).
  Message same regardless of error, does not echo URL.
- Model with unreadable vision tower: loads text-only, image request gets `400 vision_unavailable`.

## Video

✅ on `/v1/chat/completions` for Qwen3-VL and InternVL3.5, as a `video` content part of frames the client sampled; no container decoding (mp4 is out by decision). Model without a Qwen3-VL or InternVL tower: `400 vision_unavailable`.

```json
{"type": "video", "video": ["data:image/png;base64,...", "data:image/png;base64,..."], "fps": 2}
```

| field | rule |
|---|---|
| `video` | 2..768 frame image URLs, same rules as `image_url` (data URI; `http(s)` only with `--allow-remote-images`), all frames the same size; wrong count, unreadable or mixed-size frames: `400`; per request at most `--max-images-per-request` (8) video parts and `--max-video-frames-per-request` (768) frames, `400` before any frame is read |
| `fps` | frame k sits at k/`fps` seconds; default 24 (HF `Qwen3VLProcessor` fallback) |
| `timestamps` | one number per frame, seconds; overrides `fps` |

- Frames pair up on the temporal axis (odd count repeats the last frame); each pair becomes one `<x.x seconds><\|vision_start\|>` + tokens + `<\|vision_end\|>` group, as `Qwen3VLProcessor` emits it.
- `pruning_rate` q in [0, 1) (Qwen3-VL; default `runtime.video_pruning_rate`, 0 = off; else `400`): EVS pruning ([vLLM #48912](https://github.com/vllm-project/vllm/pull/48912), `video_prune/evs.py`), a video keeps max(tokens per frame pair, int(tokens x (1 - q))) tokens; pair 0 always, the rest ranked by 1 - cosine to the same (h, w) token of the previous pair. All kept tokens sit in pair 0's slot, later pairs keep their timestamp and empty `<|vision_start|><|vision_end|>`; M-RoPE positions stay those of the unpruned video. The rate joins the prefix-cache key.
- Resize bound: t*h*w in 4096..25165824 pixels (`video_preprocessor_config.json`), capped at frames x the per-image patch budget; `cap_pixels_per_frame` off (transformers 5.17.0 default).
- `imp-cli`: `--video-frames a.png,b.png,... [--video-fps F | --video-timestamps s0,s1,...]` (Qwen3-VL only). InternVL3.5 (server): each frame is one 448 x 448 tile (256 tokens), rendered as HF `replace_video_token`: `Frame{i}: <img>...</img>` lines, `fps` / `timestamps` unread; InternVL3.5-2B, frames cat, cat, bus, bus: "A cat and red double decker buses.", 1077 prompt tokens.

## Fill-in-the-middle

Two entry points, one generation path (#2201):

| Entry | Fields | Response |
|---|---|---|
| `POST /infill` | `input_prefix`, `input_suffix`, `input_extra` `[{filename, text}]`, `prompt` (appended to the prefix), `n_predict` (alias of `max_tokens`), `model` optional; every `/v1/completions` sampling field | `text_completion`, plus top-level `content` and `stop` (llama.cpp clients read these), streaming too |
| `POST /v1/completions` | `suffix`: non-empty string = FIM with `prompt` as the prefix; `""` or absent = plain completion | `text_completion` |

- FIM token ids come from the tokenizer: GGUF `tokenizer.ggml.fim_{pre,suf,mid,pad,rep,sep}_token_id` (or the older `prefix/suffix/middle_token_id`), else the vocab's special or added tokens `<|fim_prefix|>` (Qwen2.5/3-Coder), `<fim_prefix>` (StarCoder), `<PRE>` (CodeLlama), `<｜fim▁begin｜>` (DeepSeek-Coder), `<|code_prefix|>` (GLM-4) and their suffix/middle partners.
- Prompt order is PSM: `[BOS] PRE prefix SUF suffix MID`, BOS only when the tokenizer asks for it.
- `input_extra` non-empty: the llama.cpp repo layout goes in front, `<|repo_name|>myproject\n` then `<|file_sep|>{filename}\n{text}` per chunk and `<|file_sep|>filename\n`; without a file separator token each chunk is preceded by `\n\n--- snippet ---\n\n`.
- The FIM marker texts are added as stop strings, so the model stops at `<|file_sep|>` or `<|fim_pad|>`.
- Model without FIM prefix, suffix and middle tokens: `400`, `code: "fim_not_supported"` (`param: "suffix"` on `/v1/completions`). A `suffix` with a token-id prompt, or a non-string field: `400`.
- The GPU acceptance run is `scripts/accept_2201.sh` (Qwen3-Coder-30B-A3B-Instruct-FP4, a Gemma-4 model for the 400).

## Responses store

`POST /v1/responses` with `store: true` keeps the response in process memory; a later request names it in `previous_response_id` instead of resending the transcript (#2206).

| item | behaviour |
|---|---|
| stored | the conversation input as the model saw it (earlier turns flattened), the output items (reasoning, message, function_call), the response object |
| `previous_response_id` | stored input + stored output + the new `input`, then the normal transform: the same prompt a client resending the transcript with `store: false` builds. Reasoning items are skipped on replay, as in a stateless resend |
| not carried over | `instructions`, `tools`, sampling fields: send them on every turn (OpenAI does not carry `instructions` either) |
| `store` absent | stored, same as `store: true` (OpenAI default), so Agents SDK clients can use `previous_response_id` without setting it. On a disabled store: stateless, no error |
| `store: false` | stateless, as before; `previous_response_id` still works against a stored predecessor |
| lifetime | `--responses-store-ttl` s from insertion (default 3600); a hit refreshes LRU order, not the TTL |
| caps | `--responses-store-max-entries` (default 1000) and `--responses-store-max-mib` (default 256); the least recently used entry goes first. An entry larger than the byte cap alone is not stored (logged) |
| off | any `--responses-store-*` flag at 0 (e.g. `--responses-store-max-entries 0`): nothing is stored, explicit `store: true` answers 400 (`param: "store"`) |
| unknown or expired id | 404, `code: "response_not_found"`, `param: "previous_response_id"` |
| `GET /v1/responses/{id}` | the stored response object; 404 `response_not_found` otherwise |
| `DELETE /v1/responses/{id}` | `{"id", "object": "response.deleted", "deleted": true}`; 404 otherwise |
| `GET /v1/responses/{id}/input_items` | not implemented: input items carry no ids to page by |
| ids | `resp_imp<counter><64 random bits>`: GET serves stored content, so ids are not enumerable |
| scope | one process, no persistence: a restart or a second replica does not see the entry. Auth is the server's `--api-key`; there is no per-key isolation |
| `/metrics` | `imp_responses_store_entries`, `imp_responses_store_bytes` (gauges), `imp_responses_store_evictions_total` (caps), `imp_responses_store_expired_total` (TTL) |

- Streaming responses are stored when `response.completed` / `response.incomplete` was written; a client that disconnects earlier stores nothing.
- Token identity of a two-turn continuation against the stateless resend on a real model: `scripts/accept_2206.sh` (GPU).

## Admission by queued prompt tokens

`--max-queued-tokens <n>` bounds the prompt tokens admitted and not yet past prefill (#2408). Default `0`: off.

| item | behaviour |
|---|---|
| counted | prompt tokens after templating and tokenization, from admission until the request's first output token (or its end) |
| endpoints | `/v1/chat/completions`, `/v1/completions`, `/infill`, `/v1/messages`, `/v1/responses` |
| refused | queued + this prompt > `n`: HTTP 429 at once, before prefill, with `Retry-After: 1` |
| error type | OpenAI envelope `rate_limit_error`; `/v1/messages` Anthropic envelope `overloaded_error`. Same status and types as the `--max-concurrent` refusal |
| empty queue | always admitted, even a prompt over `n`: its size is `--max-input-tokens`' job |
| `/metrics` | `imp_queued_prompt_tokens` (gauge), tracked with the cap off too; refusals count in `imp_requests_rejected_total` |

## Agent sessions (`session_id`)

| item | behaviour |
|---|---|
| field | top-level `"session_id"` on chat, completions, `/v1/messages`, `/v1/responses` (#2407); 1-128 characters of `[A-Za-z0-9._:-]`, else 400 `param: "session_id"`. Anthropic `metadata.user_id` is not read (one user runs several sessions); `previous_response_id` implies no session |
| pin | at finish, the full blocks of the prompt, replacing the session's previous pin, so turn N+1 keeps turn N's prefix hit while other sessions fill the pool. Unpinned cached blocks are reclaimed first (LRU); KV blocks only, no hybrid recurrent state |
| budget | shared with `cache_prompt` / `cache_control`: `server.prefix_pin_budget_pct` (25 % of the pool, `0` = off). Over budget the least recently pinned owner is released; a new turn moves its session to the back |
| release | `POST /v1/sessions/{id}/close` -> `{"id", "object": "session", "closed": true}`, 200 for any valid id, idempotent; `server.session_ttl_s` idle seconds (600, `0` = none); or the budget. A turn running at close re-pins at its finish |
| `/metrics` | `imp_kv_sessions`, `imp_kv_session_pinned_blocks` (summed per session); `imp_kv_blocks_pinned` counts unique pinned blocks of both kinds |
