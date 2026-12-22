<!--
layer: L1
audience: operators
verified: 2026-12-22
commit: 78fa0916
-->

# Web UI

<http://localhost:8080> on a running `imp-server`: a single-page chat that streams the answer and draws one bar per token (inter-token latency visible while the reply is written).

- Shows the usage chunk of every run: prompt tokens, prefix-cache hits, reasoning tokens, context used against the model's window.
- With a models directory the model name in the header opens a picker with context length, load state and image input; an unloaded entry is swapped in by the next request.
- One file, no build step; served from the binary at `GET /`. Nothing leaves the browser except calls to the server; the page carries its own Content-Security-Policy.

| feature | how |
|---|---|
| conversations | sidebar grouped by date: new (`Ctrl+Shift+O`), pin, rename, delete with undo; kept in the browser's `localStorage`, two open tabs merge |
| search and commands | `Ctrl+K`: chat titles, message text (opens at the hit), models, actions |
| backup | Markdown or JSON per chat, all chats in one JSON file; JSON import |
| system prompt | per chat, with presets |
| sampling | temperature, top_p, top_k, min_p, penalties, seed, max tokens; an empty field is not sent |
| edit, regenerate | the old version stays: `< 2/2 >` under the turn switches the whole thread; "answer again with" picks another model |
| stop, continue | a stopped or dropped answer keeps its text and goes on in place (`continue_final_message`); a `finish_reason: length` answer continues as a follow-up turn |
| queue | `Enter` while an answer runs lines the message up and sends it afterwards; other chats stay readable meanwhile |
| page closed mid-answer | the text so far is saved; a question without an answer offers "Get an answer" |
| code and math | syntax colours, language label, copy, save, wrap; `$..$`, `$$..$$`, `\(..\)` as Unicode math |
| preview | HTML and SVG code blocks run on a click in a sandboxed frame: no network, no storage, no access to the page |
| markdown | headings, nested and task lists, quotes, alerts, tables with alignment, rules, links |
| live speed | header: tok/s of the running answer and one bar per token (bar height = gap to the previous token); below 900 px the number only |
| images and files | picker, drag and drop, paste; images go as `image_url` data URIs (refused when the model has no image input), text files up to 512 KiB as a named code block in the message |
| end thinking | "Answer now" while the model reasons: `POST /v1/requests/{id}/end_thinking` |
| token probabilities | `logprobs` + `top_logprobs: 5`, tokens coloured by probability, alternatives on hover |
| branch at a token | click a token, pick an alternative: a new chat continues that prefix (`continue_final_message`) |
| layer readout | `logit_lens: 5`: a grid of the top token after every layer, coloured by the sampled token's probability there |
| guidance, banned phrases | `cfg_scale` (sampling panel): follow the system message harder; `banned_strings` (one per line): rewind and resample where a phrase starts |
| speculation | drafted and accepted tokens per answer from the usage chunk, per drafter on the dashboard; `speculative: false` switches it off per request |
| model limits | fields the loaded model refuses (`capabilities` in `GET /v1/models`) are disabled and not sent |
| structured output | `response_format` `json_object` or a pasted `json_schema`, parsed before sending |
| prompt size | draft tokens from `POST /tokenize` (skipped while `/health` reports `idle_suspended`), context bar |
| server tab | `GET /metrics` every 3 s while open: queue, KV blocks, VRAM, `imp_gpu_power_watts` when exported |
| metrics dashboard | header button or `http://localhost:8080/#dashboard`: `GET /metrics` every 2 s while open, the last 10 minutes as charts (tokens per second from `imp_decode_batch_rows_total`, requests in flight, sequences decoding, GPU power, KV blocks), VRAM by allocator tag, the request duration histogram, totals since start |
| energy per answer | `imp_gpu_energy_joules_total` read before and after: J and W avg per turn; card-wide, so concurrent work counts; the server tab shows the total since server start |
| speed history | every answer keeps its tok/s and a trace of its token gaps; the chat's answers as a sparkline |
| keys, themes, mobile | `?` lists the keys; dark and light; `Ctrl+B` and `Ctrl+.` fold the sidebar and the panel; drawers below 900 and 1180 px |

<img src="webui.png" width="800" alt="the built-in web UI: Qwen4-35B-A3B answering with a table and code">

<img src="webui-light.png" width="392" alt="light theme"> <img src="webui-server.png" width="392" alt="server tab: queue, KV blocks, VRAM, GPU power and energy"> <img src="webui-mobile.png" width="180" alt="390 px phone layout">

<img src="webui-dashboard.png" width="800" alt="metrics dashboard: tokens per second, requests in flight, GPU power, KV blocks, VRAM by owner and request durations of a Qwen4-35B-A3B server with 6 requests at once">

[PROV: commit=0c0f349e+splitter date=2026-12-22 hw=RTX5090 model=Qwen4-35B-A3B-NVFP4 quant=NVFP4 path=server-api
       cmd=`tools/imp-server/webui/dev/live_shots.py` n=1 note=server with `speculative.mtp_k=2`; one chat (sort table + quicksort), 451.9 tok/s; dashboard: 6 parallel essays, 966 tok/s]

GPU-less development harness: `tools/imp-server/webui/dev/`.
