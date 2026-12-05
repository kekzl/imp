<!--
layer: L3
audience: agents
verified: 2026-12-05
commit: 83cc897b
-->

# fuzz — targets for the parsers that take untrusted bytes

`docs/audit/SETTLED.md` S-28 claimed these surfaces were "fuzzed, in CI"
(#1620). No fuzz target existed anywhere in the tree; the four files it named
are two hand-written fault-injection batteries and two seeded property tests
whose generator output is asserted **valid** before use.

## Two ways to run the same targets

| | build | driver | where |
|---|---|---|---|
| corpus + mutator | `make dev` | `tests/test_fuzz_corpus.cpp` | CPU lane, every PR, ~0.7 s |
| libFuzzer | `-DIMP_FUZZERS=ON`, clang | `fuzz_<target>` binaries | on demand |
| libFuzzer, parsers only | `-DIMP_FUZZERS_CPU_ONLY=ON`, clang | 4 `fuzz_<target>` binaries | nightly, 10 min each |

`IMP_FUZZERS_CPU_ONLY=ON` builds `fuzz_json_schema`, `fuzz_regex`, `fuzz_gbnf`
and `fuzz_wav` from 7 translation units with no CUDA language and no dependency
fetched (`cmake/imp-fuzzers-cpu.cmake`), which is what the nightly job runs.
Every source in that file, every header a target includes and every file tagged
"Untrusted input" in its first 15 lines needs a prefix in
`tools/untrusted_input_sources.txt`, the `Sanitizers` PR path filter
(`tools/check_untrusted_sources.py`, static gate `untrusted`):

```bash
docker run --rm -v $PWD:/src -w /src ubuntu:26.04 bash -c '
  apt-get update -qq && apt-get install -y --no-install-recommends \
    cmake ninja-build && bash scripts/install_llvm.sh clang libclang-rt &&
  cmake -B /tmp/build-fuzz -S /src -G Ninja \
        -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
        -DIMP_FUZZERS_CPU_ONLY=ON &&
  cmake --build /tmp/build-fuzz -j$(nproc) --target fuzz_json_schema &&
  /tmp/build-fuzz/fuzz_json_schema -max_total_time=600'
```

`IMP_FUZZERS=ON` on a full CUDA build adds `fuzz_safetensors`, `fuzz_image_decode`,
`fuzz_tokenizer_json` and (with the server sources) `fuzz_tool_stream`. The
`fuzz_safetensors` and `fuzz_tokenizer_json` need the loader. `fuzz_tool_stream` needs `tool_call.cpp`, and that
chain is longer than it looks: `tool_call.cpp` includes `utils.h`, `utils.cpp` pulls httplib and
`imp/imp.h`, so moving it into the CPU set means splitting a header 31
translation units include, not adding a link line. The libstdc++ has to be new enough for the tree's
C++23: `silkeh/clang:18` ships libstdc++ 12 and cannot compile `src/core/logging.cpp`.

## What a longer run buys

Measured 2026-09-10 on this host, the three CPU targets at 900 s each (the
nightly gives them 600), seeded from an empty corpus:

| target | executions | edges covered | crashers |
|---|---|---|---|
| `fuzz_json_schema` | 12644374 | 1928 | 0 |
| `fuzz_regex` | 651537 | 2182 | 0 |
| `fuzz_gbnf` | 3185880 | 3397 | 0 |

The one defect these have produced so far (#1972, a repetition bound past
`INT_MAX`) fell out 71 s into the very first nightly run. Half again the wall
clock past that found nothing, so the nightly's 10 minutes are not the limiting
factor; a new corpus entry or a new target is.

## Targets

| target | entry | shipped defects |
|---|---|---|
| `fuzz_json_schema` | `parse_json_schema` | #1564 desync, #1609 depth |
| `fuzz_regex` | `RegexNfa::compile` + `step` | #1608 unbounded `{n,m}`, #1609 depth |
| `fuzz_gbnf` | `parse_gbnf` | #1609 depth |
| `fuzz_tool_stream` | `StreamToolCallFilter::feed` | #1554 mid-codepoint delta (twice) |
| `fuzz_safetensors` | `load_safetensors` on a real file | #1603-#1605 |
| `fuzz_tokenizer_json` | `Tokenizer::load` on a real file | #1606 |
| `fuzz_gguf` | `load_gguf` on a real file | AUDIT_ARCH_2026 F1-1, F1-5, F1-7, F1-11 |
| `fuzz_mmproj` | `vision_gguf_probe` on a real file (dry pass of the upload path) | AUDIT_ARCH_2026 F1-2 |
| `fuzz_wav` | `decode_wav` on the buffer | none (added 2026-11-25, AUDIT_ARCH_2026_11_24 X-5) |
| `fuzz_image_decode` | `decode_image` (PNG + JPEG) on the buffer | none (added 2026-11-30, AUDIT_SURFACES_2026_11_30 V-2 / V-12) |

## What these do not cover

- **`fuzz_safetensors` reaches the header scan, not the weight upload.** With no
  `config.json` beside the file no `Model` is built, so the wild pointer #1603
  produces is never dereferenced. Measured: against the reverted fixes the
  target stays green under ASan while the other four go red. The upload path
  needs a GPU and is covered by `tests/test_safetensors_loader.cpp`.
- **A wrong parse is invisible here.** #1564 (a truncated schema) and #1567 (a
  dropped keyword) produce a valid-looking tree, not a crash. A fuzzer with no
  oracle cannot see that; the unit tests can.
- **No coverage feedback in the CPU lane.** The mutator is four byte operations
  over a fixed corpus with a fixed seed, a few thousand executions. It catches a
  re-introduction of a known defect class, not a new one.

## Adding a corpus entry

It earns its place by having broken something, or by reaching a branch nothing
else reaches. Measure it: against the reverted fix the entry must produce the
failure. A 200-level nesting entry passed where 20000 crashes, and an entry
built from `[` never reached a parser that recurses on `{`.
