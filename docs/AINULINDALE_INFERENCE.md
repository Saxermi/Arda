# Arda 0.26.1–0.26.2 — CPU Llama inference and out-of-core weights

*Development codename: Ainulindalë*

## Supported model

The portable `llm` module opens little-endian GGUF v3 files with the
bias-free Llama decoder layout and a Llama SentencePiece vocabulary.
It checks matrix shapes, tokenizer metadata, context length and the budget
before allocating inference storage. Supported weights are F16, BF16,
Float32, Float64, Q4_0, Q8_0 and Q6_K. Output weights may be tied to
the embedding. Sampling supports deterministic greedy selection and
seeded temperature sampling. Pass text prompts as ordinary UTF-8 and
use explicit token IDs for special tokens. Text encoding admits up to
8,192 input bytes per call. The implementation supports standard
SentencePiece score-ranked merges and byte fallback for this GGUF subset.

A decoder step computes embeddings, RMSNorm, grouped-query attention with
RoPE, a SwiGLU feed-forward block and vocabulary logits. Multi-query
attention is the case with a single KV head. The causal attention kernel
updates an online softmax over 32-position tiles. Float64 compute uses
Float32 keys and values. Prefill runs groups of tokens through each layer
and shares one weight tile across the group. Decode uses the same kernel
with one token. The prompt still has quadratic causal attention work.
Each decode visits the projection weights and attends to its available
KV rows. For a fixed model, attention work per decode grows linearly with
the number of cached tokens.
[GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [Grouped-query attention](https://arxiv.org/abs/2305.13245) · [RoPE](https://arxiv.org/abs/2104.09864) · [RMSNorm](https://arxiv.org/abs/1910.07467) · [Online softmax](https://arxiv.org/abs/1805.02867)

## API

| Call | Result |
| --- | --- |
| `llm.open(path[, options])` | Opens a session. Defaults to mapped weights, at most 512 context tokens, chunks of up to 16 tokens, and a 64 MiB KV budget. |
| `llm.encode(session, text[, add_bos])` | Returns a list of token IDs. The optional Boolean overrides the default BOS behavior. |
| `llm.decode(session, token_ids)` | Decodes ordinary tokens and complete UTF-8 byte sequences. |
| `llm.prefill(session, token_ids)`, `llm.step(session, token_id)` | Appends input tokens and returns a Float64 logit vector for the last position. |
| `llm.sample(logits[, temperature, seed])` | Returns a token ID. Zero temperature selects the lowest ID at the maximum logit. |
| `llm.stats(session)`, `llm.reset(session)`, `llm.close(session)` | Reports allocation and I/O, resets the position, or releases the session. |

`context` must fit the model's context length. The KV cache uses
`2 × layers × context × kv_heads × head_dim × 4` bytes. The optional
`kv_bytes` cap and the VM's tensor budget both apply. `batch_tokens`
admits 1–64 tokens per group. The output logits require a Float64
vocabulary-sized allocation on each call. Invalid tokens or a failed
evaluation leave the public position at its prior value.

### Weight paths

- `"weights":"resident"` loads the GGUF payload into a heap buffer.
- `"weights":"mapped"` maps an immutable GGUF file and accounts its length separately from the tensor heap. Accessed pages can contribute to process RSS.
- `"weights":"stream"` reads whole matrix rows into a bounded reusable positional-I/O window. It uses `io_bytes` (default 256 KiB) and `cache_bytes` (default zero). Reused tensors that fit in the space left in the cache are admitted on first use. When `prefetch` is enabled, supported platforms receive advisory read-ahead hints for the next layer, bounded per weight by the window size.

Use a stable open file for each session. Cache and I/O-window allocations
are charged before evaluation. The `pread_bytes`, `read_calls` and
`read_seconds` counters measure application reads during evaluation.
The file system may serve those reads from page cache. Prefetch bytes
measure accepted hints. Linux also reports the process peak RSS.
[Runnable generation example](../examples/llm_generate.arda)

## Reference results

The independent NumPy tests build a small GGUF fixture with grouped-query
attention, tied output and a continuation that crosses a causal tile.
They cover Float32, Q4_0, Q8_0 and varying scales within Q6_K. They compare
batch prefill, token-by-token decode and all storage modes. Runtime tests
exercise memory and context limits, UTF-8, unsupported model metadata,
file mutation, file access policy and handle release. The portable,
BLAS/LAPACK and sanitizer runtime suites each ran 386 tests with two
optional-backend skips. All 111 reference tests passed with BLAS/LAPACK.

Real model runs used `llama.cpp` b6000 on one logical Intel Xeon Platinum
8573C CPU. Arda used GCC 14.2 `-O2`. The model files were available in the
cloud overlay filesystem's warm cache. Using context 64, each compared
the same five-token prompt, its subsequent logits and three decode steps.
Decode throughput is calculated from the median of the three steps.
Each set of Arda logits was bit-identical across all three weight modes.
Prefill is timed with the model and prompt token IDs already loaded.
The benchmark also reports time to first token as tokenizer time plus
prefill and the first greedy sample, with model load reported separately.
[Benchmark driver](../benchmarks/llm_inference.py)

| Model | Exact prompt IDs | Greedy IDs matched on shared continuation | Max / RMS logit difference to llama.cpp |
| --- | --- | --- | ---: |
| TinyStories 260K, Float32 | Yes | 4/4 | `4.92e-6 / 1.42e-6` |
| TinyStories 15M, Q4_0 GGUF | Yes | 4/4 | `0.272 / 0.0514` |
| TinyStories 15M, Q8_0 GGUF | Yes | 4/4 | `0.308 / 0.0683` |
| TinyLlama 1.1B, Q4_0 and Q6_K GGUF | Yes | 4/4 | `0.479 / 0.0758` |

For Q4_0 TinyStories, a second llama.cpp run with the same blocks
dequantized to Float32 had a maximum difference of `8.66e-6`. The packed
llama.cpp paths can also quantize activations for integer products. Arda
reuses the decoded weight block and keeps the activation arithmetic in
Float64. On a separate prompt with leading spaces and multilingual text,
token IDs agreed exactly and Q4_0 greedy IDs agreed on one of two steps.
[llama.cpp CPU kernels](https://github.com/ggml-org/llama.cpp/tree/b6000/ggml/src/ggml-cpu)

### Out-of-core measurement

| TinyLlama 1.1B path | Five-token prefill | Decode tokens/s | Process peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Arda resident | 1,928 ms | 0.81 | 612 |
| Arda mapped | 1,922 ms | 0.80 | 577 |
| Arda stream | 1,995 ms | 0.74 | 35 |
| llama.cpp | 161 ms | 12.48 | 1,142 |

A separate timing pass measured 2,050 ms to the first token on the Arda
streaming path and 165 ms in llama.cpp, with the model already open.

For the streaming run, the weight window and cache totaled 320 KiB.
Context 64 used 2.75 MiB for KV storage and 2.41 MiB for batch workspace.
A separate prefill with an 8 MiB tensor cap reached a measured tensor
high-water mark of 5,990,400 bytes. The same cap rejected resident
loading before allocation.
Prefill and three decodes issued 2.40 GB of application reads, with
0.332 s measured in the read calls. These timings describe warm cloud
file access and CPU arithmetic. Cold physical SSD, energy, and the 7B
target remain hardware acceptance work. The GGUF used here is 637,699,456
bytes. The 70B experiment remains a roadmap research workload.

For a separate 22-token Q4_0 TinyStories prompt and one additional decode,
a prefill group of 16 instead of one reduced application reads from
95.84 MB to 29.59 MB. Measured prefill fell from 195 ms to 92 ms.
Both groups reached the same reported logit deviations.

### Reproduction and sources

The weights are obtained separately. The example expects `model.gguf`
in the working directory. Run `./arda examples/llm_generate.arda` with
that file available. The reference helper builds against llama.cpp
b6000 with both llama and GGML headers available.

```sh
cc -std=c11 -O2 -I"$LLAMA_HEADERS" benchmarks/llama_reference.c \
  -L"$LLAMA_LIBS" -Wl,-rpath,"$LLAMA_LIBS" -lllama -lggml -lggml-base \
  -o /tmp/arda-llama-reference
ARDA_LLAMA_BACKENDS="$LLAMA_LIBS" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/llm_inference.py model.gguf --reference /tmp/arda-llama-reference
```

| Model artifact | SHA-256 |
| --- | --- |
| `stories260K.gguf` | `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` |
| `stories15M-q4_0.gguf` | `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739` |
| `stories15M-q8_0.gguf` | `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6` |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556` |

[TinyStories GGUF files](https://huggingface.co/ggml-org/models/tree/main/tinyllamas) · [TinyLlama weights and license](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) · [llama.cpp reference release](https://github.com/ggml-org/llama.cpp/releases/tag/b6000)

The CPU implementation uses original code and the documented GGUF
layouts. FlashAttention-4 shows recent kernel-pipelining results for
accelerators. Its execution model and performance claims are hardware
specific. Arda uses online normalization and bounded CPU weight tiles
as the reference for later optimized kernels.
[FlashAttention-4](https://arxiv.org/abs/2603.05451)
