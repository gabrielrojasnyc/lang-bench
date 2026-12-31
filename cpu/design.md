# Track 1: pure language inference on the CPU

## Question
How fast is each language at raw model math, when the language itself does the work?

## Approach
Six hand-written implementations of the same Llama-style forward pass, running `stories15M`
(15M parameters, float32) with greedy decoding for 256 tokens from the BOS token.

Languages: C++, Rust, Go, Java, Node.js, Python.

Rejected alternatives:
- **Shared GPU engine.** Every language calls the same CUDA code, so it cannot rank languages at math. It
  answers a different question, in the [GPU track](../gpu/README.md).
- **A bare matrix multiply loop.** Simpler, but it has no output that proves the work was done correctly.
- **A 1B+ model.** Same math at about 70 times the cost, impractical in pure Python.

## Rules
1. Same weights file, same algorithm, one compute thread.
2. No NumPy, BLAS, SIMD intrinsics, WebAssembly, or native add-ons.
3. An implementation is timed only after its tokens match the C reference (`karpathy/llama2.c`).
4. Each language uses its ordinary release settings and its own standard library for `exp`. No
   CPU-specific flags: `target-cpu=native` made the plain Rust loop 10% slower on this chip.
5. Code is written the way a competent developer in that language would write it. If a data layout or
   rounding choice holds one language back, that is a bug in the benchmark, not a result.

Rule 5 has two visible effects. Java keeps each matrix column in its own array, because its compiler
cannot vectorize across offsets into one flat array. Node.js and Python do arithmetic in 64 bits, which
is how those languages work, on the same 32-bit weights.

## Two versions of the core loop
Matrix times vector is nearly all of the work. Both versions add the same products in the same order.

| Kernel | Shape | Why |
|---|---|---|
| `plain` | One dot product per row | What most people would write. Strict float rules stop compilers from vectorizing the sum. |
| `vectorizable` | Four columns at a time, added into the output | No running sum, so a compiler is allowed to vectorize it. |

Python runs `plain` only. It has no compiler to benefit from the second form.

## Measurement
- Machine: NVIDIA GB10 (DGX Spark), pinned to Cortex-X925 cores 15 to 19. Compute is single threaded. The extra
  cores exist so runtime helpers (JIT, garbage collector) do not steal time from it.
- One iteration is one 256-token generation. 10 warmup, then 10 timed.
- Python: 10 warmup tokens, then 1 timed generation, because it is far slower.
- Five fresh processes per configuration, interleaved. The first is discarded, the rest averaged.
- The harness refuses to start a run while the machine is busy.
- Throughput comes from each language's benchmark tool. Per-token p50 and p99 come from timestamps
  inside the generation loop. Peak memory is `VmHWM` from the operating system.

## Not covered
Concurrency, request handling, allocation-heavy code, startup time, and GPU work.
