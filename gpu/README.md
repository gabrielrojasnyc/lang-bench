# GPU track

How much does the language matter when a GPU does the math?

All six languages drive the same two GPU engines through the same small C library. The engine time is the same for
everyone, so any difference comes from the work the language does around it.

## Results

NVIDIA GB10 (DGX Spark). Averages of four runs.

### Finding objects in 1,000 photos: YOLOv8n

| Language | Images/s | Range across runs | p50 | p99 | GPU engine | Language | Peak memory | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Go | 303.7 | 302.5 to 304.9 | 3.27 ms | 3.88 ms | 2.66 ms | 0.63 ms | 1067 MB | 65% |
| C++ | 301.9 | 300.7 to 303.1 | 3.30 ms | 3.93 ms | 2.66 ms | 0.65 ms | 1069 MB | 65% |
| Rust | 301.6 | 299.6 to 304.2 | 3.30 ms | 3.91 ms | 2.66 ms | 0.65 ms | 1076 MB | 65% |
| Java | 299.7 | 299.0 to 300.9 | 3.32 ms | 3.85 ms | 2.66 ms | 0.68 ms | 1110 MB | 64% |
| Python | 279.9 | 279.0 to 281.5 | 3.54 ms | 4.19 ms | 2.66 ms | 0.91 ms | 1126 MB | 60% |
| Node.js | 270.3 | 269.5 to 271.0 | 3.68 ms | 4.30 ms | 2.66 ms | 1.04 ms | 1153 MB | 58% |

### Writing text: Qwen3 1.7B, 256 tokens per prompt

| Language | Tokens/s | Range across runs | p50 | p99 | GPU engine | Language | Peak memory | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Python | 123.1 | 123.0 to 123.2 | 8.06 ms | 9.10 ms | 8.10 ms | 0.02 ms | 795 MB | 96% |
| C++ | 123.0 | 123.0 to 123.1 | 8.06 ms | 9.13 ms | 8.09 ms | 0.04 ms | 741 MB | 95% |
| Java | 123.0 | 122.9 to 123.1 | 8.07 ms | 9.12 ms | 8.10 ms | 0.03 ms | 804 MB | 95% |
| Go | 122.8 | 122.7 to 122.9 | 8.08 ms | 9.16 ms | 8.10 ms | 0.04 ms | 747 MB | 95% |
| Rust | 122.6 | 122.6 to 122.7 | 8.09 ms | 9.19 ms | 8.10 ms | 0.06 ms | 746 MB | 95% |
| Node.js | 121.9 | 121.9 to 121.9 | 8.14 ms | 9.14 ms | 8.10 ms | 0.10 ms | 818 MB | 95% |

- **C++, Rust, and Go tie on photos.** Their ranges overlap. Java is about 1% behind.
- **Everyone ties on text.** The GPU takes 99% of each token, so even a language that is 5 times slower at the rest
  loses only 1%.
- **Python is slightly ahead on text** because NumPy finds the highest of about 150,000 scores with hand-tuned C.

Data: [results.csv](results/results.csv) (averages, with GPU power, clock, and memory) and
[runs.csv](results/runs.csv) (every run).

## What each language does

| | Photos | Text |
|---|---|---|
| Before the GPU | Read 1.2 MB of pixels, scale them to 0..1, regroup them by color | Hand over one token |
| On the GPU | YOLOv8n through ONNX Runtime | Qwen3 1.7B through llama.cpp |
| After the GPU | Find the best label for 8,400 boxes, then drop duplicates | Pick the highest of about 150,000 scores |

Photos are decoded and resized once, before the benchmark, so JPEG libraries are not part of the comparison.

## Reproduce

Requires a DGX Spark or a similar ARM64 Linux machine with an NVIDIA GPU, CUDA 13, GCC, CMake, and `taskset`. The
install downloads about 3.6 GB. Run from the project root:

```bash
toolchain/install.sh
```

```bash
gpu/install.sh
```

```bash
gpu/build.sh
```

```bash
gpu/benchmark.sh
```

A full run takes about 35 minutes, because only one process may use the GPU at a time. To rerun some languages and
keep the other saved measurements:

```bash
gpu/benchmark.sh --only Rust,Java
```

Nothing downloaded is stored in this repository. YOLOv8 is AGPL-3.0, cuDNN has NVIDIA's own license, Qwen3 is
Apache 2.0, and COCO photos belong to their photographers.

## How it is measured

- **Same work, proven.** Text must match token for token what llama.cpp's own sampler produces. Photos must give the
  same objects as the C++ version, with boxes within 0.01 pixels. This is checked before timing and in every timed run.
- **Native tools.** Google Benchmark, Criterion, Go `testing`, JMH, Tinybench, and pytest-benchmark. Each tool's timing
  must agree with an independent clock around every photo or token to within 2%.
- **Rounds.** One round is 100 photos, or 256 tokens for one prompt. Each process does 10 warmup rounds, then 10 timed
  ones that cover all 1,000 photos or all 10 prompts.
- **Five fresh processes per combination,** interleaved. The first is discarded and the rest averaged.
- **GPU time** is measured inside the shared C library, so it is the same clock for every language. Language time is
  everything else.
- **GPU use** is sampled with `nvidia-smi` ten times a second during the timed rounds only.
- **Peak memory** is `VmHWM` as reported by Linux. It does not include memory held by the GPU driver.

## Read this before quoting the numbers

- One request at a time. Batching or many users at once would load the languages differently.
- A smaller, faster model leaves more room for the language to matter. A larger one leaves less.
- Small choices in ordinary code moved results as much as the language did, so both loops below were rewritten:
  - In Node.js, a separate function for picking the token ran 6 times slower once V8's mid-level compiler copied it
    into its caller. Writing the loop inline raised the speed from 117 to 122 tokens/s.
  - In Go, flipping one `if` made the same loop 4 times faster.

## Layout

```
bridge/           the C library every language calls, one half per engine
prepare/          turns the downloads into shared pixels, prompts, and answer keys
implementations/  cpp  rust  go  java  node  python
harness/          verify, run, watch the GPU, report
results/          tables, CSV, raw measurements
design.md         the question, the rules, and the reasons
```
