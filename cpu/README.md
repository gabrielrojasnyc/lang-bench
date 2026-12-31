# CPU track

Which language is fastest when the language itself does the math?

Six hand-written implementations of the same small language model (`stories15M`, 15 million weights)
generate the same 256 tokens on one CPU core. No NumPy, no math libraries, no GPU.

## Results

Tokens per second on an NVIDIA GB10 (DGX Spark), one Cortex-X925 thread. Higher is better.

| Language | Plain loop | Vectorizable loop | Peak memory (plain) |
|---|---:|---:|---:|
| C++ | 184.2 | 578.6 | 66 MB |
| Rust | 183.0 | 596.3 | 69 MB |
| Java | 162.2 | 491.0 | 132 MB |
| Go | 143.7 | 439.8 | 67 MB |
| Node.js | 95.3 | 150.7 | 140 MB |
| Python | 2.79 | not run | 667 MB |

- **C++ and Rust tie.** They are within 1% on the plain loop and 3% on the vectorizable one.
- **Rust is 13% faster than Java on the plain loop and 21% faster on the vectorizable one.**
- **How the loop is written matters more than which compiled language runs it.** Rearranging it made
  C++, Rust, Java, and Go about 3 times faster.
- **Pure Python is about 66 times slower than C++.** This is why real Python AI code hands the math to
  C libraries.

Full tables with latency percentiles: [results.md](results/results.md). Data:
[results.csv](results/results.csv) (averages) and [runs.csv](results/runs.csv) (every run).

## The two loops

Nearly all the time goes into multiplying a matrix by a vector.

- **Plain** finishes one output at a time with a running sum. Each addition waits for the one before it,
  and strict rounding rules stop the compiler from reordering them.
- **Vectorizable** adds four columns at a time into all the outputs. It performs the same additions in the
  same order, but no output waits on another, so the CPU can work on many at once.

Python runs only the plain loop, because it has no compiler to benefit from the second one.

## Reproduce

Requires a DGX Spark or another ARM64 Linux machine with GCC, CMake, and `taskset`. Everything else is
pinned, checked against official checksums, and installed inside the project folder without sudo. Run from the
project root:

```bash
toolchain/install.sh
```

```bash
cpu/install.sh
```

```bash
cpu/build.sh
```

```bash
cpu/benchmark.sh
```

A full run takes about 35 minutes, because processes are timed strictly one at a time. The core numbers in
`harness/run.py` (`FAST_CORES`) are specific to the GB10. Change them for another chip.

To rerun some languages and keep the other saved measurements:

```bash
cpu/benchmark.sh --only Rust,Java
```

## How it is measured

- **Same work, proven.** Every implementation must match the tokens of the C reference
  ([llama2.c](https://github.com/karpathy/llama2.c)) before it is timed, and again in every timed run.
- **Native tools.** Google Benchmark, Criterion, Go `testing`, JMH, Tinybench, and pytest-benchmark. Each
  tool's timing must agree with an independent clock around every token to within 2%.
- **Five fresh processes per configuration,** interleaved. The first is discarded and the rest averaged.
  Each does 10 warmup generations and 10 timed ones. Python does 10 warmup tokens and 1 timed generation.
- **A quiet machine.** The harness refuses to start a run while the CPU is more than 2% busy.
- **Peak memory** is `VmHWM` as reported by Linux.

## Read this before quoting the numbers

- They describe raw math on one core. They say nothing about web services, concurrency, startup time, or
  allocation-heavy code. Java's garbage collector is barely exercised.
- In production a GPU usually does this math, and then the language matters far less. The
  [GPU track](../gpu/README.md) measures how much less.
- Small choices moved results more than some of the gaps between languages:
  - Building Rust with `target-cpu=native` made its plain loop 10% slower. All builds now use ordinary
    release settings.
  - Java could not vectorize across offsets into one flat array. Each column now has its own array.
  - Forcing 32-bit rounding in Node.js made its plain loop about 4.5 times slower in isolation. It now
    uses ordinary JavaScript arithmetic.
- C++, Rust, and Go were measured after the Rust fix, about 20 minutes after Java, Node.js, and Python. Go
  was included as a control and matched its earlier result to within 0.1%.

## Layout

```
install.sh        the C reference and the two small models
reference/        the C program every implementation must match
implementations/  cpp  rust  go  java  node  python
harness/          verify, run, report
results/          tables, CSV, raw measurements
design.md         the question, the rules, and the reasons
```
