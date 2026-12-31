# lang-bench

How much does the programming language matter for running AI models? C++, Rust, Go, Java, Node.js, and Python,
measured on an NVIDIA GB10 (DGX Spark) in the two situations that matter:

- **[CPU track](cpu/README.md):** the language does the math itself. Six hand-written copies of the same small model.
- **[GPU track](gpu/README.md):** the GPU does the math. All six languages drive the same two engines and do only the
  work around them.

## Results

Speed compared with the fastest language in each column. Higher is better.

| Language | CPU, plain loop | CPU, vectorizable loop | GPU, photos | GPU, text |
|---|---:|---:|---:|---:|
| C++ | 100% | 97% | 99.4% | 99.9% |
| Rust | 99% | 100% | 99.3% | 99.6% |
| Go | 78% | 74% | 100% | 99.8% |
| Java | 88% | 82% | 98.7% | 99.9% |
| Node.js | 52% | 25% | 89.0% | 99.0% |
| Python | 1.5% | not run | 92.1% | 100% |

- **On the CPU the language matters a lot.** Rust beats Java by 13% to 21%, and pure Python is about 66 times slower
  than C++.
- **On the GPU it mostly stops mattering.** Rust and Java are within 1% of each other. Writing text, all six languages
  are within 1%.
- **What is left is the work around the model.** Each photo needs its pixels prepared and its results filtered on the
  CPU. That is where Node.js loses 11% and Python 8%.

Python runs without libraries in the CPU track, and with NumPy in the GPU track.

## Reproduce

Requires a DGX Spark or a similar ARM64 Linux machine. The GPU track also needs CUDA 13. Everything is pinned, checked
against checksums, and installed inside this folder without sudo. Start with the shared toolchains, then follow
either track:

```bash
toolchain/install.sh
```

| Track | Install | Build | Run | Time |
|---|---|---|---|---|
| CPU | `cpu/install.sh` | `cpu/build.sh` | `cpu/benchmark.sh` | about 35 minutes |
| GPU | `gpu/install.sh` | `gpu/build.sh` | `gpu/benchmark.sh` | about 35 minutes |

## Layout

```
toolchain/   the six pinned language toolchains, shared by both tracks
cpu/         the language does the math
gpu/         the GPU does the math
```
