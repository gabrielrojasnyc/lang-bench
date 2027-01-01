# lang-bench

**Java or Rust?** Six programming languages run the same AI models on the same machine, and every one has to get the
right answer before its speed counts.

[![The race: on a CPU the languages spread out, on a GPU they finish together](video/preview.gif)](video/benchmark-or-belief.mp4)

[Watch the full 45-second film](video/benchmark-or-belief.mp4), with sound.

## The answer

It depends on who does the math.

| | Rust | Java | Gap |
|---|---:|---:|---|
| **CPU:** the language does the math, simple loop | 183.0 tokens/s | 162.2 tokens/s | Rust is 13% faster |
| **CPU:** same math, arranged for the processor | 596.3 tokens/s | 491.0 tokens/s | Rust is 21% faster |
| **GPU:** a shared engine does the math, text | 122.6 tokens/s | 123.0 tokens/s | Tie |
| **GPU:** a shared engine does the math, photos | 301.6 images/s | 299.7 images/s | Under 1% |

On the GPU, one token takes 8.13 ms. The engine uses 8.10 ms of it, and Java uses 0.03 ms.

## All six languages

Speed compared with the fastest language in each column. Higher is better.

| Language | CPU, simple loop | CPU, arranged loop | GPU, photos | GPU, text |
|---|---:|---:|---:|---:|
| C++ | 100% | 97% | 99.4% | 99.9% |
| Rust | 99% | 100% | 99.3% | 99.6% |
| Go | 78% | 74% | 100% | 99.8% |
| Java | 88% | 82% | 98.7% | 99.9% |
| Node.js | 52% | 25% | 89.0% | 99.0% |
| Python | 1.5% | not run | 92.1% | 100% |

Python runs without libraries on the CPU and with NumPy on the GPU track.

- **On the CPU, the language matters a lot.** Plain Python is about 66 times slower than C++.
- **On the GPU, it nearly vanishes.** Writing text, all six land within about 1%.
- **What remains is the work around the model.** Each photo needs its pixels prepared and its results filtered on the
  CPU. That is where Node.js loses 11% and Python 8%.
- **How the loop is written matters more than Java or Rust.** Rearranging one loop made C++, Rust, Java, and Go about
  3 times faster.

## Two experiments

| | [CPU track](cpu/README.md) | [GPU track](gpu/README.md) |
|---|---|---|
| Who does the math | The language | A shared GPU engine |
| Model | `stories15M`, a small Llama | Qwen3 1.7B and YOLOv8n |
| What each language does | Everything, written from scratch | The work before and after the GPU |
| Correct answers required | The same 256 tokens as a C reference | The same detections on 1,000 photos and the same 2,560 tokens |

Each result is the average of four fresh processes, after discarding a first one. Every process warms up for 10 rounds
before its 10 timed rounds. (On the CPU, Python warms up for 10 tokens and times one round.) The [CPU](cpu/design.md)
and [GPU](gpu/design.md) design notes explain the choices.

## Read this before quoting the numbers

- One machine: an NVIDIA GB10 (DGX Spark). Other hardware will give other numbers.
- One request at a time. Heavy traffic could change the order, and it has not been tested.
- Details in this project's own code slowed Node.js and Go until they were fixed. The
  [GPU track](gpu/README.md) says what changed. If you find another one, open an issue.

## Run it yourself

You need a DGX Spark or a similar ARM64 Linux machine. The GPU track also needs CUDA 13. Versions are pinned, downloads
are checked, and everything installs inside this folder without sudo.

```bash
toolchain/install.sh
```

Then follow either track:

| Track | Install | Build | Run | Run time |
|---|---|---|---|---|
| CPU | `cpu/install.sh` | `cpu/build.sh` | `cpu/benchmark.sh` | about 35 minutes |
| GPU | `gpu/install.sh` | `gpu/build.sh` | `gpu/benchmark.sh` | about 35 minutes |

Models and photos are downloaded, never stored here, and keep their own licenses.

## Layout

```
toolchain/   the six pinned language toolchains, shared by both tracks
cpu/         the language does the math
gpu/         the GPU does the math
video/       the film, and the Blender and Python code that makes it from the results
```

## License

[Apache 2.0](LICENSE) for everything in this repository. The models, photos, engines, and libraries that the install
scripts download keep their own licenses. YOLOv8 is AGPL-3.0, so check its terms before you build on it.
