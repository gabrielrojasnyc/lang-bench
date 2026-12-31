### Plain loop: the obvious code

| Language | Tokens/s | Range across runs | Speed vs fastest | p50 per token | p99 per token | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| C++ | 184.2 | 184.1 to 184.3 | 100.0% | 5.43 ms | 5.52 ms | 66 MB |
| Rust | 183.0 | 182.9 to 183.1 | 99.4% | 5.46 ms | 5.56 ms | 69 MB |
| Java | 162.2 | 162.0 to 162.3 | 88.1% | 6.17 ms | 6.34 ms | 132 MB |
| Go | 143.7 | 143.6 to 143.8 | 78.0% | 6.96 ms | 7.13 ms | 67 MB |
| Node.js | 95.3 | 92.9 to 96.3 | 51.8% | 10.41 ms | 11.56 ms | 140 MB |
| Python | 2.79 | 2.79 to 2.80 | 1.5% | 357.61 ms | 373.51 ms | 667 MB |

### Vectorizable loop: same math, arranged so a compiler can vectorize it

| Language | Tokens/s | Range across runs | Speed vs fastest | p50 per token | p99 per token | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 596.3 | 590.5 to 600.1 | 100.0% | 1.68 ms | 1.80 ms | 72 MB |
| C++ | 578.6 | 570.0 to 586.2 | 97.0% | 1.73 ms | 1.84 ms | 73 MB |
| Java | 491.0 | 485.1 to 495.6 | 82.3% | 2.03 ms | 2.24 ms | 258 MB |
| Go | 439.8 | 437.6 to 442.6 | 73.8% | 2.28 ms | 2.46 ms | 125 MB |
| Node.js | 150.7 | 150.4 to 151.2 | 25.3% | 6.64 ms | 7.02 ms | 170 MB |

### Environment

| | |
|---|---|
| date | 2026-12-31T19:18:11+00:00 |
| machine | NVIDIA GB10 (DGX Spark) |
| cores | 15-19 (Cortex-X925) |
| kernel | 7.0.0-1027-nvidia |
| governor | performance |
| C++ | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 |
| Rust | rustc 1.101.0 (4fe83d837 2026-12-22) |
| Go | go version go1.27.5 linux/arm64 |
| Java | openjdk version "25.0.5.1" 2026-11-17 LTS |
| Node.js | v26.15.1 |
| Python | 3.15.3 |
