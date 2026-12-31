### Finding objects in 1,000 photos: YOLOv8n

| Language | Images/s | Range across runs | Speed vs fastest | p50 | p99 | Time in GPU engine | Time in language | Peak memory | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Go | 303.7 | 302.5 to 304.9 | 100.0% | 3.27 ms | 3.88 ms | 2.66 ms | 0.63 ms | 1067 MB | 65% |
| C++ | 301.9 | 300.7 to 303.1 | 99.4% | 3.30 ms | 3.93 ms | 2.66 ms | 0.65 ms | 1069 MB | 65% |
| Rust | 301.6 | 299.6 to 304.2 | 99.3% | 3.30 ms | 3.91 ms | 2.66 ms | 0.65 ms | 1076 MB | 65% |
| Java | 299.7 | 299.0 to 300.9 | 98.7% | 3.32 ms | 3.85 ms | 2.66 ms | 0.68 ms | 1110 MB | 64% |
| Python | 279.9 | 279.0 to 281.5 | 92.1% | 3.54 ms | 4.19 ms | 2.66 ms | 0.91 ms | 1126 MB | 60% |
| Node.js | 270.3 | 269.5 to 271.0 | 89.0% | 3.68 ms | 4.30 ms | 2.66 ms | 1.04 ms | 1153 MB | 58% |

### Writing text: Qwen3 1.7B, 256 tokens per prompt

| Language | Tokens/s | Range across runs | Speed vs fastest | p50 | p99 | Time in GPU engine | Time in language | Peak memory | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Python | 123.1 | 123.0 to 123.2 | 100.0% | 8.06 ms | 9.10 ms | 8.10 ms | 0.02 ms | 795 MB | 96% |
| C++ | 123.0 | 123.0 to 123.1 | 99.9% | 8.06 ms | 9.13 ms | 8.09 ms | 0.04 ms | 741 MB | 95% |
| Java | 123.0 | 122.9 to 123.1 | 99.9% | 8.07 ms | 9.12 ms | 8.10 ms | 0.03 ms | 804 MB | 95% |
| Go | 122.8 | 122.7 to 122.9 | 99.8% | 8.08 ms | 9.16 ms | 8.10 ms | 0.04 ms | 747 MB | 95% |
| Rust | 122.6 | 122.6 to 122.7 | 99.6% | 8.09 ms | 9.19 ms | 8.10 ms | 0.06 ms | 746 MB | 95% |
| Node.js | 121.9 | 121.9 to 121.9 | 99.0% | 8.14 ms | 9.14 ms | 8.10 ms | 0.10 ms | 818 MB | 95% |

### Environment

| | |
|---|---|
| date | 2026-12-31T20:52:20+00:00 |
| machine | NVIDIA GB10 (DGX Spark) |
| cores | 15-19 (Cortex-X925) |
| kernel | 7.0.0-1027-nvidia |
| GPU driver | 580.196.07 |
| engines | ONNX Runtime 1.32.0 with cuDNN 9.29.0, llama.cpp 1.3.0 |
| models | YOLOv8n (32-bit), Qwen3 1.7B (8-bit) |
| C++ | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 |
| Rust | rustc 1.101.0 (4fe83d837 2026-12-22) |
| Go | go version go1.27.5 linux/arm64 |
| Java | openjdk version "25.0.5.1" 2026-11-17 LTS |
| Node.js | v26.15.1 |
| Python | 3.15.3 |
