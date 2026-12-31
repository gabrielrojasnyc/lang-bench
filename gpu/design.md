# GPU track: design

## Question
In the CPU track, the language does the math and the gaps are large. How much of that gap survives when a GPU does
the math, as it does in production?

## Approach
Every language calls the same two engines and does the work before and after them itself.

Rejected alternatives:
- **Each language's own GPU packages.** Closer to what people install, but they do not exist for this machine. The Java
  and Node.js packages for ONNX Runtime have no ARM64 CUDA build. Different packages would also mean comparing
  engines, not languages.
- **A server per engine, called over HTTP.** Realistic, but it would mostly measure HTTP clients.

## The bridge
`bridge/` is a small C library with one function per step. The caller owns every buffer, so no language pays for a
copy the others avoid. Each call returns the nanoseconds spent inside the engine.

| Language | How it calls C |
|---|---|
| C++ | directly |
| Rust | `extern "C"` |
| Go | cgo |
| Java | the built-in Foreign Function and Memory API |
| Node.js | Koffi, passing typed arrays by pointer |
| Python | ctypes, passing NumPy arrays by pointer |

## Rules
1. Same engines, same settings, same model files, same input bytes.
2. The work around the engine is written in the language itself. Python uses NumPy, because nobody would do this in
   Python without it.
3. An implementation is timed only after its output matches the answer keys.
4. Ordinary release settings and no special flags for any language.
5. If the way ordinary code is arranged holds one language back, that is a bug in the benchmark, not a result.

## Engine settings
- **ONNX Runtime** may not fall back to the CPU. If any part of the model could not run on the GPU, it would refuse to
  start. The convolution algorithm is chosen by rule (`HEURISTIC`) instead of by timing at startup, which could pick a
  different one each run.
- **llama.cpp** keeps every layer on the GPU and always picks the highest score, so the text is identical every time.
- Both engines get one CPU thread.

## Not covered
Batching, concurrent requests, JPEG decoding, startup time, and other GPUs.
