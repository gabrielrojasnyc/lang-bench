#!/usr/bin/env bash
# Downloads the two GPU engines, both models, and the photos, then builds llama.cpp. Run toolchain/install.sh first.
set -euo pipefail
cd "$(dirname "$0")/.."
source gpu/versions.env
source gpu/env.sh
source toolchain/fetch.sh
mkdir -p .toolchains .downloads models

fetch "$ORT_HEADERS_URL" sha256 "$ORT_HEADERS_SHA256" .downloads/onnxruntime-headers.tgz
fetch "$ORT_WHEEL_URL"   sha256 "$ORT_WHEEL_SHA256"   .downloads/onnxruntime_gpu.whl
fetch "$CUDNN_URL"       sha256 "$CUDNN_SHA256"       .downloads/cudnn.whl
fetch "$YOLO_URL"        sha256 "$YOLO_SHA256"        models/yolov8n.onnx
fetch "$QWEN_URL"        sha256 "$QWEN_SHA256"        models/qwen3-1.7b-q8_0.gguf
fetch "$COCO_URL"        sha256 "$COCO_SHA256"        .downloads/coco-val2017.zip

unpack       .downloads/onnxruntime-headers.tgz onnxruntime-headers
unpack_wheel .downloads/onnxruntime_gpu.whl     onnxruntime-gpu
unpack_wheel .downloads/cudnn.whl               cudnn
ln -sf libonnxruntime.so.1.32.0 .toolchains/onnxruntime-gpu/onnxruntime/capi/libonnxruntime.so.1

checkout https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_COMMIT" .toolchains/llama.cpp
cmake -S .toolchains/llama.cpp -B .toolchains/llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=native \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF > /dev/null
cmake --build .toolchains/llama.cpp/build --target llama -j "$(nproc)" > /dev/null

echo "installed ONNX Runtime, cuDNN, llama.cpp, both models, and the photos"
