# Source this to use the project's toolchains together with the GPU engines.
source "$(dirname "${BASH_SOURCE[0]}")/../toolchain/env.sh"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export ORT_LIB="$LANG_BENCH/.toolchains/onnxruntime-gpu/onnxruntime/capi"
export ORT_INCLUDE="$LANG_BENCH/.toolchains/onnxruntime-headers/include"
export LLAMA_ROOT="$LANG_BENCH/.toolchains/llama.cpp"
# ONNX Runtime opens cuDNN by name while it runs, so the system has to know where to look.
export LD_LIBRARY_PATH="$LANG_BENCH/.toolchains/cudnn/nvidia/cudnn/lib:$CUDA_HOME/lib64"
