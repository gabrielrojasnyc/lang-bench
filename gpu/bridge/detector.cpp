#include "detector.h"

#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>

namespace {

constexpr std::array<int64_t, 4> kInputShape{1, 3, 640, 640};
constexpr std::array<int64_t, 3> kOutputShape{1, 84, 8400};
constexpr size_t kInputSize = 3 * 640 * 640;
constexpr size_t kOutputSize = 84 * 8400;

thread_local std::string last_error;

Ort::SessionOptions gpu_only() {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    // Fail loudly instead of quietly running part of the model on the CPU.
    options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");

    const OrtApi& api = Ort::GetApi();
    OrtCUDAProviderOptionsV2* cuda = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
    const std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)> owner(
        cuda, api.ReleaseCUDAProviderOptions);
    // The default, EXHAUSTIVE, times candidate algorithms at startup and may pick a different one each run.
    const char* keys[] = {"cudnn_conv_algo_search"};
    const char* values[] = {"HEURISTIC"};
    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, keys, values, 1));
    options.AppendExecutionProvider_CUDA_V2(*cuda);
    return options;
}

template <size_t N>
void require_shape(const Ort::TypeInfo& info, const std::array<int64_t, N>& expected, const char* what) {
    const std::vector<int64_t> shape = info.GetTensorTypeAndShapeInfo().GetShape();
    if (!std::equal(shape.begin(), shape.end(), expected.begin(), expected.end()))
        throw std::runtime_error(std::string("unexpected model ") + what + " shape");
}

}  // namespace

struct detector {
    explicit detector(const char* path) : session(environment, path, gpu_only()) {
        require_shape(session.GetInputTypeInfo(0), kInputShape, "input");
        require_shape(session.GetOutputTypeInfo(0), kOutputShape, "output");
    }

    void run(const float* pixels, float* predictions) {
        const Ort::Value input = Ort::Value::CreateTensor<float>(
            memory, const_cast<float*>(pixels), kInputSize, kInputShape.data(), kInputShape.size());
        Ort::Value output = Ort::Value::CreateTensor<float>(
            memory, predictions, kOutputSize, kOutputShape.data(), kOutputShape.size());
        const char* input_names[] = {input_name.c_str()};
        const char* output_names[] = {output_name.c_str()};
        session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, &output, 1);
    }

    Ort::Env environment{ORT_LOGGING_LEVEL_ERROR, "lang-bench"};
    Ort::Session session;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_name = session.GetInputNameAllocated(0, allocator).get();
    std::string output_name = session.GetOutputNameAllocated(0, allocator).get();
};

detector* detector_open(const char* model_path) {
    try {
        return new detector(model_path);
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

int64_t detector_run(detector* self, const float* pixels, float* predictions) {
    try {
        const auto start = std::chrono::steady_clock::now();
        self->run(pixels, predictions);
        return std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count();
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

void detector_close(detector* self) { delete self; }

const char* detector_error(void) { return last_error.c_str(); }
