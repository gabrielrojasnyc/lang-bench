#include "generator.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include <llama.h>

namespace {

thread_local std::string last_error;

void log_errors_only(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

template <auto Release>
struct Deleter {
    template <typename T>
    void operator()(T* value) const { Release(value); }
};

using Model = std::unique_ptr<llama_model, Deleter<llama_model_free>>;
using Context = std::unique_ptr<llama_context, Deleter<llama_free>>;
using Batch = std::unique_ptr<llama_batch_ext, Deleter<llama_batch_ext_free>>;

Model load(const char* path) {
    llama_log_set(log_errors_only, nullptr);
    llama_backend_init();
    if (!llama_supports_gpu_offload()) throw std::runtime_error("llama.cpp found no GPU");
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = -1;
    // Read the file instead of mapping it, so the 1.8 GB on disk does not count as process memory.
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    Model model(llama_model_load_from_file(path, params));
    if (!model) throw std::runtime_error(std::string("cannot load ") + path);
    return model;
}

Context start(llama_model* model, int32_t max_tokens) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = max_tokens;
    params.n_batch = max_tokens;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    Context context(llama_init_from_model(model, params));
    if (!context) throw std::runtime_error("cannot create a llama.cpp context");
    return context;
}

}  // namespace

struct generator {
    generator(const char* path, int32_t max_tokens)
        : model(load(path)), context(start(model.get(), max_tokens)), batch(llama_batch_ext_init(context.get())) {}

    void prompt(const int32_t* tokens, int32_t count, float* scores) {
        llama_memory_clear(llama_get_memory(context.get()), false);
        position = 0;
        append(tokens, count, scores);
    }

    void append(const int32_t* tokens, int32_t count, float* scores) {
        llama_batch_ext_clear(batch.get());
        for (int32_t i = 0; i < count; ++i) {
            const int32_t index = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            if (index < 0) throw std::runtime_error("invalid token, or prompt too long");
            const llama_pos token_position = position + i;
            llama_batch_ext_set_pos(batch.get(), index, &token_position);
            llama_batch_ext_set_output_logits(batch.get(), index, i == count - 1);
        }
        if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
            throw std::runtime_error("llama_process failed");
        position += count;
        std::memcpy(scores, llama_get_logits_ith(context.get(), -1), vocabulary * sizeof(float));
    }

    Model model;
    Context context;
    Batch batch;
    int32_t vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    llama_pos position = 0;
};

namespace {

template <typename Work>
int64_t timed(Work work) {
    try {
        const auto start = std::chrono::steady_clock::now();
        work();
        return std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count();
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

}  // namespace

generator* generator_open(const char* model_path, int32_t max_tokens) {
    try {
        return new generator(model_path, max_tokens);
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

int32_t generator_vocabulary(const generator* self) { return self->vocabulary; }

int64_t generator_prompt(generator* self, const int32_t* tokens, int32_t count, float* scores) {
    return timed([&] { self->prompt(tokens, count, scores); });
}

int64_t generator_next(generator* self, int32_t token, float* scores) {
    return timed([&] { self->append(&token, 1, scores); });
}

void generator_close(generator* self) { delete self; }

const char* generator_error(void) { return last_error.c_str(); }
