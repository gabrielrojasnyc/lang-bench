// Usage: prompts <model> <prompts.txt> <tokens to generate> <prompt tokens output> <expected tokens output>
//
// Turns every prompt into token ids once, so that all languages start from the same numbers. Then records what
// llama.cpp's own greedy sampler generates, as the answer key for every language.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <llama.h>

namespace {

constexpr int kContext = 512;

// Qwen3's chat format, with its optional thinking step left empty.
std::string chat(const std::string& prompt) {
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
    std::vector<llama_token> tokens(text.size());
    const int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, true);
    if (count < 0) throw std::runtime_error("cannot tokenize");
    tokens.resize(count);
    return tokens;
}

std::string text_of(const llama_vocab* vocab, const std::vector<llama_token>& tokens) {
    std::string text(tokens.size() * 16, '\0');
    const int length = llama_detokenize(vocab, tokens.data(), tokens.size(), text.data(), text.size(), false, true);
    if (length < 0) throw std::runtime_error("cannot detokenize");
    text.resize(length);
    return text;
}

void decode(llama_context* context, llama_batch_ext* batch, const std::vector<llama_token>& tokens, llama_pos first) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = first + static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(batch, index, &position);
        llama_batch_ext_set_output_logits(batch, index, i + 1 == tokens.size());
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) throw std::runtime_error("cannot decode");
}

void write_line(std::ofstream& out, const std::vector<llama_token>& tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) out << (i ? " " : "") << tokens[i];
    out << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: prompts <model> <prompts.txt> <steps> <prompt tokens> <expected tokens>\n";
        return 1;
    }
    const int steps = std::atoi(argv[3]);
    llama_log_set([](ggml_log_level level, const char* text, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = -1;
    llama_model* model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) throw std::runtime_error("cannot load the model");
    const llama_vocab* vocab = llama_model_get_vocab(model);

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = kContext;
    llama_context* context = llama_init_from_model(model, context_params);
    if (context == nullptr) throw std::runtime_error("cannot create a context");
    llama_batch_ext* batch = llama_batch_ext_init(context);
    llama_sampler* greedy = llama_sampler_init_greedy();

    std::ifstream prompts(argv[2]);
    std::ofstream prompt_tokens(argv[4]), expected_tokens(argv[5]);
    for (std::string prompt; std::getline(prompts, prompt);) {
        const std::vector<llama_token> input = tokenize(vocab, chat(prompt));
        std::vector<llama_token> output;
        llama_memory_clear(llama_get_memory(context), false);
        decode(context, batch, input, 0);
        for (int step = 0; step < steps; ++step) {
            output.push_back(llama_sampler_sample(greedy, context, -1));
            if (step + 1 < steps) decode(context, batch, {output.back()}, static_cast<llama_pos>(input.size()) + step);
        }
        write_line(prompt_tokens, input);
        write_line(expected_tokens, output);
        const auto end = std::ranges::find_if(output, [&](llama_token token) { return llama_vocab_is_eog(vocab, token); });
        std::cout << "--- " << prompt << " (" << input.size() << " tokens in, answer ends at " << end - output.begin()
                  << ")\n" << text_of(vocab, output).substr(0, 160) << "\n";
    }
    llama_sampler_free(greedy);
    llama_batch_ext_free(batch);
    llama_free(context);
    llama_model_free(model);
}
