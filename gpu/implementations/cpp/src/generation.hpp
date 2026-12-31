#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "generator.h"

struct GenerationRound {
    std::vector<int64_t> item_ns, engine_ns;
    std::vector<int32_t> output;
};

// Continues prompts, always choosing the token with the highest score.
class TextGenerator {
public:
    TextGenerator(const std::string& model_path, const std::string& prompts_path);

    // Generates 256 tokens for one prompt and times each token. The first includes reading the prompt.
    GenerationRound run_round(int round);

private:
    std::unique_ptr<generator, decltype(&generator_close)> engine_;
    std::vector<std::vector<int32_t>> prompts_;
    std::vector<float> scores_;
};
