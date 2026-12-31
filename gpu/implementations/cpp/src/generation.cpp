#include "generation.hpp"

#include <chrono>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace {

constexpr int kSteps = 256;
constexpr int kMaxTokens = 512;

std::vector<std::vector<int32_t>> read_prompts(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<int32_t>> prompts;
    for (std::string line; std::getline(file, line);) {
        std::istringstream words(line);
        prompts.emplace_back(std::istream_iterator<int32_t>(words), std::istream_iterator<int32_t>());
    }
    return prompts;
}

int32_t highest(const std::vector<float>& scores) {
    size_t best = 0;
    for (size_t i = 1; i < scores.size(); ++i)
        if (scores[i] > scores[best]) best = i;
    return static_cast<int32_t>(best);
}

}  // namespace

TextGenerator::TextGenerator(const std::string& model_path, const std::string& prompts_path)
    : engine_(generator_open(model_path.c_str(), kMaxTokens), generator_close), prompts_(read_prompts(prompts_path)) {
    if (!engine_) throw std::runtime_error(generator_error());
    scores_.resize(generator_vocabulary(engine_.get()));
}

GenerationRound TextGenerator::run_round(int round) {
    const std::vector<int32_t>& prompt = prompts_.at(round);
    GenerationRound result;
    for (int step = 0; step < kSteps; ++step) {
        const auto start = std::chrono::steady_clock::now();
        const int64_t engine_ns =
            step == 0 ? generator_prompt(engine_.get(), prompt.data(), static_cast<int32_t>(prompt.size()), scores_.data())
                      : generator_next(engine_.get(), result.output.back(), scores_.data());
        if (engine_ns < 0) throw std::runtime_error(generator_error());
        result.output.push_back(highest(scores_));
        result.item_ns.push_back(std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count());
        result.engine_ns.push_back(engine_ns);
    }
    return result;
}
