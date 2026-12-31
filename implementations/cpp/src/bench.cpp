#include <benchmark/benchmark.h>

#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.hpp"

namespace {

constexpr size_t kSteps = 256;
constexpr int kWarmup = 10;
constexpr int kTimed = 10;

std::string required_env(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr) throw std::runtime_error(std::string("missing ") + name);
    return value;
}

long peak_memory_kb() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
        if (line.starts_with("VmHWM:")) return std::stol(line.substr(6));
    throw std::runtime_error("VmHWM not found");
}

void write_trace(const std::string& path, const std::vector<Generation>& generations) {
    const long peak_kb = peak_memory_kb();
    std::ofstream out(path);
    const auto write_list = [&](const auto& values) {
        out << '[';
        for (size_t i = 0; i < values.size(); ++i) out << (i ? "," : "") << values[i];
        out << ']';
    };
    out << "{\"peak_memory_kb\":" << peak_kb << ",\"tokens\":";
    write_list(generations.back().tokens);
    out << ",\"token_ns\":[";
    for (size_t i = 0; i < generations.size(); ++i) {
        if (i) out << ',';
        write_list(generations[i].token_ns);
    }
    out << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
    Model model(required_env("LANG_BENCH_MODEL"), parse_kernel(required_env("LANG_BENCH_KERNEL")));
    std::vector<Generation> generations;

    for (int i = 0; i < kWarmup; ++i) generations.push_back(model.generate(kSteps));

    benchmark::RegisterBenchmark("generation", [&](benchmark::State& state) {
        for (auto _ : state) generations.push_back(model.generate(kSteps));
    })->Iterations(1)->Repetitions(kTimed)->UseRealTime()->Unit(benchmark::kMillisecond);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    write_trace(required_env("LANG_BENCH_TRACE"), generations);
}
