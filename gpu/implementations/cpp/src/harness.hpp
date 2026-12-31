// Shared by both benchmarks: warmup, ten timed rounds with Google Benchmark, and a record of what happened.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>

inline constexpr int kRounds = 10;

inline std::string required_env(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr) throw std::runtime_error(std::string("missing ") + name);
    return value;
}

inline long peak_memory_kb() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
        if (line.starts_with("VmHWM:")) return std::stol(line.substr(6));
    throw std::runtime_error("VmHWM not found");
}

template <typename T>
std::ostream& write_json(std::ostream& out, const T& value) { return out << value; }

template <typename T>
std::ostream& write_json(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) write_json(out << (i ? "," : ""), values[i]);
    return out << ']';
}

template <typename Round>
struct Recorded {
    int64_t started_at_ms;
    Round round;
};

inline int64_t unix_ms() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

template <typename Round>
void write_trace(const std::vector<Recorded<Round>>& rounds) {
    const long peak_kb = peak_memory_kb();
    std::ofstream out(required_env("LANG_BENCH_TRACE"));
    out.precision(std::numeric_limits<float>::max_digits10);
    out << "{\"peak_memory_kb\":" << peak_kb << ",\"rounds\":[";
    for (size_t i = 0; i < rounds.size(); ++i) {
        const auto& [started_at_ms, round] = rounds[i];
        out << (i ? "," : "") << "{\"started_at_ms\":" << started_at_ms;
        write_json(out << ",\"item_ns\":", round.item_ns);
        write_json(out << ",\"engine_ns\":", round.engine_ns);
        write_json(out << ",\"output\":", round.output) << '}';
    }
    out << "]}\n";
}

template <typename Workload>
int run_benchmark(int argc, char** argv, Workload& workload) {
    std::vector<Recorded<decltype(workload.run_round(0))>> rounds;
    const auto next_round = [&] {
        const int64_t started_at_ms = unix_ms();
        rounds.push_back({started_at_ms, workload.run_round(rounds.size() % kRounds)});
    };

    const int warmup = std::stoi(required_env("LANG_BENCH_WARMUP"));
    for (int i = 0; i < warmup; ++i) next_round();

    benchmark::RegisterBenchmark("round", [&](benchmark::State& state) {
        for (auto _ : state) next_round();
    })->Iterations(1)->Repetitions(kRounds)->UseRealTime()->Unit(benchmark::kMillisecond);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    write_trace(rounds);
    return 0;
}
