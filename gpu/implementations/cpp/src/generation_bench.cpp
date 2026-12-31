#include "generation.hpp"
#include "harness.hpp"

int main(int argc, char** argv) {
    TextGenerator workload(required_env("LANG_BENCH_MODEL"), required_env("LANG_BENCH_INPUT"));
    return run_benchmark(argc, argv, workload);
}
