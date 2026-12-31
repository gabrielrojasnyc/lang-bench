#include "detection.hpp"
#include "harness.hpp"

std::ostream& operator<<(std::ostream& out, const Detection& d) {
    return out << '[' << d.left << ',' << d.top << ',' << d.right << ',' << d.bottom << ',' << d.score << ',' << d.label << ']';
}

int main(int argc, char** argv) {
    PhotoDetector workload(required_env("LANG_BENCH_MODEL"), required_env("LANG_BENCH_INPUT"));
    return run_benchmark(argc, argv, workload);
}
