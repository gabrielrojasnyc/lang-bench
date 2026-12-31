// Usage: tokens <model> <kernel> <steps>
// Prints the token ids on line 1 and the final logits on line 2.
#include <cstdio>
#include <string>

#include "model.hpp"

int main(int argc, char** argv) {
    if (argc != 4) return std::fprintf(stderr, "usage: tokens <model> <kernel> <steps>\n"), 2;
    Model model(argv[1], parse_kernel(argv[2]));
    for (const int32_t token : model.generate(std::stoul(argv[3])).tokens) std::printf("%d ", token);
    std::printf("\n");
    for (const float logit : model.logits()) std::printf("%.9g ", logit);
    std::printf("\n");
}
