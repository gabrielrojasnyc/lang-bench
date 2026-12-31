// The source of truth: karpathy/llama2.c, driven for a fixed number of greedy steps.
// Usage: reference <model> <steps>
// Prints the token ids on line 1 and the final logits on line 2.
#define TESTING
#include "run.c"

static int most_likely(const float* logits, int count) {
    int best = 0;
    for (int i = 1; i < count; i++) if (logits[i] > logits[best]) best = i;
    return best;
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: reference <model> <steps>\n"); return 2; }
    Transformer transformer;
    build_transformer(&transformer, argv[1]);
    const int steps = atoi(argv[2]);
    const int vocab = transformer.config.vocab_size;

    float* logits = NULL;
    int token = 1;
    for (int position = 0; position < steps; position++) {
        logits = forward(&transformer, token, position);
        token = most_likely(logits, vocab);
        printf("%d ", token);
    }
    printf("\n");
    for (int i = 0; i < vocab; i++) printf("%.9g ", logits[i]);
    printf("\n");
    free_transformer(&transformer);
    return 0;
}
