// Qwen3 on the GPU through llama.cpp. Every language calls exactly these functions.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct generator generator;

// max_tokens: the longest prompt plus everything generated after it. Returns NULL on failure.
generator* generator_open(const char* model_path, int32_t max_tokens);

// How many scores the two functions below write: one for every token the model knows.
int32_t generator_vocabulary(const generator* self);

// Forgets the previous text, reads a prompt, and writes the scores for the token that follows it.
// Returns the nanoseconds spent inside the engine, or -1 on failure.
int64_t generator_prompt(generator* self, const int32_t* tokens, int32_t count, float* scores);

// Appends one token to the text and writes the scores for the token that follows it.
// Returns the nanoseconds spent inside the engine, or -1 on failure.
int64_t generator_next(generator* self, int32_t token, float* scores);

void generator_close(generator* self);

// Describes the last failure.
const char* generator_error(void);

#ifdef __cplusplus
}
#endif
