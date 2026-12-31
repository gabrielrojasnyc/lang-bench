#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

enum class Kernel { plain, vectorizable };

Kernel parse_kernel(const std::string& name);

// Stored row by row for the plain kernel, column by column for the vectorizable one.
class Matrix {
public:
    Matrix(std::vector<float> row_major, size_t rows, size_t cols, Kernel kernel);

    void multiply(std::span<const float> x, std::span<float> out) const;
    void copy_row(size_t row, std::span<float> out) const;

private:
    void multiply_by_rows(std::span<const float> x, std::span<float> out) const;
    void multiply_by_columns(std::span<const float> x, std::span<float> out) const;

    std::vector<float> weights_;
    size_t rows_;
    size_t cols_;
    Kernel kernel_;
};

struct Config {
    size_t dim, hidden_dim, layers, heads, kv_heads, vocab, context;
    size_t head_size() const { return dim / heads; }
    size_t kv_dim() const { return head_size() * kv_heads; }
};

struct Layer {
    Matrix query, key, value, output;
    Matrix gate, down, up;
    std::vector<float> attention_norm, feed_forward_norm;
    std::vector<float> key_cache, value_cache;
};

struct Generation {
    std::vector<int32_t> tokens;
    std::vector<int64_t> token_ns;
};

class Model {
public:
    Model(const std::string& path, Kernel kernel);

    // Greedy decoding from the BOS token.
    Generation generate(size_t steps);
    std::span<const float> logits() const { return logits_; }

private:
    void forward(int32_t token, size_t position);
    void attend(Layer& layer, size_t position);
    void feed_forward(const Layer& layer);
    void rotate(std::span<float> heads, size_t position) const;

    Config config_{};
    std::vector<Matrix> embedding_;
    std::vector<Matrix> classifier_;
    std::vector<Layer> layers_;
    std::vector<float> final_norm_;
    std::vector<float> rope_cos_, rope_sin_;

    std::vector<float> x_, normed_, attended_, projected_, query_, scores_;
    std::vector<float> hidden_, hidden_up_, logits_;
};
