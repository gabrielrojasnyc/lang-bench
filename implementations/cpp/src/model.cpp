#include "model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {

constexpr int32_t kBosToken = 1;
constexpr float kNormEpsilon = 1e-5f;

std::vector<float> read_floats(std::ifstream& file, size_t count) {
    std::vector<float> values(count);
    file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!file) throw std::runtime_error("model file is truncated");
    return values;
}

float dot(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

void add_scaled(std::span<float> out, std::span<const float> values, float scale) {
    for (size_t i = 0; i < out.size(); ++i) out[i] += scale * values[i];
}

void rms_norm(std::span<float> out, std::span<const float> x, std::span<const float> weight) {
    const float scale = 1.0f / std::sqrt(dot(x, x) / static_cast<float>(x.size()) + kNormEpsilon);
    for (size_t i = 0; i < out.size(); ++i) out[i] = weight[i] * (scale * x[i]);
}

void softmax(std::span<float> values) {
    const float max = *std::max_element(values.begin(), values.end());
    float sum = 0.0f;
    for (float& value : values) {
        value = std::exp(value - max);
        sum += value;
    }
    for (float& value : values) value /= sum;
}

}  // namespace

Kernel parse_kernel(const std::string& name) {
    if (name == "plain") return Kernel::plain;
    if (name == "vectorizable") return Kernel::vectorizable;
    throw std::invalid_argument("unknown kernel: " + name);
}

Matrix::Matrix(std::vector<float> row_major, size_t rows, size_t cols, Kernel kernel)
    : weights_(std::move(row_major)), rows_(rows), cols_(cols), kernel_(kernel) {
    if (cols % 4 != 0) throw std::invalid_argument("matrix width must be a multiple of 4");
    if (kernel == Kernel::plain) return;

    std::vector<float> column_major(weights_.size());
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < cols; ++col) column_major[col * rows + row] = weights_[row * cols + col];
    weights_ = std::move(column_major);
}

void Matrix::multiply(std::span<const float> x, std::span<float> out) const {
    if (kernel_ == Kernel::plain) multiply_by_rows(x, out);
    else multiply_by_columns(x, out);
}

void Matrix::multiply_by_rows(std::span<const float> x, std::span<float> out) const {
    for (size_t row = 0; row < rows_; ++row) {
        const float* weights = &weights_[row * cols_];
        float sum = 0.0f;
        for (size_t col = 0; col < cols_; ++col) sum += weights[col] * x[col];
        out[row] = sum;
    }
}

void Matrix::multiply_by_columns(std::span<const float> x, std::span<float> out) const {
    std::fill(out.begin(), out.end(), 0.0f);
    for (size_t col = 0; col < cols_; col += 4) {
        const float* a = &weights_[col * rows_];
        const float* b = a + rows_;
        const float* c = b + rows_;
        const float* d = c + rows_;
        const float xa = x[col], xb = x[col + 1], xc = x[col + 2], xd = x[col + 3];
        for (size_t row = 0; row < rows_; ++row)
            out[row] = out[row] + a[row] * xa + b[row] * xb + c[row] * xc + d[row] * xd;
    }
}

void Matrix::copy_row(size_t row, std::span<float> out) const {
    for (size_t col = 0; col < cols_; ++col)
        out[col] = kernel_ == Kernel::plain ? weights_[row * cols_ + col] : weights_[col * rows_ + row];
}

Model::Model(const std::string& path, Kernel kernel) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);

    std::array<int32_t, 7> header{};
    file.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    const bool shared_classifier = header[5] > 0;
    config_ = {size_t(header[0]), size_t(header[1]), size_t(header[2]), size_t(header[3]),
               size_t(header[4]), size_t(std::abs(header[5])), size_t(header[6])};
    const auto& [dim, hidden_dim, layer_count, heads, kv_heads, vocab, context] = config_;
    const size_t kv_dim = config_.kv_dim();

    const auto read_matrix = [&](size_t rows, size_t cols) {
        return Matrix(read_floats(file, rows * cols), rows, cols, kernel);
    };
    const auto read_matrices = [&](size_t rows, size_t cols) {
        std::vector<Matrix> matrices;
        for (size_t i = 0; i < config_.layers; ++i) matrices.push_back(read_matrix(rows, cols));
        return matrices;
    };
    const auto read_norms = [&] {
        std::vector<std::vector<float>> norms;
        for (size_t i = 0; i < config_.layers; ++i) norms.push_back(read_floats(file, config_.dim));
        return norms;
    };

    embedding_.push_back(read_matrix(vocab, dim));
    auto attention_norms = read_norms();
    auto queries = read_matrices(dim, dim);
    auto keys = read_matrices(kv_dim, dim);
    auto values = read_matrices(kv_dim, dim);
    auto outputs = read_matrices(dim, dim);
    auto feed_forward_norms = read_norms();
    auto gates = read_matrices(hidden_dim, dim);
    auto downs = read_matrices(dim, hidden_dim);
    auto ups = read_matrices(hidden_dim, dim);
    final_norm_ = read_floats(file, dim);
    read_floats(file, context * config_.head_size());  // unused precomputed rotations
    if (!shared_classifier) classifier_.push_back(read_matrix(vocab, dim));

    for (size_t i = 0; i < layer_count; ++i)
        layers_.push_back({std::move(queries[i]), std::move(keys[i]), std::move(values[i]), std::move(outputs[i]),
                           std::move(gates[i]), std::move(downs[i]), std::move(ups[i]),
                           std::move(attention_norms[i]), std::move(feed_forward_norms[i]),
                           std::vector<float>(context * kv_dim), std::vector<float>(context * kv_dim)});

    const size_t pairs = config_.head_size() / 2;
    rope_cos_.resize(context * pairs);
    rope_sin_.resize(context * pairs);
    for (size_t position = 0; position < context; ++position)
        for (size_t pair = 0; pair < pairs; ++pair) {
            const double angle = double(position) / std::pow(10000.0, 2.0 * double(pair) / double(config_.head_size()));
            rope_cos_[position * pairs + pair] = float(std::cos(angle));
            rope_sin_[position * pairs + pair] = float(std::sin(angle));
        }

    for (auto* buffer : {&x_, &normed_, &attended_, &projected_, &query_}) buffer->resize(dim);
    for (auto* buffer : {&hidden_, &hidden_up_}) buffer->resize(hidden_dim);
    scores_.resize(context);
    logits_.resize(vocab);
}

Generation Model::generate(size_t steps) {
    using Clock = std::chrono::steady_clock;
    Generation generation;
    generation.tokens.reserve(steps);
    generation.token_ns.reserve(steps);

    int32_t token = kBosToken;
    for (size_t position = 0; position < steps; ++position) {
        const auto start = Clock::now();
        forward(token, position);
        token = static_cast<int32_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        const auto elapsed = Clock::now() - start;
        generation.tokens.push_back(token);
        generation.token_ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    }
    return generation;
}

void Model::forward(int32_t token, size_t position) {
    embedding_.front().copy_row(static_cast<size_t>(token), x_);
    for (Layer& layer : layers_) {
        rms_norm(normed_, x_, layer.attention_norm);
        attend(layer, position);
        add_scaled(x_, projected_, 1.0f);

        rms_norm(normed_, x_, layer.feed_forward_norm);
        feed_forward(layer);
        add_scaled(x_, projected_, 1.0f);
    }
    rms_norm(normed_, x_, final_norm_);
    (classifier_.empty() ? embedding_ : classifier_).front().multiply(normed_, logits_);
}

void Model::attend(Layer& layer, size_t position) {
    const size_t head_size = config_.head_size();
    const size_t kv_dim = config_.kv_dim();
    const size_t heads_per_kv = config_.heads / config_.kv_heads;
    const std::span<float> keys(layer.key_cache), values(layer.value_cache);

    layer.query.multiply(normed_, query_);
    layer.key.multiply(normed_, keys.subspan(position * kv_dim, kv_dim));
    layer.value.multiply(normed_, values.subspan(position * kv_dim, kv_dim));
    rotate(query_, position);
    rotate(keys.subspan(position * kv_dim, kv_dim), position);

    std::fill(attended_.begin(), attended_.end(), 0.0f);
    const std::span<float> scores = std::span(scores_).first(position + 1);
    const float scale = std::sqrt(static_cast<float>(head_size));
    for (size_t head = 0; head < config_.heads; ++head) {
        const std::span<const float> query = std::span(query_).subspan(head * head_size, head_size);
        const std::span<float> out = std::span(attended_).subspan(head * head_size, head_size);
        const size_t kv_offset = (head / heads_per_kv) * head_size;

        for (size_t past = 0; past <= position; ++past)
            scores[past] = dot(query, keys.subspan(past * kv_dim + kv_offset, head_size)) / scale;
        softmax(scores);
        for (size_t past = 0; past <= position; ++past)
            add_scaled(out, values.subspan(past * kv_dim + kv_offset, head_size), scores[past]);
    }
    layer.output.multiply(attended_, projected_);
}

void Model::feed_forward(const Layer& layer) {
    layer.gate.multiply(normed_, hidden_);
    layer.up.multiply(normed_, hidden_up_);
    for (size_t i = 0; i < hidden_.size(); ++i)
        hidden_[i] = hidden_[i] * (1.0f / (1.0f + std::exp(-hidden_[i]))) * hidden_up_[i];
    layer.down.multiply(hidden_, projected_);
}

void Model::rotate(std::span<float> heads, size_t position) const {
    const size_t pairs = config_.head_size() / 2;
    for (size_t i = 0; i < heads.size() / 2; ++i) {
        const float cos = rope_cos_[position * pairs + i % pairs];
        const float sin = rope_sin_[position * pairs + i % pairs];
        const float even = heads[2 * i], odd = heads[2 * i + 1];
        heads[2 * i] = even * cos - odd * sin;
        heads[2 * i + 1] = even * sin + odd * cos;
    }
}
