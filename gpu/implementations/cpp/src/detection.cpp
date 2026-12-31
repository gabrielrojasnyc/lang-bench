#include "detection.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace {

constexpr int kPhotosPerRound = 100;
constexpr size_t kPlane = 640 * 640;
constexpr size_t kPhotoBytes = kPlane * 3;
constexpr size_t kBoxes = 8400;
constexpr int kLabels = 80;
constexpr float kMinScore = 0.25f;
constexpr float kMaxOverlap = 0.7f;

float overlap(const Detection& a, const Detection& b) {
    const float width = std::min(a.right, b.right) - std::max(a.left, b.left);
    const float height = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
    if (width <= 0 || height <= 0) return 0;
    const float shared = width * height;
    const float area_a = (a.right - a.left) * (a.bottom - a.top);
    const float area_b = (b.right - b.left) * (b.bottom - b.top);
    return shared / (area_a + area_b - shared);
}

// Keeps the best box for each object: highest score first, dropping boxes that mostly cover one already kept.
std::vector<Detection> suppress(std::vector<Detection> candidates) {
    std::ranges::stable_sort(candidates, std::ranges::greater{}, &Detection::score);
    std::vector<Detection> kept;
    for (const Detection& candidate : candidates) {
        const bool duplicate = std::ranges::any_of(kept, [&](const Detection& other) {
            return other.label == candidate.label && overlap(other, candidate) > kMaxOverlap;
        });
        if (!duplicate) kept.push_back(candidate);
    }
    return kept;
}

}  // namespace

PhotoDetector::PhotoDetector(const std::string& model_path, const std::string& photos_path)
    : engine_(detector_open(model_path.c_str()), detector_close),
      photos_(open(photos_path.c_str(), O_RDONLY)),
      photo_(kPhotoBytes),
      pixels_(kPhotoBytes),
      predictions_((4 + kLabels) * kBoxes),
      best_score_(kBoxes),
      best_label_(kBoxes) {
    if (!engine_) throw std::runtime_error(detector_error());
    if (photos_ < 0) throw std::runtime_error("cannot open " + photos_path);
}

PhotoDetector::~PhotoDetector() { close(photos_); }

DetectionRound PhotoDetector::run_round(int round) {
    DetectionRound result;
    for (int i = 0; i < kPhotosPerRound; ++i) {
        const auto start = std::chrono::steady_clock::now();
        read_photo(round * kPhotosPerRound + i);
        prepare_pixels();
        const int64_t engine_ns = detector_run(engine_.get(), pixels_.data(), predictions_.data());
        if (engine_ns < 0) throw std::runtime_error(detector_error());
        result.output.push_back(find_objects());
        result.item_ns.push_back(std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count());
        result.engine_ns.push_back(engine_ns);
    }
    return result;
}

void PhotoDetector::read_photo(int index) {
    const off_t offset = static_cast<off_t>(index) * kPhotoBytes;
    if (pread(photos_, photo_.data(), kPhotoBytes, offset) != static_cast<ssize_t>(kPhotoBytes))
        throw std::runtime_error("cannot read photo");
}

// From interleaved bytes (red, green, blue, red, ...) to one plane per color, scaled to 0..1.
void PhotoDetector::prepare_pixels() {
    const uint8_t* photo = photo_.data();
    float* red = pixels_.data();
    float* green = red + kPlane;
    float* blue = green + kPlane;
    for (size_t i = 0; i < kPlane; ++i) {
        red[i] = photo[3 * i] / 255.0f;
        green[i] = photo[3 * i + 1] / 255.0f;
        blue[i] = photo[3 * i + 2] / 255.0f;
    }
}

std::vector<Detection> PhotoDetector::find_objects() {
    std::ranges::fill(best_score_, 0.0f);
    std::ranges::fill(best_label_, 0);
    for (int label = 0; label < kLabels; ++label) {
        const float* scores = predictions_.data() + (4 + label) * kBoxes;
        for (size_t box = 0; box < kBoxes; ++box) {
            if (scores[box] > best_score_[box]) {
                best_score_[box] = scores[box];
                best_label_[box] = label;
            }
        }
    }

    const float* center_x = predictions_.data();
    const float* center_y = center_x + kBoxes;
    const float* width = center_y + kBoxes;
    const float* height = width + kBoxes;
    std::vector<Detection> candidates;
    for (size_t box = 0; box < kBoxes; ++box) {
        if (best_score_[box] <= kMinScore) continue;
        const float half_width = width[box] / 2, half_height = height[box] / 2;
        candidates.push_back({center_x[box] - half_width, center_y[box] - half_height, center_x[box] + half_width,
                              center_y[box] + half_height, best_score_[box], best_label_[box]});
    }
    return suppress(std::move(candidates));
}
