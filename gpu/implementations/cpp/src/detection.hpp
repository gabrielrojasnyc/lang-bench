#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "detector.h"

struct Detection {
    float left, top, right, bottom, score;
    int label;
};

struct DetectionRound {
    std::vector<int64_t> item_ns, engine_ns;
    std::vector<std::vector<Detection>> output;
};

// Finds objects in photos stored as raw 640 x 640 x 3 bytes, one photo after another.
class PhotoDetector {
public:
    PhotoDetector(const std::string& model_path, const std::string& photos_path);
    ~PhotoDetector();
    PhotoDetector(const PhotoDetector&) = delete;
    PhotoDetector& operator=(const PhotoDetector&) = delete;

    // Runs 100 photos and times each one from reading its bytes to its final boxes.
    DetectionRound run_round(int round);

private:
    void read_photo(int index);
    void prepare_pixels();
    std::vector<Detection> find_objects();

    std::unique_ptr<detector, decltype(&detector_close)> engine_;
    int photos_;
    std::vector<uint8_t> photo_;
    std::vector<float> pixels_, predictions_;
    std::vector<float> best_score_;
    std::vector<int> best_label_;
};
