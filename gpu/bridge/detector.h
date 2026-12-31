// YOLOv8 on the GPU through ONNX Runtime. Every language calls exactly these functions.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct detector detector;

// Returns NULL on failure.
detector* detector_open(const char* model_path);

// pixels: 3 x 640 x 640 floats from 0 to 1, one full color plane after another.
// predictions: receives 84 x 8400 floats. Rows 0 to 3 are center x, center y, width, height. Rows 4 to 83 are class scores.
// Returns the nanoseconds spent inside the engine, or -1 on failure.
int64_t detector_run(detector* self, const float* pixels, float* predictions);

void detector_close(detector* self);

// Describes the last failure.
const char* detector_error(void);

#ifdef __cplusplus
}
#endif
