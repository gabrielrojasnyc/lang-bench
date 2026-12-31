import os
import time

import numpy as np

from engines import Detector
from rounds import Round

PHOTOS_PER_ROUND = 100
SIZE = 640
PHOTO_BYTES = SIZE * SIZE * 3
BOXES = 8400
LABELS = 80
MIN_SCORE = 0.25
MAX_OVERLAP = 0.7


class PhotoDetector:
    """Finds objects in photos stored as raw 640 x 640 x 3 bytes, one photo after another."""

    def __init__(self, model_path: str, photos_path: str):
        self._engine = Detector(model_path)
        self._photos = os.open(photos_path, os.O_RDONLY)
        self._photo = np.empty((SIZE, SIZE, 3), np.uint8)
        self._pixels = np.empty((3, SIZE, SIZE), np.float32)
        self._predictions = np.empty((4 + LABELS, BOXES), np.float32)

    def run_round(self, round_index: int) -> Round:
        """Runs 100 photos and times each one from reading its bytes to its final boxes."""
        result = Round()
        for i in range(PHOTOS_PER_ROUND):
            start = time.perf_counter_ns()
            self._read_photo(round_index * PHOTOS_PER_ROUND + i)
            self._prepare_pixels()
            engine_ns = self._engine.run(self._pixels, self._predictions)
            objects = self._find_objects()
            result.item_ns.append(time.perf_counter_ns() - start)
            result.engine_ns.append(engine_ns)
            result.output.append(objects.tolist())
        return result

    def _read_photo(self, index: int) -> None:
        if os.preadv(self._photos, [self._photo], index * PHOTO_BYTES) != PHOTO_BYTES:
            raise OSError(f"cannot read photo {index}")

    def _prepare_pixels(self) -> None:
        """From interleaved bytes (red, green, blue, red, ...) to one plane per color, scaled to 0..1."""
        np.divide(self._photo.transpose(2, 0, 1), np.float32(255), out=self._pixels)

    def _find_objects(self) -> np.ndarray:
        """Returns one row per object: left, top, right, bottom, score, label."""
        scores = self._predictions[4:]
        best_score = scores.max(axis=0)
        likely = np.flatnonzero(best_score > MIN_SCORE)
        labels = scores[:, likely].argmax(axis=0)
        center, size = self._predictions[0:2, likely], self._predictions[2:4, likely]
        corners = np.concatenate((center - size / 2, center + size / 2))
        return suppress(np.vstack((corners, best_score[likely], labels)).astype(np.float32).T)


def suppress(candidates: np.ndarray) -> np.ndarray:
    """Keeps the best box for each object: highest score first, dropping boxes that mostly cover one already kept."""
    remaining = candidates[np.argsort(-candidates[:, 4], kind="stable")]
    kept = []
    while len(remaining):
        best, remaining = remaining[0], remaining[1:]
        kept.append(best)
        duplicate = (remaining[:, 5] == best[5]) & (overlap(best, remaining) > MAX_OVERLAP)
        remaining = remaining[~duplicate]
    return np.array(kept, np.float32).reshape(-1, 6)


def overlap(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    sides = np.minimum(box[2:4], others[:, 2:4]) - np.maximum(box[0:2], others[:, 0:2])
    shared = sides.clip(min=0).prod(axis=1)
    areas = (others[:, 2:4] - others[:, 0:2]).prod(axis=1)
    return shared / ((box[2:4] - box[0:2]).prod() + areas - shared)
