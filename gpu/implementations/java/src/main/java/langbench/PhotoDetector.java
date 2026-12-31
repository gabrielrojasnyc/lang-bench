package langbench;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/** Finds objects in photos stored as raw 640 x 640 x 3 bytes, one photo after another. */
final class PhotoDetector implements Workload {
    private static final int PHOTOS_PER_ROUND = 100;
    private static final int PLANE = 640 * 640;
    private static final int PHOTO_BYTES = PLANE * 3;
    private static final int BOXES = 8400;
    private static final int LABELS = 80;
    private static final float MIN_SCORE = 0.25f;
    private static final float MAX_OVERLAP = 0.7f;

    private record Detection(float left, float top, float right, float bottom, float score, int label) {
        float area() {
            return (right - left) * (bottom - top);
        }

        float overlap(Detection other) {
            float width = Math.min(right, other.right) - Math.max(left, other.left);
            float height = Math.min(bottom, other.bottom) - Math.max(top, other.top);
            if (width <= 0 || height <= 0) return 0;
            float shared = width * height;
            return shared / (area() + other.area() - shared);
        }

        @Override
        public String toString() {
            return "[" + left + "," + top + "," + right + "," + bottom + "," + score + "," + label + "]";
        }
    }

    private final Detector engine;
    private final FileChannel photos;
    private final byte[] photo = new byte[PHOTO_BYTES];
    private final MemorySegment pixels = Arena.global().allocate(ValueLayout.JAVA_FLOAT, PHOTO_BYTES);
    private final MemorySegment predictions = Arena.global().allocate(ValueLayout.JAVA_FLOAT, (4 + LABELS) * BOXES);
    private final float[] bestScore = new float[BOXES];
    private final int[] bestLabel = new int[BOXES];

    PhotoDetector(String modelPath, String photosPath) throws IOException {
        engine = new Detector(modelPath);
        photos = FileChannel.open(Path.of(photosPath));
    }

    /** Runs 100 photos and times each one from reading its bytes to its final boxes. */
    @Override
    public Round runRound(int round) throws IOException {
        Round result = new Round(PHOTOS_PER_ROUND);
        for (int i = 0; i < PHOTOS_PER_ROUND; i++) {
            long start = System.nanoTime();
            readPhoto(round * PHOTOS_PER_ROUND + i);
            preparePixels();
            result.engineNs()[i] = engine.run(pixels, predictions);
            result.output()[i] = findObjects();
            result.itemNs()[i] = System.nanoTime() - start;
        }
        return result;
    }

    private void readPhoto(int index) throws IOException {
        int read = photos.read(ByteBuffer.wrap(photo), (long) index * PHOTO_BYTES);
        if (read != PHOTO_BYTES) throw new IOException("cannot read photo " + index);
    }

    /** From interleaved bytes (red, green, blue, red, ...) to one plane per color, scaled to 0..1. */
    private void preparePixels() {
        for (int i = 0; i < PLANE; i++) {
            pixels.setAtIndex(ValueLayout.JAVA_FLOAT, i, (photo[3 * i] & 0xFF) / 255f);
            pixels.setAtIndex(ValueLayout.JAVA_FLOAT, PLANE + i, (photo[3 * i + 1] & 0xFF) / 255f);
            pixels.setAtIndex(ValueLayout.JAVA_FLOAT, 2 * PLANE + i, (photo[3 * i + 2] & 0xFF) / 255f);
        }
    }

    private List<Detection> findObjects() {
        Arrays.fill(bestScore, 0);
        Arrays.fill(bestLabel, 0);
        for (int label = 0; label < LABELS; label++) keepBest(label);

        List<Detection> candidates = new ArrayList<>();
        for (int box = 0; box < BOXES; box++) {
            if (bestScore[box] <= MIN_SCORE) continue;
            float centerX = prediction(0, box), centerY = prediction(1, box);
            float halfWidth = prediction(2, box) / 2, halfHeight = prediction(3, box) / 2;
            candidates.add(new Detection(centerX - halfWidth, centerY - halfHeight, centerX + halfWidth,
                    centerY + halfHeight, bestScore[box], bestLabel[box]));
        }
        return suppress(candidates);
    }

    private void keepBest(int label) {
        for (int box = 0; box < BOXES; box++) {
            float score = prediction(4 + label, box);
            if (score > bestScore[box]) {
                bestScore[box] = score;
                bestLabel[box] = label;
            }
        }
    }

    private float prediction(int row, int box) {
        return predictions.getAtIndex(ValueLayout.JAVA_FLOAT, (long) row * BOXES + box);
    }

    /** Keeps the best box for each object: highest score first, dropping boxes that mostly cover one already kept. */
    private static List<Detection> suppress(List<Detection> candidates) {
        candidates.sort(Comparator.comparingDouble(Detection::score).reversed());
        List<Detection> kept = new ArrayList<>();
        for (Detection candidate : candidates) {
            boolean duplicate = false;
            for (Detection other : kept) {
                if (other.label == candidate.label && other.overlap(candidate) > MAX_OVERLAP) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) kept.add(candidate);
        }
        return kept;
    }
}
