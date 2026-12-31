package langbench;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;

/** A Llama-style model on one thread with nothing but the standard library. */
public final class Model {
    private static final int BOS_TOKEN = 1;
    private static final float NORM_EPSILON = 1e-5f;

    private record Layer(
            Matrix query, Matrix key, Matrix value, Matrix output,
            Matrix gate, Matrix down, Matrix up,
            float[] attentionNorm, float[] feedForwardNorm,
            float[][] keyCache, float[][] valueCache) {} // one row per past token

    private final int heads;
    private final int headsPerKv;
    private final int headSize;

    private final Matrix embedding;
    private final Matrix classifier;
    private final Layer[] layers;
    private final float[] finalNorm;
    private final float[] ropeCos;
    private final float[] ropeSin;

    // Working memory, allocated once and reused for every token.
    private final float[] x, normed, attended, projected, query, scores, hidden, hiddenUp, logits;

    public static Model load(Path path, Kernel kernel) throws IOException {
        try (WeightReader file = new WeightReader(path, kernel)) {
            return new Model(file);
        }
    }

    private Model(WeightReader file) throws IOException {
        int dim = file.integer();
        int hiddenDim = file.integer();
        int layerCount = file.integer();
        heads = file.integer();
        int kvHeads = file.integer();
        int signedVocab = file.integer();
        int vocab = Math.abs(signedVocab);
        int context = file.integer();
        headsPerKv = heads / kvHeads;
        headSize = dim / heads;
        int kvDim = headSize * kvHeads;

        embedding = file.matrix(vocab, dim);
        float[][] attentionNorms = file.vectors(layerCount, dim);
        Matrix[] queries = file.matrices(layerCount, dim, dim);
        Matrix[] keys = file.matrices(layerCount, kvDim, dim);
        Matrix[] values = file.matrices(layerCount, kvDim, dim);
        Matrix[] outputs = file.matrices(layerCount, dim, dim);
        float[][] feedForwardNorms = file.vectors(layerCount, dim);
        Matrix[] gates = file.matrices(layerCount, hiddenDim, dim);
        Matrix[] downs = file.matrices(layerCount, dim, hiddenDim);
        Matrix[] ups = file.matrices(layerCount, hiddenDim, dim);
        finalNorm = file.floats(dim);
        file.floats(context * headSize); // unused precomputed rotations
        classifier = signedVocab > 0 ? embedding : file.matrix(vocab, dim);

        layers = new Layer[layerCount];
        for (int i = 0; i < layerCount; i++)
            layers[i] = new Layer(queries[i], keys[i], values[i], outputs[i], gates[i], downs[i], ups[i],
                    attentionNorms[i], feedForwardNorms[i], new float[context][kvDim], new float[context][kvDim]);

        int pairs = headSize / 2;
        ropeCos = new float[context * pairs];
        ropeSin = new float[context * pairs];
        for (int position = 0; position < context; position++)
            for (int pair = 0; pair < pairs; pair++) {
                double angle = position / Math.pow(10000, 2.0 * pair / headSize);
                ropeCos[position * pairs + pair] = (float) Math.cos(angle);
                ropeSin[position * pairs + pair] = (float) Math.sin(angle);
            }

        x = new float[dim];
        normed = new float[dim];
        attended = new float[dim];
        projected = new float[dim];
        query = new float[dim];
        scores = new float[context];
        hidden = new float[hiddenDim];
        hiddenUp = new float[hiddenDim];
        logits = new float[vocab];
    }

    /** Greedy decoding from the BOS token. */
    public Generation generate(int steps) {
        Generation generation = new Generation(new int[steps], new long[steps]);
        int token = BOS_TOKEN;
        for (int position = 0; position < steps; position++) {
            long start = System.nanoTime();
            forward(token, position);
            token = mostLikely(logits);
            generation.tokenNs()[position] = System.nanoTime() - start;
            generation.tokens()[position] = token;
        }
        return generation;
    }

    public float[] logits() {
        return logits;
    }

    private void forward(int token, int position) {
        embedding.copyRow(token, x);
        for (Layer layer : layers) {
            rmsNorm(normed, x, layer.attentionNorm);
            attend(layer, position);
            addScaled(x, 0, projected, 0, x.length, 1);

            rmsNorm(normed, x, layer.feedForwardNorm);
            feedForward(layer);
            addScaled(x, 0, projected, 0, x.length, 1);
        }
        rmsNorm(normed, x, finalNorm);
        classifier.multiply(normed, logits);
    }

    private void attend(Layer layer, int position) {
        layer.query.multiply(normed, query);
        layer.key.multiply(normed, layer.keyCache[position]);
        layer.value.multiply(normed, layer.valueCache[position]);
        rotate(query, position);
        rotate(layer.keyCache[position], position);

        Arrays.fill(attended, 0);
        float scale = (float) Math.sqrt(headSize);
        for (int head = 0; head < heads; head++) {
            int start = head * headSize;
            int kvStart = head / headsPerKv * headSize;
            for (int past = 0; past <= position; past++)
                scores[past] = dot(query, start, layer.keyCache[past], kvStart, headSize) / scale;
            softmax(scores, position + 1);
            for (int past = 0; past <= position; past++)
                addScaled(attended, start, layer.valueCache[past], kvStart, headSize, scores[past]);
        }
        layer.output.multiply(attended, projected);
    }

    private void feedForward(Layer layer) {
        layer.gate.multiply(normed, hidden);
        layer.up.multiply(normed, hiddenUp);
        for (int i = 0; i < hidden.length; i++)
            hidden[i] = hidden[i] * (1 / (1 + (float) Math.exp(-hidden[i]))) * hiddenUp[i];
        layer.down.multiply(hidden, projected);
    }

    private void rotate(float[] heads, int position) {
        int pairs = headSize / 2;
        for (int i = 0; i < heads.length / 2; i++) {
            float cos = ropeCos[position * pairs + i % pairs];
            float sin = ropeSin[position * pairs + i % pairs];
            float even = heads[2 * i];
            float odd = heads[2 * i + 1];
            heads[2 * i] = even * cos - odd * sin;
            heads[2 * i + 1] = even * sin + odd * cos;
        }
    }

    private static float dot(float[] a, int aStart, float[] b, int bStart, int length) {
        float sum = 0;
        for (int i = 0; i < length; i++) sum += a[aStart + i] * b[bStart + i];
        return sum;
    }

    private static void addScaled(float[] out, int outStart, float[] values, int start, int length, float scale) {
        for (int i = 0; i < length; i++) out[outStart + i] += scale * values[start + i];
    }

    private static void rmsNorm(float[] out, float[] x, float[] weight) {
        float scale = 1 / (float) Math.sqrt(dot(x, 0, x, 0, x.length) / x.length + NORM_EPSILON);
        for (int i = 0; i < out.length; i++) out[i] = weight[i] * (scale * x[i]);
    }

    private static void softmax(float[] values, int length) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < length; i++) max = Math.max(max, values[i]);
        float sum = 0;
        for (int i = 0; i < length; i++) {
            values[i] = (float) Math.exp(values[i] - max);
            sum += values[i];
        }
        for (int i = 0; i < length; i++) values[i] /= sum;
    }

    private static int mostLikely(float[] logits) {
        int best = 0;
        for (int token = 1; token < logits.length; token++) if (logits[token] > logits[best]) best = token;
        return best;
    }
}
