package langbench;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;

/** Reads the model file front to back through one small buffer. */
final class WeightReader implements AutoCloseable {
    private final FileChannel file;
    private final Kernel kernel;
    private final ByteBuffer buffer = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN).limit(0);

    WeightReader(Path path, Kernel kernel) throws IOException {
        this.file = FileChannel.open(path);
        this.kernel = kernel;
    }

    int integer() throws IOException {
        refillIfEmpty();
        return buffer.getInt();
    }

    float[] floats(int count) throws IOException {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            refillIfEmpty();
            values[i] = buffer.getFloat();
        }
        return values;
    }

    float[][] vectors(int count, int length) throws IOException {
        float[][] vectors = new float[count][];
        for (int i = 0; i < count; i++) vectors[i] = floats(length);
        return vectors;
    }

    Matrix matrix(int rows, int cols) throws IOException {
        return new Matrix(floats(rows * cols), rows, cols, kernel);
    }

    Matrix[] matrices(int count, int rows, int cols) throws IOException {
        Matrix[] matrices = new Matrix[count];
        for (int i = 0; i < count; i++) matrices[i] = matrix(rows, cols);
        return matrices;
    }

    private void refillIfEmpty() throws IOException {
        if (buffer.remaining() >= Float.BYTES) return;
        buffer.compact();
        while (buffer.position() < Float.BYTES)
            if (file.read(buffer) < 0) throw new EOFException("model file is truncated");
        buffer.flip();
    }

    @Override
    public void close() throws IOException {
        file.close();
    }
}
