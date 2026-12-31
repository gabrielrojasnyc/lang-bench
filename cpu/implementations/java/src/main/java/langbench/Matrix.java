package langbench;

import java.util.Arrays;

/**
 * One flat array of rows for the plain kernel, one array per column for the vectorizable one.
 *
 * Separate column arrays matter: C2 cannot vectorize the loop when all four columns are read from the
 * same flat array at different offsets.
 */
final class Matrix {
    private final int rows;
    private final int cols;
    private final float[] byRow;
    private final float[][] byColumn;

    Matrix(float[] rowMajor, int rows, int cols, Kernel kernel) {
        if (cols % 4 != 0) throw new IllegalArgumentException("matrix width must be a multiple of 4");
        this.rows = rows;
        this.cols = cols;
        this.byRow = kernel == Kernel.PLAIN ? rowMajor : null;
        this.byColumn = kernel == Kernel.VECTORIZABLE ? toColumns(rowMajor, rows, cols) : null;
    }

    private static float[][] toColumns(float[] rowMajor, int rows, int cols) {
        float[][] columns = new float[cols][rows];
        for (int row = 0; row < rows; row++)
            for (int col = 0; col < cols; col++) columns[col][row] = rowMajor[row * cols + col];
        return columns;
    }

    void multiply(float[] x, float[] out) {
        if (byRow != null) multiplyByRows(x, out);
        else multiplyByColumns(x, out);
    }

    private void multiplyByRows(float[] x, float[] out) {
        for (int row = 0; row < rows; row++) {
            int start = row * cols;
            float sum = 0;
            for (int col = 0; col < cols; col++) sum += byRow[start + col] * x[col];
            out[row] = sum;
        }
    }

    private void multiplyByColumns(float[] x, float[] out) {
        Arrays.fill(out, 0);
        for (int col = 0; col < cols; col += 4) {
            float[] a = byColumn[col], b = byColumn[col + 1], c = byColumn[col + 2], d = byColumn[col + 3];
            float xa = x[col], xb = x[col + 1], xc = x[col + 2], xd = x[col + 3];
            for (int row = 0; row < rows; row++)
                out[row] = out[row] + a[row] * xa + b[row] * xb + c[row] * xc + d[row] * xd;
        }
    }

    void copyRow(int row, float[] out) {
        for (int col = 0; col < cols; col++) out[col] = byRow != null ? byRow[row * cols + col] : byColumn[col][row];
    }
}
