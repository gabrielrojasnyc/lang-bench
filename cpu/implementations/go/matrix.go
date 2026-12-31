package langbench

import "fmt"

type Kernel string

const (
	Plain        Kernel = "plain"
	Vectorizable Kernel = "vectorizable"
)

func ParseKernel(name string) (Kernel, error) {
	switch kernel := Kernel(name); kernel {
	case Plain, Vectorizable:
		return kernel, nil
	}
	return "", fmt.Errorf("unknown kernel: %s", name)
}

// matrix is stored row by row for the plain kernel, column by column for the vectorizable one.
type matrix struct {
	weights    []float32
	rows, cols int
	kernel     Kernel
}

func newMatrix(rowMajor []float32, rows, cols int, kernel Kernel) matrix {
	if cols%4 != 0 {
		panic("matrix width must be a multiple of 4")
	}
	if kernel == Plain {
		return matrix{rowMajor, rows, cols, kernel}
	}
	columnMajor := make([]float32, len(rowMajor))
	for row := range rows {
		for col := range cols {
			columnMajor[col*rows+row] = rowMajor[row*cols+col]
		}
	}
	return matrix{columnMajor, rows, cols, kernel}
}

func (m *matrix) multiply(x, out []float32) {
	if m.kernel == Plain {
		m.multiplyByRows(x, out)
	} else {
		m.multiplyByColumns(x, out)
	}
}

func (m *matrix) multiplyByRows(x, out []float32) {
	x = x[:m.cols]
	for row := range m.rows {
		weights := m.weights[row*m.cols:][:len(x)]
		var sum float32
		for col, value := range x {
			sum += weights[col] * value
		}
		out[row] = sum
	}
}

func (m *matrix) multiplyByColumns(x, out []float32) {
	out = out[:m.rows]
	clear(out)
	for col := 0; col < m.cols; col += 4 {
		// Slicing to len(out) lets the compiler drop the bounds checks in the inner loop.
		a := m.weights[col*m.rows:][:len(out)]
		b := m.weights[(col+1)*m.rows:][:len(out)]
		c := m.weights[(col+2)*m.rows:][:len(out)]
		d := m.weights[(col+3)*m.rows:][:len(out)]
		xa, xb, xc, xd := x[col], x[col+1], x[col+2], x[col+3]
		for row := range out {
			out[row] = out[row] + a[row]*xa + b[row]*xb + c[row]*xc + d[row]*xd
		}
	}
}

func (m *matrix) copyRow(row int, out []float32) {
	for col := range out {
		if m.kernel == Plain {
			out[col] = m.weights[row*m.cols+col]
		} else {
			out[col] = m.weights[col*m.rows+row]
		}
	}
}
