export type Kernel = 'plain' | 'vectorizable'

export function parseKernel(name: string): Kernel {
  if (name === 'plain' || name === 'vectorizable') return name
  throw new Error(`unknown kernel: ${name}`)
}

/**
 * Stored row by row for the plain kernel, column by column for the vectorizable one.
 *
 * Arithmetic is ordinary 64-bit JavaScript on 32-bit storage. Forcing 32-bit intermediates with
 * Math.fround made the plain loop 4.5 times slower in V8, and nobody writes it that way.
 */
export class Matrix {
  readonly #weights: Float32Array
  readonly #rows: number
  readonly #cols: number
  readonly #kernel: Kernel

  constructor(rowMajor: Float32Array, rows: number, cols: number, kernel: Kernel) {
    if (cols % 4 !== 0) throw new Error('matrix width must be a multiple of 4')
    this.#rows = rows
    this.#cols = cols
    this.#kernel = kernel
    this.#weights = kernel === 'plain' ? rowMajor : toColumnMajor(rowMajor, rows, cols)
  }

  /** Writes the product to `out` starting at `offset`. */
  multiply(x: Float32Array, out: Float32Array, offset = 0): void {
    if (this.#kernel === 'plain') multiplyByRows(this.#weights, this.#rows, this.#cols, x, out, offset)
    else multiplyByColumns(this.#weights, this.#rows, this.#cols, x, out, offset)
  }

  copyRow(row: number, out: Float32Array): void {
    for (let col = 0; col < this.#cols; col++) {
      out[col] = this.#kernel === 'plain' ? this.#weights[row * this.#cols + col] : this.#weights[col * this.#rows + row]
    }
  }
}

function toColumnMajor(rowMajor: Float32Array, rows: number, cols: number): Float32Array {
  const columnMajor = new Float32Array(rowMajor.length)
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) columnMajor[col * rows + row] = rowMajor[row * cols + col]
  }
  return columnMajor
}

function multiplyByRows(
  weights: Float32Array, rows: number, cols: number, x: Float32Array, out: Float32Array, offset: number,
): void {
  for (let row = 0; row < rows; row++) {
    const start = row * cols
    let sum = 0
    for (let col = 0; col < cols; col++) sum += weights[start + col] * x[col]
    out[offset + row] = sum
  }
}

function multiplyByColumns(
  weights: Float32Array, rows: number, cols: number, x: Float32Array, out: Float32Array, offset: number,
): void {
  out.fill(0, offset, offset + rows)
  for (let col = 0; col < cols; col += 4) {
    const a = col * rows, b = a + rows, c = b + rows, d = c + rows
    const xa = x[col], xb = x[col + 1], xc = x[col + 2], xd = x[col + 3]
    for (let row = 0; row < rows; row++) {
      out[offset + row] =
        out[offset + row] + weights[a + row] * xa + weights[b + row] * xb + weights[c + row] * xc + weights[d + row] * xd
    }
  }
}
