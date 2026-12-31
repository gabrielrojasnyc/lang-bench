import { closeSync, openSync, readSync } from 'node:fs'
import { Matrix, type Kernel } from './matrix.ts'

/** Reads the model file front to back, straight into typed arrays. Assumes a little-endian machine. */
export class WeightReader {
  readonly #file: number
  readonly #kernel: Kernel

  constructor(path: string, kernel: Kernel) {
    this.#file = openSync(path, 'r')
    this.#kernel = kernel
  }

  integers(count: number): Int32Array {
    return this.#fill(new Int32Array(count))
  }

  floats(count: number): Float32Array {
    return this.#fill(new Float32Array(count))
  }

  vectors(count: number, length: number): Float32Array[] {
    return Array.from({ length: count }, () => this.floats(length))
  }

  matrix(rows: number, cols: number): Matrix {
    return new Matrix(this.floats(rows * cols), rows, cols, this.#kernel)
  }

  matrices(count: number, rows: number, cols: number): Matrix[] {
    return Array.from({ length: count }, () => this.matrix(rows, cols))
  }

  close(): void {
    closeSync(this.#file)
  }

  #fill<T extends Int32Array | Float32Array>(values: T): T {
    const bytes = new Uint8Array(values.buffer)
    let filled = 0
    while (filled < bytes.length) {
      const read = readSync(this.#file, bytes, filled, bytes.length - filled, null)
      if (read === 0) throw new Error('model file is truncated')
      filled += read
    }
    return values
  }
}
