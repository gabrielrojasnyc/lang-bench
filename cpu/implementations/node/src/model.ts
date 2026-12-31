import { Matrix, type Kernel } from './matrix.ts'
import { WeightReader } from './weights.ts'

const BOS_TOKEN = 1
const NORM_EPSILON = 1e-5

interface Layer {
  query: Matrix
  key: Matrix
  value: Matrix
  output: Matrix
  gate: Matrix
  down: Matrix
  up: Matrix
  attentionNorm: Float32Array
  feedForwardNorm: Float32Array
  keyCache: Float32Array
  valueCache: Float32Array
}

export interface Generation {
  tokens: number[]
  tokenNs: number[]
}

/** A Llama-style model on one thread with nothing but the standard library. */
export class Model {
  readonly #heads: number
  readonly #headsPerKv: number
  readonly #headSize: number
  readonly #kvDim: number

  readonly #embedding: Matrix
  readonly #classifier: Matrix
  readonly #layers: Layer[]
  readonly #finalNorm: Float32Array
  readonly #cos: Float32Array
  readonly #sin: Float32Array

  // Working memory, allocated once and reused for every token.
  readonly #x: Float32Array
  readonly #normed: Float32Array
  readonly #attended: Float32Array
  readonly #projected: Float32Array
  readonly #query: Float32Array
  readonly #scores: Float32Array
  readonly #hidden: Float32Array
  readonly #hiddenUp: Float32Array
  readonly #logits: Float32Array

  constructor(path: string, kernel: Kernel) {
    const file = new WeightReader(path, kernel)
    const [dim, hiddenDim, layerCount, heads, kvHeads, signedVocab, context] = file.integers(7)
    const vocab = Math.abs(signedVocab)
    this.#heads = heads
    this.#headsPerKv = heads / kvHeads
    this.#headSize = dim / heads
    this.#kvDim = this.#headSize * kvHeads
    const kvDim = this.#kvDim

    this.#embedding = file.matrix(vocab, dim)
    const attentionNorms = file.vectors(layerCount, dim)
    const queries = file.matrices(layerCount, dim, dim)
    const keys = file.matrices(layerCount, kvDim, dim)
    const values = file.matrices(layerCount, kvDim, dim)
    const outputs = file.matrices(layerCount, dim, dim)
    const feedForwardNorms = file.vectors(layerCount, dim)
    const gates = file.matrices(layerCount, hiddenDim, dim)
    const downs = file.matrices(layerCount, dim, hiddenDim)
    const ups = file.matrices(layerCount, hiddenDim, dim)
    this.#finalNorm = file.floats(dim)
    file.floats(context * this.#headSize) // unused precomputed rotations
    this.#classifier = signedVocab > 0 ? this.#embedding : file.matrix(vocab, dim)
    file.close()

    this.#layers = queries.map((query, i) => ({
      query,
      key: keys[i],
      value: values[i],
      output: outputs[i],
      gate: gates[i],
      down: downs[i],
      up: ups[i],
      attentionNorm: attentionNorms[i],
      feedForwardNorm: feedForwardNorms[i],
      keyCache: new Float32Array(context * kvDim),
      valueCache: new Float32Array(context * kvDim),
    }))

    const pairs = this.#headSize / 2
    this.#cos = new Float32Array(context * pairs)
    this.#sin = new Float32Array(context * pairs)
    for (let position = 0; position < context; position++) {
      for (let pair = 0; pair < pairs; pair++) {
        const angle = position / 10000 ** ((2 * pair) / this.#headSize)
        this.#cos[position * pairs + pair] = Math.cos(angle)
        this.#sin[position * pairs + pair] = Math.sin(angle)
      }
    }

    this.#x = new Float32Array(dim)
    this.#normed = new Float32Array(dim)
    this.#attended = new Float32Array(dim)
    this.#projected = new Float32Array(dim)
    this.#query = new Float32Array(dim)
    this.#scores = new Float32Array(context)
    this.#hidden = new Float32Array(hiddenDim)
    this.#hiddenUp = new Float32Array(hiddenDim)
    this.#logits = new Float32Array(vocab)
  }

  /** Greedy decoding from the BOS token. */
  generate(steps: number): Generation {
    const generation: Generation = { tokens: [], tokenNs: [] }
    let token = BOS_TOKEN
    for (let position = 0; position < steps; position++) {
      const start = process.hrtime.bigint()
      this.#forward(token, position)
      token = mostLikely(this.#logits)
      generation.tokenNs.push(Number(process.hrtime.bigint() - start))
      generation.tokens.push(token)
    }
    return generation
  }

  get logits(): Float32Array {
    return this.#logits
  }

  #forward(token: number, position: number): void {
    this.#embedding.copyRow(token, this.#x)
    for (const layer of this.#layers) {
      rmsNorm(this.#normed, this.#x, layer.attentionNorm)
      this.#attend(layer, position)
      addScaled(this.#x, 0, this.#projected, 0, this.#x.length, 1)

      rmsNorm(this.#normed, this.#x, layer.feedForwardNorm)
      this.#feedForward(layer)
      addScaled(this.#x, 0, this.#projected, 0, this.#x.length, 1)
    }
    rmsNorm(this.#normed, this.#x, this.#finalNorm)
    this.#classifier.multiply(this.#normed, this.#logits)
  }

  #attend(layer: Layer, position: number): void {
    const headSize = this.#headSize
    const kvDim = this.#kvDim
    const scores = this.#scores
    const current = position * kvDim

    layer.query.multiply(this.#normed, this.#query)
    layer.key.multiply(this.#normed, layer.keyCache, current)
    layer.value.multiply(this.#normed, layer.valueCache, current)
    this.#rotate(this.#query, 0, this.#query.length, position)
    this.#rotate(layer.keyCache, current, kvDim, position)

    this.#attended.fill(0)
    const scale = Math.sqrt(headSize)
    for (let head = 0; head < this.#heads; head++) {
      const start = head * headSize
      const kvStart = Math.floor(head / this.#headsPerKv) * headSize
      for (let past = 0; past <= position; past++) {
        scores[past] = dot(this.#query, start, layer.keyCache, past * kvDim + kvStart, headSize) / scale
      }
      softmax(scores, position + 1)
      for (let past = 0; past <= position; past++) {
        addScaled(this.#attended, start, layer.valueCache, past * kvDim + kvStart, headSize, scores[past])
      }
    }
    layer.output.multiply(this.#attended, this.#projected)
  }

  #feedForward(layer: Layer): void {
    const hidden = this.#hidden
    const hiddenUp = this.#hiddenUp
    layer.gate.multiply(this.#normed, hidden)
    layer.up.multiply(this.#normed, hiddenUp)
    for (let i = 0; i < hidden.length; i++) {
      hidden[i] = hidden[i] * (1 / (1 + Math.exp(-hidden[i]))) * hiddenUp[i]
    }
    layer.down.multiply(hidden, this.#projected)
  }

  #rotate(heads: Float32Array, offset: number, length: number, position: number): void {
    const pairs = this.#headSize / 2
    for (let i = 0; i < length / 2; i++) {
      const cos = this.#cos[position * pairs + (i % pairs)]
      const sin = this.#sin[position * pairs + (i % pairs)]
      const even = heads[offset + 2 * i]
      const odd = heads[offset + 2 * i + 1]
      heads[offset + 2 * i] = even * cos - odd * sin
      heads[offset + 2 * i + 1] = even * sin + odd * cos
    }
  }
}

function dot(a: Float32Array, aStart: number, b: Float32Array, bStart: number, length: number): number {
  let sum = 0
  for (let i = 0; i < length; i++) sum += a[aStart + i] * b[bStart + i]
  return sum
}

function addScaled(
  out: Float32Array, outStart: number, values: Float32Array, start: number, length: number, scale: number,
): void {
  for (let i = 0; i < length; i++) out[outStart + i] += scale * values[start + i]
}

function rmsNorm(out: Float32Array, x: Float32Array, weight: Float32Array): void {
  const scale = 1 / Math.sqrt(dot(x, 0, x, 0, x.length) / x.length + NORM_EPSILON)
  for (let i = 0; i < out.length; i++) out[i] = weight[i] * scale * x[i]
}

function softmax(values: Float32Array, length: number): void {
  let max = -Infinity
  for (let i = 0; i < length; i++) max = Math.max(max, values[i])
  let sum = 0
  for (let i = 0; i < length; i++) {
    values[i] = Math.exp(values[i] - max)
    sum += values[i]
  }
  for (let i = 0; i < length; i++) values[i] /= sum
}

function mostLikely(logits: Float32Array): number {
  let best = 0
  for (let token = 1; token < logits.length; token++) if (logits[token] > logits[best]) best = token
  return best
}
