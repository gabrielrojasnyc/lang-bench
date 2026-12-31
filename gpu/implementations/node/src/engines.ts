// Typed wrappers around the two C bridges. Typed arrays are passed as pointers, without copying.
import { fileURLToPath } from 'node:url'
import koffi from 'koffi'

type Handle = unknown

const load = (name: string) => koffi.load(fileURLToPath(new URL(`../../../bridge/build/lib${name}.so`, import.meta.url)))

export class Detector {
  readonly #run: (handle: Handle, pixels: Float32Array, predictions: Float32Array) => number
  readonly #error: () => string
  readonly #handle: Handle

  constructor(modelPath: string) {
    const library = load('detector')
    koffi.opaque('detector')
    this.#run = library.func('int64_t detector_run(detector *self, const float *pixels, _Out_ float *predictions)')
    this.#error = library.func('const char *detector_error()')
    this.#handle = library.func('detector *detector_open(const char *model_path)')(modelPath)
    if (!this.#handle) throw new Error(this.#error())
  }

  /** Returns the nanoseconds spent inside the engine. */
  run(pixels: Float32Array, predictions: Float32Array): number {
    const engineNs = this.#run(this.#handle, pixels, predictions)
    if (engineNs < 0) throw new Error(this.#error())
    return engineNs
  }
}

export class Generator {
  readonly vocabulary: number
  readonly #prompt: (handle: Handle, tokens: Int32Array, count: number, scores: Float32Array) => number
  readonly #next: (handle: Handle, token: number, scores: Float32Array) => number
  readonly #error: () => string
  readonly #handle: Handle

  constructor(modelPath: string, maxTokens: number) {
    const library = load('generator')
    koffi.opaque('generator')
    this.#prompt = library.func(
      'int64_t generator_prompt(generator *self, const int32_t *tokens, int32_t count, _Out_ float *scores)',
    )
    this.#next = library.func('int64_t generator_next(generator *self, int32_t token, _Out_ float *scores)')
    this.#error = library.func('const char *generator_error()')
    this.#handle = library.func('generator *generator_open(const char *model_path, int32_t max_tokens)')(modelPath, maxTokens)
    if (!this.#handle) throw new Error(this.#error())
    this.vocabulary = library.func('int32_t generator_vocabulary(const generator *self)')(this.#handle)
  }

  /** Returns the nanoseconds spent inside the engine. */
  prompt(tokens: Int32Array, scores: Float32Array): number {
    return this.#checked(this.#prompt(this.#handle, tokens, tokens.length, scores))
  }

  /** Returns the nanoseconds spent inside the engine. */
  next(token: number, scores: Float32Array): number {
    return this.#checked(this.#next(this.#handle, token, scores))
  }

  #checked(engineNs: number): number {
    if (engineNs < 0) throw new Error(this.#error())
    return engineNs
  }
}
