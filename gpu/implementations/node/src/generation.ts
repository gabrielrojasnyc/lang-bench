import { readFileSync } from 'node:fs'
import { Generator } from './engines.ts'
import { emptyRound, now, type Round } from './round.ts'

const STEPS = 256
const MAX_TOKENS = 512

/** Continues prompts, always choosing the token with the highest score. */
export class TextGenerator {
  readonly #engine: Generator
  readonly #prompts: Int32Array[]
  readonly #scores: Float32Array

  constructor(modelPath: string, promptsPath: string) {
    this.#engine = new Generator(modelPath, MAX_TOKENS)
    const lines = readFileSync(promptsPath, 'utf8').trimEnd().split('\n')
    this.#prompts = lines.map((line) => Int32Array.from(line.split(' '), Number))
    this.#scores = new Float32Array(this.#engine.vocabulary)
  }

  /** Generates 256 tokens for one prompt and times each token. The first includes reading the prompt. */
  runRound(round: number): Round {
    const result = emptyRound()
    this.#generateToken(this.#prompts[round], result)
    while (result.output.length < STEPS) this.#generateToken(result.output.at(-1) as number, result)
    return result
  }

  // The search loop is written out here on purpose. As a separate function, V8's mid-level compiler copies it in
  // about six times slower and never revisits it.
  #generateToken(input: Int32Array | number, result: Round): void {
    const start = now()
    const scores = this.#scores
    const engineNs = typeof input === 'number' ? this.#engine.next(input, scores) : this.#engine.prompt(input, scores)
    let token = 0
    let best = scores[0]
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > best) {
        token = i
        best = scores[i]
      }
    }
    result.item_ns.push(now() - start)
    result.engine_ns.push(engineNs)
    result.output.push(token)
  }
}
