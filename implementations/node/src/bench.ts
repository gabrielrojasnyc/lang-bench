import { readFileSync, writeFileSync } from 'node:fs'
import { Bench } from 'tinybench'
import { parseKernel } from './matrix.ts'
import { Model, type Generation } from './model.ts'

const STEPS = 256
const WARMUP = 10
const TIMED = 10

const model = new Model(requiredEnv('LANG_BENCH_MODEL'), parseKernel(requiredEnv('LANG_BENCH_KERNEL')))
const generations: Generation[] = []
for (let i = 0; i < WARMUP; i++) generations.push(model.generate(STEPS))

// A zero time budget makes Tinybench stop at exactly TIMED iterations.
const bench = new Bench({ time: 0, iterations: TIMED, warmup: false, retainSamples: true, throws: true })
bench.add('generation', () => {
  generations.push(model.generate(STEPS))
})
bench.runSync()

writeTrace(requiredEnv('LANG_BENCH_TRACE'))
const [task] = bench.tasks
if (!task.result || !('latency' in task.result)) throw new Error('Tinybench produced no result')
writeFileSync(requiredEnv('LANG_BENCH_TOOL_OUTPUT'), JSON.stringify({ samples_ms: task.result.latency.samples }))

function writeTrace(path: string): void {
  const peak_memory_kb = Number(/VmHWM:\s+(\d+)/.exec(readFileSync('/proc/self/status', 'utf8'))?.[1])
  const trace = { peak_memory_kb, tokens: generations.at(-1)?.tokens, token_ns: generations.map((g) => g.tokenNs) }
  writeFileSync(path, JSON.stringify(trace))
}

function requiredEnv(name: string): string {
  const value = process.env[name]
  if (!value) throw new Error(`missing ${name}`)
  return value
}
