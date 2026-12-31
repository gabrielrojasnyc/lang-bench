import { readFileSync, writeFileSync } from 'node:fs'
import { Bench } from 'tinybench'
import { PhotoDetector } from './detection.ts'
import { TextGenerator } from './generation.ts'
import type { Round } from './round.ts'

const ROUNDS = 10
const WORKLOADS = { detection: PhotoDetector, generation: TextGenerator }

const Workload = WORKLOADS[requiredEnv('LANG_BENCH_WORKLOAD') as keyof typeof WORKLOADS]
const workload = new Workload(requiredEnv('LANG_BENCH_MODEL'), requiredEnv('LANG_BENCH_INPUT'))
const rounds: Round[] = []
const nextRound = () => void rounds.push(workload.runRound(rounds.length % ROUNDS))

const warmup = Number(requiredEnv('LANG_BENCH_WARMUP'))
for (let i = 0; i < warmup; i++) nextRound()

// A zero time budget makes Tinybench stop at exactly ROUNDS iterations.
const bench = new Bench({ time: 0, iterations: ROUNDS, warmup: false, retainSamples: true, throws: true })
bench.add('round', nextRound)
bench.runSync()

const peak_memory_kb = Number(/VmHWM:\s+(\d+)/.exec(readFileSync('/proc/self/status', 'utf8'))?.[1])
writeFileSync(requiredEnv('LANG_BENCH_TRACE'), JSON.stringify({ peak_memory_kb, rounds }))
const [task] = bench.tasks
if (!task.result || !('latency' in task.result)) throw new Error('Tinybench produced no result')
writeFileSync(requiredEnv('LANG_BENCH_TOOL_OUTPUT'), JSON.stringify({ samples_ms: task.result.latency.samples }))

function requiredEnv(name: string): string {
  const value = process.env[name]
  if (!value) throw new Error(`missing ${name}`)
  return value
}
