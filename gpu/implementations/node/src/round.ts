/** One entry per photo or token. */
export type Round = { started_at_ms: number; item_ns: number[]; engine_ns: number[]; output: unknown[] }

export const emptyRound = (): Round => ({ started_at_ms: Date.now(), item_ns: [], engine_ns: [], output: [] })

export const now = (): number => Number(process.hrtime.bigint())
