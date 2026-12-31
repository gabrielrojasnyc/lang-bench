// Package trace is shared by both benchmarks: warmup, and a record of what happened.
package trace

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"time"
)

const rounds = 10

// Round holds one entry per photo or token.
type Round[T any] struct {
	StartedAtMs int64   `json:"started_at_ms"`
	ItemNs      []int64 `json:"item_ns"`
	EngineNs    []int64 `json:"engine_ns"`
	Output      []T     `json:"output"`
}

// Recorder runs rounds one after another and remembers all of them.
type Recorder[T any] struct {
	run    func(round int) Round[T]
	rounds []Round[T]
}

func WarmedUp[T any](run func(round int) Round[T]) *Recorder[T] {
	recorder := &Recorder[T]{run: run}
	warmup, err := strconv.Atoi(RequiredEnv("LANG_BENCH_WARMUP"))
	Check(err)
	for range warmup {
		recorder.NextRound()
	}
	return recorder
}

func (r *Recorder[T]) NextRound() {
	startedAtMs := time.Now().UnixMilli()
	round := r.run(len(r.rounds) % rounds)
	round.StartedAtMs = startedAtMs
	r.rounds = append(r.rounds, round)
}

func (r *Recorder[T]) Write() {
	data, err := json.Marshal(struct {
		PeakMemoryKB int        `json:"peak_memory_kb"`
		Rounds       []Round[T] `json:"rounds"`
	}{peakMemoryKB(), r.rounds})
	Check(err)
	Check(os.WriteFile(RequiredEnv("LANG_BENCH_TRACE"), data, 0o644))
}

func RequiredEnv(name string) string {
	value := os.Getenv(name)
	if value == "" {
		panic("missing " + name)
	}
	return value
}

func Check(err error) {
	if err != nil {
		panic(err)
	}
}

func peakMemoryKB() int {
	status, err := os.ReadFile("/proc/self/status")
	Check(err)
	_, rest, _ := strings.Cut(string(status), "VmHWM:")
	kb, err := strconv.Atoi(strings.Fields(rest)[0])
	Check(err)
	return kb
}
