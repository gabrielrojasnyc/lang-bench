package detection

import (
	"os"
	"testing"

	"langbenchgpu/trace"
)

var recorder *trace.Recorder[[]Object]

func TestMain(m *testing.M) {
	detector, err := Open(trace.RequiredEnv("LANG_BENCH_MODEL"), trace.RequiredEnv("LANG_BENCH_INPUT"))
	trace.Check(err)
	recorder = trace.WarmedUp(detector.RunRound)
	code := m.Run()
	recorder.Write()
	os.Exit(code)
}

// Run with a benchtime of 1x and a count of 10, so each result line is one round.
func BenchmarkRound(b *testing.B) {
	for range b.N {
		recorder.NextRound()
	}
}
