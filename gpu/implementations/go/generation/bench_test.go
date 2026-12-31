package generation

import (
	"os"
	"testing"

	"langbenchgpu/trace"
)

var recorder *trace.Recorder[int32]

func TestMain(m *testing.M) {
	generator, err := Open(trace.RequiredEnv("LANG_BENCH_MODEL"), trace.RequiredEnv("LANG_BENCH_INPUT"))
	trace.Check(err)
	recorder = trace.WarmedUp(generator.RunRound)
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
