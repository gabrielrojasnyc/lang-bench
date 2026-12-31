package langbench

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"testing"
)

const (
	steps  = 256
	warmup = 10
)

var (
	model       *Model
	generations []Generation
)

func TestMain(m *testing.M) {
	kernel, err := ParseKernel(os.Getenv("LANG_BENCH_KERNEL"))
	check(err)
	model, err = Load(os.Getenv("LANG_BENCH_MODEL"), kernel)
	check(err)
	for range warmup {
		generations = append(generations, model.Generate(steps))
	}
	code := m.Run()
	writeTrace(os.Getenv("LANG_BENCH_TRACE"))
	os.Exit(code)
}

// Run with a benchtime of 1x and a count of 10, so each result line is one generation.
func BenchmarkGeneration(b *testing.B) {
	for range b.N {
		generations = append(generations, model.Generate(steps))
	}
}

func writeTrace(path string) {
	trace := struct {
		PeakMemoryKB int       `json:"peak_memory_kb"`
		Tokens       []int     `json:"tokens"`
		TokenNs      [][]int64 `json:"token_ns"`
	}{PeakMemoryKB: peakMemoryKB(), Tokens: generations[len(generations)-1].Tokens}
	for _, generation := range generations {
		trace.TokenNs = append(trace.TokenNs, generation.TokenNs)
	}
	data, err := json.Marshal(trace)
	check(err)
	check(os.WriteFile(path, data, 0o644))
}

func peakMemoryKB() int {
	status, err := os.ReadFile("/proc/self/status")
	check(err)
	_, rest, _ := strings.Cut(string(status), "VmHWM:")
	kb, err := strconv.Atoi(strings.Fields(rest)[0])
	check(err)
	return kb
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
