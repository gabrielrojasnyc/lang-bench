// Package generation continues prompts, always choosing the token with the highest score.
package generation

import (
	"os"
	"strconv"
	"strings"
	"time"

	"langbenchgpu/trace"
)

const (
	steps     = 256
	maxTokens = 512
)

type TextGenerator struct {
	engine  engine
	prompts [][]int32
	scores  []float32
}

func Open(modelPath, promptsPath string) (*TextGenerator, error) {
	engine, err := openEngine(modelPath, maxTokens)
	if err != nil {
		return nil, err
	}
	prompts, err := readPrompts(promptsPath)
	if err != nil {
		return nil, err
	}
	return &TextGenerator{engine: engine, prompts: prompts, scores: make([]float32, engine.vocabulary())}, nil
}

// RunRound generates 256 tokens for one prompt and times each token. The first includes reading the prompt.
func (g *TextGenerator) RunRound(round int) trace.Round[int32] {
	var result trace.Round[int32]
	var token int32
	for step := range steps {
		start := time.Now()
		var engineNs int64
		if step == 0 {
			engineNs = g.engine.prompt(g.prompts[round], g.scores)
		} else {
			engineNs = g.engine.next(token, g.scores)
		}
		token = highest(g.scores)
		result.ItemNs = append(result.ItemNs, time.Since(start).Nanoseconds())
		result.EngineNs = append(result.EngineNs, engineNs)
		result.Output = append(result.Output, token)
	}
	return result
}

func highest(scores []float32) int32 {
	best, bestScore := 0, scores[0]
	for i, score := range scores {
		// Written the other way around, Go avoids the branch and the loop takes four times as long.
		if score <= bestScore {
			continue
		}
		best, bestScore = i, score
	}
	return int32(best)
}

func readPrompts(path string) ([][]int32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var prompts [][]int32
	for line := range strings.Lines(string(data)) {
		var prompt []int32
		for _, word := range strings.Fields(line) {
			token, err := strconv.ParseInt(word, 10, 32)
			if err != nil {
				return nil, err
			}
			prompt = append(prompt, int32(token))
		}
		prompts = append(prompts, prompt)
	}
	return prompts, nil
}
