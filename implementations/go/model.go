// Package langbench runs a Llama-style model on one goroutine with nothing but the standard library.
package langbench

import (
	"math"
	"time"
)

const (
	bosToken    = 1
	normEpsilon = 1e-5
)

type config struct {
	dim, hiddenDim, layers, heads, kvHeads, vocab, context int
}

func (c config) headSize() int { return c.dim / c.heads }
func (c config) kvDim() int    { return c.headSize() * c.kvHeads }

type layer struct {
	query, key, value, output      matrix
	gate, down, up                 matrix
	attentionNorm, feedForwardNorm []float32
	keyCache, valueCache           []float32
}

type Model struct {
	config     config
	embedding  matrix
	classifier matrix
	layers     []layer
	finalNorm  []float32
	cos, sin   []float32

	// Working memory, allocated once and reused for every token.
	x, normed, attended, projected, query, scores []float32
	hidden, hiddenUp, logits                      []float32
}

type Generation struct {
	Tokens  []int
	TokenNs []int64
}

// Generate decodes greedily from the BOS token.
func (m *Model) Generate(steps int) Generation {
	generation := Generation{make([]int, 0, steps), make([]int64, 0, steps)}
	token := bosToken
	for position := range steps {
		start := time.Now()
		m.forward(token, position)
		token = mostLikely(m.logits)
		generation.TokenNs = append(generation.TokenNs, time.Since(start).Nanoseconds())
		generation.Tokens = append(generation.Tokens, token)
	}
	return generation
}

func (m *Model) Logits() []float32 { return m.logits }

func (m *Model) forward(token, position int) {
	m.embedding.copyRow(token, m.x)
	for i := range m.layers {
		layer := &m.layers[i]
		rmsNorm(m.normed, m.x, layer.attentionNorm)
		m.attend(layer, position)
		addScaled(m.x, m.projected, 1)

		rmsNorm(m.normed, m.x, layer.feedForwardNorm)
		m.feedForward(layer)
		addScaled(m.x, m.projected, 1)
	}
	rmsNorm(m.normed, m.x, m.finalNorm)
	m.classifier.multiply(m.normed, m.logits)
}

func (m *Model) attend(layer *layer, position int) {
	headSize, kvDim := m.config.headSize(), m.config.kvDim()
	headsPerKV := m.config.heads / m.config.kvHeads
	currentKey := layer.keyCache[position*kvDim:][:kvDim]
	currentValue := layer.valueCache[position*kvDim:][:kvDim]

	layer.query.multiply(m.normed, m.query)
	layer.key.multiply(m.normed, currentKey)
	layer.value.multiply(m.normed, currentValue)
	m.rotate(m.query, position)
	m.rotate(currentKey, position)

	clear(m.attended)
	scores := m.scores[:position+1]
	scale := float32(math.Sqrt(float64(headSize)))
	for head := range m.config.heads {
		query := m.query[head*headSize:][:headSize]
		out := m.attended[head*headSize:][:headSize]
		offset := head / headsPerKV * headSize

		for past := range scores {
			scores[past] = dot(query, layer.keyCache[past*kvDim+offset:][:headSize]) / scale
		}
		softmax(scores)
		for past, score := range scores {
			addScaled(out, layer.valueCache[past*kvDim+offset:][:headSize], score)
		}
	}
	layer.output.multiply(m.attended, m.projected)
}

func (m *Model) feedForward(layer *layer) {
	layer.gate.multiply(m.normed, m.hidden)
	layer.up.multiply(m.normed, m.hiddenUp)
	for i, hidden := range m.hidden {
		m.hidden[i] = hidden * (1 / (1 + float32(math.Exp(float64(-hidden))))) * m.hiddenUp[i]
	}
	layer.down.multiply(m.hidden, m.projected)
}

func (m *Model) rotate(heads []float32, position int) {
	pairs := m.config.headSize() / 2
	for i := range len(heads) / 2 {
		cos, sin := m.cos[position*pairs+i%pairs], m.sin[position*pairs+i%pairs]
		even, odd := heads[2*i], heads[2*i+1]
		heads[2*i] = even*cos - odd*sin
		heads[2*i+1] = even*sin + odd*cos
	}
}

func dot(a, b []float32) float32 {
	b = b[:len(a)]
	var sum float32
	for i, value := range a {
		sum += value * b[i]
	}
	return sum
}

func addScaled(out, values []float32, scale float32) {
	values = values[:len(out)]
	for i := range out {
		out[i] += scale * values[i]
	}
}

func rmsNorm(out, x, weight []float32) {
	scale := 1 / float32(math.Sqrt(float64(dot(x, x)/float32(len(x))+normEpsilon)))
	for i := range out {
		out[i] = weight[i] * (scale * x[i])
	}
}

func softmax(values []float32) {
	highest := values[0]
	for _, value := range values {
		highest = max(highest, value)
	}
	var sum float32
	for i, value := range values {
		values[i] = float32(math.Exp(float64(value - highest)))
		sum += values[i]
	}
	for i := range values {
		values[i] /= sum
	}
}

func mostLikely(logits []float32) int {
	best := 0
	for token, logit := range logits {
		if logit > logits[best] {
			best = token
		}
	}
	return best
}
