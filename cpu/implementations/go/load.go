package langbench

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

func Load(path string, kernel Kernel) (*Model, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	reader := &weightReader{file: bufio.NewReaderSize(file, 1<<16), kernel: kernel}
	model := reader.model()
	if reader.err != nil {
		return nil, fmt.Errorf("reading %s: %w", path, reader.err)
	}
	return model, nil
}

// weightReader remembers the first error so the loading code can read top to bottom like the file.
type weightReader struct {
	file   io.Reader
	kernel Kernel
	err    error
}

func (r *weightReader) model() *Model {
	var header [7]int32
	if r.err = binary.Read(r.file, binary.LittleEndian, &header); r.err != nil {
		return nil
	}
	sharedClassifier := header[5] > 0
	c := config{
		dim: int(header[0]), hiddenDim: int(header[1]), layers: int(header[2]), heads: int(header[3]),
		kvHeads: int(header[4]), vocab: max(int(header[5]), -int(header[5])), context: int(header[6]),
	}

	m := &Model{config: c, layers: make([]layer, c.layers)}
	each := func(read func(*layer)) {
		for i := range m.layers {
			read(&m.layers[i])
		}
	}
	m.embedding = r.matrix(c.vocab, c.dim)
	each(func(l *layer) { l.attentionNorm = r.floats(c.dim) })
	each(func(l *layer) { l.query = r.matrix(c.dim, c.dim) })
	each(func(l *layer) { l.key = r.matrix(c.kvDim(), c.dim) })
	each(func(l *layer) { l.value = r.matrix(c.kvDim(), c.dim) })
	each(func(l *layer) { l.output = r.matrix(c.dim, c.dim) })
	each(func(l *layer) { l.feedForwardNorm = r.floats(c.dim) })
	each(func(l *layer) { l.gate = r.matrix(c.hiddenDim, c.dim) })
	each(func(l *layer) { l.down = r.matrix(c.dim, c.hiddenDim) })
	each(func(l *layer) { l.up = r.matrix(c.hiddenDim, c.dim) })
	m.finalNorm = r.floats(c.dim)
	r.floats(c.context * c.headSize()) // unused precomputed rotations
	m.classifier = m.embedding
	if !sharedClassifier {
		m.classifier = r.matrix(c.vocab, c.dim)
	}

	each(func(l *layer) {
		l.keyCache = make([]float32, c.context*c.kvDim())
		l.valueCache = make([]float32, c.context*c.kvDim())
	})
	m.cos, m.sin = rotations(c.context, c.headSize())
	for _, buffer := range []*[]float32{&m.x, &m.normed, &m.attended, &m.projected, &m.query} {
		*buffer = make([]float32, c.dim)
	}
	m.hidden, m.hiddenUp = make([]float32, c.hiddenDim), make([]float32, c.hiddenDim)
	m.scores, m.logits = make([]float32, c.context), make([]float32, c.vocab)
	return m
}

func (r *weightReader) floats(count int) []float32 {
	values := make([]float32, count)
	var word [4]byte
	for i := range values {
		if r.err != nil {
			break
		}
		_, r.err = io.ReadFull(r.file, word[:])
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(word[:]))
	}
	return values
}

func (r *weightReader) matrix(rows, cols int) matrix {
	return newMatrix(r.floats(rows*cols), rows, cols, r.kernel)
}

func rotations(context, headSize int) (cos, sin []float32) {
	pairs := headSize / 2
	for position := range context {
		for pair := range pairs {
			angle := float64(position) / math.Pow(10000, 2*float64(pair)/float64(headSize))
			cos = append(cos, float32(math.Cos(angle)))
			sin = append(sin, float32(math.Sin(angle)))
		}
	}
	return cos, sin
}
