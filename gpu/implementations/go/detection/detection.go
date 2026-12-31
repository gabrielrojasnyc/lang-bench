// Package detection finds objects in photos stored as raw 640 x 640 x 3 bytes, one photo after another.
package detection

import (
	"cmp"
	"os"
	"slices"
	"time"

	"langbenchgpu/trace"
)

const (
	photosPerRound = 100
	plane          = 640 * 640
	photoBytes     = plane * 3
	boxes          = 8400
	labels         = 80
	minScore       = 0.25
	maxOverlap     = 0.7
)

type box struct {
	left, top, right, bottom, score float32
	label                           int
}

// Object is left, top, right, bottom, score, label.
type Object [6]float32

type PhotoDetector struct {
	engine      engine
	photos      *os.File
	photo       []byte
	pixels      []float32
	predictions []float32
	bestScore   []float32
	bestLabel   []int
}

func Open(modelPath, photosPath string) (*PhotoDetector, error) {
	engine, err := openEngine(modelPath)
	if err != nil {
		return nil, err
	}
	photos, err := os.Open(photosPath)
	if err != nil {
		return nil, err
	}
	return &PhotoDetector{
		engine:      engine,
		photos:      photos,
		photo:       make([]byte, photoBytes),
		pixels:      make([]float32, photoBytes),
		predictions: make([]float32, (4+labels)*boxes),
		bestScore:   make([]float32, boxes),
		bestLabel:   make([]int, boxes),
	}, nil
}

// RunRound runs 100 photos and times each one from reading its bytes to its final boxes.
func (d *PhotoDetector) RunRound(round int) trace.Round[[]Object] {
	var result trace.Round[[]Object]
	for photo := range photosPerRound {
		start := time.Now()
		d.readPhoto(round*photosPerRound + photo)
		d.preparePixels()
		engineNs := d.engine.run(d.pixels, d.predictions)
		found := d.findObjects()
		result.ItemNs = append(result.ItemNs, time.Since(start).Nanoseconds())
		result.EngineNs = append(result.EngineNs, engineNs)
		result.Output = append(result.Output, objects(found))
	}
	return result
}

func (d *PhotoDetector) readPhoto(index int) {
	_, err := d.photos.ReadAt(d.photo, int64(index)*photoBytes)
	trace.Check(err)
}

// preparePixels goes from interleaved bytes (red, green, blue, red, ...) to one plane per color, scaled to 0..1.
func (d *PhotoDetector) preparePixels() {
	red := d.pixels[:plane]
	green := d.pixels[plane : 2*plane][:len(red)]
	blue := d.pixels[2*plane : 3*plane][:len(red)]
	photo := d.photo
	for i := range red {
		color := photo[3*i : 3*i+3 : 3*i+3]
		red[i] = float32(color[0]) / 255
		green[i] = float32(color[1]) / 255
		blue[i] = float32(color[2]) / 255
	}
}

func (d *PhotoDetector) findObjects() []box {
	clear(d.bestScore)
	clear(d.bestLabel)
	bestScore, bestLabel := d.bestScore[:boxes], d.bestLabel[:boxes]
	for label := range labels {
		scores := d.predictions[(4+label)*boxes:][:boxes]
		for i, score := range scores {
			if score > bestScore[i] {
				bestScore[i] = score
				bestLabel[i] = label
			}
		}
	}

	centerX, centerY := d.predictions[:boxes], d.predictions[boxes:2*boxes]
	width, height := d.predictions[2*boxes:3*boxes], d.predictions[3*boxes:4*boxes]
	var candidates []box
	for i, score := range bestScore {
		if score <= minScore {
			continue
		}
		halfWidth, halfHeight := width[i]/2, height[i]/2
		candidates = append(candidates, box{
			left: centerX[i] - halfWidth, top: centerY[i] - halfHeight,
			right: centerX[i] + halfWidth, bottom: centerY[i] + halfHeight,
			score: score, label: bestLabel[i],
		})
	}
	return suppress(candidates)
}

// suppress keeps the best box for each object: highest score first, dropping boxes that mostly cover one already kept.
func suppress(candidates []box) []box {
	slices.SortStableFunc(candidates, func(a, b box) int { return cmp.Compare(b.score, a.score) })
	var kept []box
	for _, candidate := range candidates {
		duplicate := slices.ContainsFunc(kept, func(other box) bool {
			return other.label == candidate.label && overlap(other, candidate) > maxOverlap
		})
		if !duplicate {
			kept = append(kept, candidate)
		}
	}
	return kept
}

func overlap(a, b box) float32 {
	width := min(a.right, b.right) - max(a.left, b.left)
	height := min(a.bottom, b.bottom) - max(a.top, b.top)
	if width <= 0 || height <= 0 {
		return 0
	}
	shared := width * height
	return shared / (a.area() + b.area() - shared)
}

func (b box) area() float32 { return (b.right - b.left) * (b.bottom - b.top) }

func objects(found []box) []Object {
	result := make([]Object, len(found))
	for i, b := range found {
		result[i] = Object{b.left, b.top, b.right, b.bottom, b.score, float32(b.label)}
	}
	return result
}
