import { openSync, readSync } from 'node:fs'
import { Detector } from './engines.ts'
import { emptyRound, now, type Round } from './round.ts'

const PHOTOS_PER_ROUND = 100
const PLANE = 640 * 640
const PHOTO_BYTES = PLANE * 3
const BOXES = 8400
const LABELS = 80
const MIN_SCORE = 0.25
const MAX_OVERLAP = 0.7

type Detection = { left: number; top: number; right: number; bottom: number; score: number; label: number }

/** Finds objects in photos stored as raw 640 x 640 x 3 bytes, one photo after another. */
export class PhotoDetector {
  readonly #engine: Detector
  readonly #photos: number
  readonly #photo = new Uint8Array(PHOTO_BYTES)
  readonly #pixels = new Float32Array(PHOTO_BYTES)
  readonly #predictions = new Float32Array((4 + LABELS) * BOXES)
  readonly #bestScore = new Float32Array(BOXES)
  readonly #bestLabel = new Int32Array(BOXES)

  constructor(modelPath: string, photosPath: string) {
    this.#engine = new Detector(modelPath)
    this.#photos = openSync(photosPath)
  }

  /** Runs 100 photos and times each one from reading its bytes to its final boxes. */
  runRound(round: number): Round {
    const result = emptyRound()
    for (let i = 0; i < PHOTOS_PER_ROUND; i++) {
      const start = now()
      this.#readPhoto(round * PHOTOS_PER_ROUND + i)
      this.#preparePixels()
      const engineNs = this.#engine.run(this.#pixels, this.#predictions)
      const objects = this.#findObjects()
      result.item_ns.push(now() - start)
      result.engine_ns.push(engineNs)
      result.output.push(objects.map((d) => [d.left, d.top, d.right, d.bottom, d.score, d.label]))
    }
    return result
  }

  #readPhoto(index: number): void {
    const read = readSync(this.#photos, this.#photo, 0, PHOTO_BYTES, index * PHOTO_BYTES)
    if (read !== PHOTO_BYTES) throw new Error(`cannot read photo ${index}`)
  }

  /** From interleaved bytes (red, green, blue, red, ...) to one plane per color, scaled to 0..1. */
  #preparePixels(): void {
    const photo = this.#photo
    const pixels = this.#pixels
    for (let i = 0; i < PLANE; i++) {
      pixels[i] = photo[3 * i] / 255
      pixels[PLANE + i] = photo[3 * i + 1] / 255
      pixels[2 * PLANE + i] = photo[3 * i + 2] / 255
    }
  }

  #findObjects(): Detection[] {
    const predictions = this.#predictions
    const bestScore = this.#bestScore.fill(0)
    const bestLabel = this.#bestLabel.fill(0)
    for (let label = 0; label < LABELS; label++) {
      const row = (4 + label) * BOXES
      for (let box = 0; box < BOXES; box++) {
        const score = predictions[row + box]
        if (score > bestScore[box]) {
          bestScore[box] = score
          bestLabel[box] = label
        }
      }
    }

    const candidates: Detection[] = []
    for (let box = 0; box < BOXES; box++) {
      if (bestScore[box] <= MIN_SCORE) continue
      const centerX = predictions[box]
      const centerY = predictions[BOXES + box]
      const halfWidth = predictions[2 * BOXES + box] / 2
      const halfHeight = predictions[3 * BOXES + box] / 2
      candidates.push({
        left: centerX - halfWidth,
        top: centerY - halfHeight,
        right: centerX + halfWidth,
        bottom: centerY + halfHeight,
        score: bestScore[box],
        label: bestLabel[box],
      })
    }
    return suppress(candidates)
  }
}

/** Keeps the best box for each object: highest score first, dropping boxes that mostly cover one already kept. */
function suppress(candidates: Detection[]): Detection[] {
  candidates.sort((a, b) => b.score - a.score)
  const kept: Detection[] = []
  for (const candidate of candidates) {
    const duplicate = kept.some((other) => other.label === candidate.label && overlap(other, candidate) > MAX_OVERLAP)
    if (!duplicate) kept.push(candidate)
  }
  return kept
}

function overlap(a: Detection, b: Detection): number {
  const width = Math.min(a.right, b.right) - Math.max(a.left, b.left)
  const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top)
  if (width <= 0 || height <= 0) return 0
  const shared = width * height
  return shared / (area(a) + area(b) - shared)
}

function area(d: Detection): number {
  return (d.right - d.left) * (d.bottom - d.top)
}
