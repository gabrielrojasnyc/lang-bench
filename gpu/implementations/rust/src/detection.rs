use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

use crate::engines::{Detector, PIXELS, PREDICTIONS};
use crate::harness::{Round, Workload};

const PHOTOS_PER_ROUND: usize = 100;
const PLANE: usize = 640 * 640;
const PHOTO_BYTES: usize = PLANE * 3;
const BOXES: usize = 8400;
const MIN_SCORE: f32 = 0.25;
const MAX_OVERLAP: f32 = 0.7;

#[derive(Clone, Copy)]
pub struct Detection {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    score: f32,
    label: usize,
}

/// Finds objects in photos stored as raw 640 x 640 x 3 bytes, one photo after another.
pub struct PhotoDetector {
    engine: Detector,
    photos: File,
    photo: Vec<u8>,
    pixels: Vec<f32>,
    predictions: Vec<f32>,
    best_score: Vec<f32>,
    best_label: Vec<usize>,
}

impl PhotoDetector {
    pub fn open(model_path: &str, photos_path: &str) -> Self {
        Self {
            engine: Detector::open(model_path),
            photos: File::open(photos_path).unwrap(),
            photo: vec![0; PHOTO_BYTES],
            pixels: vec![0.0; PIXELS],
            predictions: vec![0.0; PREDICTIONS],
            best_score: vec![0.0; BOXES],
            best_label: vec![0; BOXES],
        }
    }

    fn read_photo(&mut self, index: usize) {
        self.photos.read_exact_at(&mut self.photo, (index * PHOTO_BYTES) as u64).unwrap();
    }

    /// From interleaved bytes (red, green, blue, red, ...) to one plane per color, scaled to 0..1.
    fn prepare_pixels(&mut self) {
        let (red, rest) = self.pixels.split_at_mut(PLANE);
        let (green, blue) = rest.split_at_mut(PLANE);
        let colors = red.iter_mut().zip(green).zip(blue);
        for (color, ((red, green), blue)) in self.photo.chunks_exact(3).zip(colors) {
            *red = color[0] as f32 / 255.0;
            *green = color[1] as f32 / 255.0;
            *blue = color[2] as f32 / 255.0;
        }
    }

    fn find_objects(&mut self) -> Vec<Detection> {
        let (boxes, scores) = self.predictions.split_at(4 * BOXES);
        self.best_score.fill(0.0);
        self.best_label.fill(0);
        for (label, scores) in scores.chunks_exact(BOXES).enumerate() {
            for ((&score, best), best_label) in scores.iter().zip(&mut self.best_score).zip(&mut self.best_label) {
                if score > *best {
                    *best = score;
                    *best_label = label;
                }
            }
        }

        let candidates = (0..BOXES).filter(|&i| self.best_score[i] > MIN_SCORE).map(|i| {
            let (center_x, center_y) = (boxes[i], boxes[BOXES + i]);
            let (half_width, half_height) = (boxes[2 * BOXES + i] / 2.0, boxes[3 * BOXES + i] / 2.0);
            Detection {
                left: center_x - half_width,
                top: center_y - half_height,
                right: center_x + half_width,
                bottom: center_y + half_height,
                score: self.best_score[i],
                label: self.best_label[i],
            }
        });
        suppress(candidates.collect())
    }
}

impl Workload for PhotoDetector {
    type Output = Vec<Detection>;

    /// Runs 100 photos and times each one from reading its bytes to its final boxes.
    fn run_round(&mut self, round: usize) -> Round<Vec<Detection>> {
        let mut result = Round::default();
        for photo in 0..PHOTOS_PER_ROUND {
            let start = Instant::now();
            self.read_photo(round * PHOTOS_PER_ROUND + photo);
            self.prepare_pixels();
            let engine_ns = self.engine.run(&self.pixels, &mut self.predictions);
            result.output.push(self.find_objects());
            result.item_ns.push(start.elapsed().as_nanos() as u64);
            result.engine_ns.push(engine_ns);
        }
        result
    }

    fn json(objects: &Vec<Detection>) -> String {
        let objects: Vec<_> = objects
            .iter()
            .map(|d| format!("[{},{},{},{},{},{}]", d.left, d.top, d.right, d.bottom, d.score, d.label))
            .collect();
        format!("[{}]", objects.join(","))
    }
}

/// Keeps the best box for each object: highest score first, dropping boxes that mostly cover one already kept.
fn suppress(mut candidates: Vec<Detection>) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::new();
    for candidate in candidates {
        let duplicate = kept.iter().any(|other| other.label == candidate.label && overlap(other, &candidate) > MAX_OVERLAP);
        if !duplicate {
            kept.push(candidate);
        }
    }
    kept
}

fn overlap(a: &Detection, b: &Detection) -> f32 {
    let width = a.right.min(b.right) - a.left.max(b.left);
    let height = a.bottom.min(b.bottom) - a.top.max(b.top);
    if width <= 0.0 || height <= 0.0 {
        return 0.0;
    }
    let shared = width * height;
    let area = |d: &Detection| (d.right - d.left) * (d.bottom - d.top);
    shared / (area(a) + area(b) - shared)
}
