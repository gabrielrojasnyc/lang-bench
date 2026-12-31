use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use crate::matrix::{Kernel, Matrix};

const BOS_TOKEN: usize = 1;
const NORM_EPSILON: f32 = 1e-5;

struct Config {
    dim: usize,
    heads: usize,
    kv_heads: usize,
}

impl Config {
    fn head_size(&self) -> usize {
        self.dim / self.heads
    }

    fn kv_dim(&self) -> usize {
        self.head_size() * self.kv_heads
    }
}

struct Layer {
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    gate: Matrix,
    down: Matrix,
    up: Matrix,
    attention_norm: Vec<f32>,
    feed_forward_norm: Vec<f32>,
    key_cache: Vec<f32>,
    value_cache: Vec<f32>,
}

/// Working memory, allocated once and reused for every token.
struct Scratch {
    x: Vec<f32>,
    normed: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    query: Vec<f32>,
    scores: Vec<f32>,
    hidden: Vec<f32>,
    hidden_up: Vec<f32>,
    logits: Vec<f32>,
}

pub struct Generation {
    pub tokens: Vec<usize>,
    pub token_ns: Vec<u128>,
}

pub struct Model {
    config: Config,
    embedding: Matrix,
    classifier: Option<Matrix>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    rotations: Rotations,
    scratch: Scratch,
}

impl Model {
    pub fn load(path: impl AsRef<Path>, kernel: Kernel) -> io::Result<Self> {
        let mut file = WeightReader { file: BufReader::new(File::open(path)?), kernel };
        let header = file.header()?;
        let [dim, hidden_dim, layers, heads, kv_heads, vocab, context] = header.map(|v| v.unsigned_abs() as usize);
        let shared_classifier = header[5] > 0;
        let config = Config { dim, heads, kv_heads };
        let kv_dim = config.kv_dim();

        let embedding = file.matrix(vocab, dim)?;
        let mut attention_norms = file.vectors(layers, dim)?;
        let mut queries = file.matrices(layers, dim, dim)?;
        let mut keys = file.matrices(layers, kv_dim, dim)?;
        let mut values = file.matrices(layers, kv_dim, dim)?;
        let mut outputs = file.matrices(layers, dim, dim)?;
        let mut feed_forward_norms = file.vectors(layers, dim)?;
        let mut gates = file.matrices(layers, hidden_dim, dim)?;
        let mut downs = file.matrices(layers, dim, hidden_dim)?;
        let mut ups = file.matrices(layers, hidden_dim, dim)?;
        let final_norm = file.floats(dim)?;
        file.floats(context * config.head_size())?; // unused precomputed rotations
        let classifier = if shared_classifier { None } else { Some(file.matrix(vocab, dim)?) };

        // Tensors are grouped by kind in the file and by layer in memory. Popping yields the last layer first.
        let mut stack = Vec::with_capacity(layers);
        while let Some(query) = queries.pop() {
            stack.push(Layer {
                query,
                key: keys.pop().unwrap(),
                value: values.pop().unwrap(),
                output: outputs.pop().unwrap(),
                gate: gates.pop().unwrap(),
                down: downs.pop().unwrap(),
                up: ups.pop().unwrap(),
                attention_norm: attention_norms.pop().unwrap(),
                feed_forward_norm: feed_forward_norms.pop().unwrap(),
                key_cache: vec![0.0; context * kv_dim],
                value_cache: vec![0.0; context * kv_dim],
            });
        }
        stack.reverse();

        Ok(Self {
            rotations: Rotations::new(context, config.head_size()),
            scratch: Scratch {
                x: vec![0.0; dim],
                normed: vec![0.0; dim],
                attended: vec![0.0; dim],
                projected: vec![0.0; dim],
                query: vec![0.0; dim],
                scores: vec![0.0; context],
                hidden: vec![0.0; hidden_dim],
                hidden_up: vec![0.0; hidden_dim],
                logits: vec![0.0; vocab],
            },
            layers: stack,
            config,
            embedding,
            classifier,
            final_norm,
        })
    }

    /// Greedy decoding from the BOS token.
    pub fn generate(&mut self, steps: usize) -> Generation {
        let mut generation = Generation { tokens: Vec::with_capacity(steps), token_ns: Vec::with_capacity(steps) };
        let mut token = BOS_TOKEN;
        for position in 0..steps {
            let start = Instant::now();
            self.forward(token, position);
            token = most_likely(&self.scratch.logits);
            generation.token_ns.push(start.elapsed().as_nanos());
            generation.tokens.push(token);
        }
        generation
    }

    pub fn logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    fn forward(&mut self, token: usize, position: usize) {
        let s = &mut self.scratch;
        self.embedding.copy_row(token, &mut s.x);
        for layer in &mut self.layers {
            rms_norm(&mut s.normed, &s.x, &layer.attention_norm);
            layer.attend(&self.config, &self.rotations, s, position);
            add_scaled(&mut s.x, &s.projected, 1.0);

            rms_norm(&mut s.normed, &s.x, &layer.feed_forward_norm);
            layer.feed_forward(s);
            add_scaled(&mut s.x, &s.projected, 1.0);
        }
        rms_norm(&mut s.normed, &s.x, &self.final_norm);
        self.classifier.as_ref().unwrap_or(&self.embedding).multiply(&s.normed, &mut s.logits);
    }
}

impl Layer {
    fn attend(&mut self, config: &Config, rotations: &Rotations, s: &mut Scratch, position: usize) {
        let head_size = config.head_size();
        let kv_dim = config.kv_dim();
        let heads_per_kv = config.heads / config.kv_heads;
        let current = position * kv_dim..(position + 1) * kv_dim;

        self.query.multiply(&s.normed, &mut s.query);
        self.key.multiply(&s.normed, &mut self.key_cache[current.clone()]);
        self.value.multiply(&s.normed, &mut self.value_cache[current.clone()]);
        rotations.apply(&mut s.query, position);
        rotations.apply(&mut self.key_cache[current], position);

        s.attended.fill(0.0);
        let scores = &mut s.scores[..=position];
        let scale = (head_size as f32).sqrt();
        for (head, (query, out)) in
            s.query.chunks_exact(head_size).zip(s.attended.chunks_exact_mut(head_size)).enumerate()
        {
            let offset = head / heads_per_kv * head_size;
            for (score, keys) in scores.iter_mut().zip(self.key_cache.chunks_exact(kv_dim)) {
                *score = dot(query, &keys[offset..offset + head_size]) / scale;
            }
            softmax(scores);
            for (score, values) in scores.iter().zip(self.value_cache.chunks_exact(kv_dim)) {
                add_scaled(out, &values[offset..offset + head_size], *score);
            }
        }
        self.output.multiply(&s.attended, &mut s.projected);
    }

    fn feed_forward(&self, s: &mut Scratch) {
        self.gate.multiply(&s.normed, &mut s.hidden);
        self.up.multiply(&s.normed, &mut s.hidden_up);
        for (hidden, up) in s.hidden.iter_mut().zip(&s.hidden_up) {
            *hidden = *hidden * (1.0 / (1.0 + (-*hidden).exp())) * up;
        }
        self.down.multiply(&s.hidden, &mut s.projected);
    }
}

struct Rotations {
    pairs: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rotations {
    fn new(context: usize, head_size: usize) -> Self {
        let pairs = head_size / 2;
        let angles: Vec<f64> = (0..context * pairs)
            .map(|i| (i / pairs) as f64 / 10000f64.powf(2.0 * (i % pairs) as f64 / head_size as f64))
            .collect();
        Self {
            pairs,
            cos: angles.iter().map(|angle| angle.cos() as f32).collect(),
            sin: angles.iter().map(|angle| angle.sin() as f32).collect(),
        }
    }

    fn apply(&self, heads: &mut [f32], position: usize) {
        let row = position * self.pairs..(position + 1) * self.pairs;
        let (cos, sin) = (&self.cos[row.clone()], &self.sin[row]);
        for head in heads.chunks_exact_mut(2 * self.pairs) {
            for ((pair, cos), sin) in head.chunks_exact_mut(2).zip(cos).zip(sin) {
                let (even, odd) = (pair[0], pair[1]);
                pair[0] = even * cos - odd * sin;
                pair[1] = even * sin + odd * cos;
            }
        }
    }
}

struct WeightReader {
    file: BufReader<File>,
    kernel: Kernel,
}

impl WeightReader {
    fn header(&mut self) -> io::Result<[i32; 7]> {
        let mut bytes = [0; 28];
        self.file.read_exact(&mut bytes)?;
        Ok(std::array::from_fn(|i| i32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())))
    }

    fn floats(&mut self, count: usize) -> io::Result<Vec<f32>> {
        let mut values = Vec::with_capacity(count);
        let mut bytes = [0; 4];
        for _ in 0..count {
            self.file.read_exact(&mut bytes)?;
            values.push(f32::from_le_bytes(bytes));
        }
        Ok(values)
    }

    fn vectors(&mut self, count: usize, len: usize) -> io::Result<Vec<Vec<f32>>> {
        (0..count).map(|_| self.floats(len)).collect()
    }

    fn matrix(&mut self, rows: usize, cols: usize) -> io::Result<Matrix> {
        Ok(Matrix::new(self.floats(rows * cols)?, rows, cols, self.kernel))
    }

    fn matrices(&mut self, count: usize, rows: usize, cols: usize) -> io::Result<Vec<Matrix>> {
        (0..count).map(|_| self.matrix(rows, cols)).collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (a, b) in a.iter().zip(b) {
        sum += a * b;
    }
    sum
}

fn add_scaled(out: &mut [f32], values: &[f32], scale: f32) {
    for (y, value) in out.iter_mut().zip(values) {
        *y += scale * value;
    }
}

fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32]) {
    let scale = 1.0 / (dot(x, x) / x.len() as f32 + NORM_EPSILON).sqrt();
    for ((y, x), weight) in out.iter_mut().zip(x).zip(weight) {
        *y = weight * (scale * x);
    }
}

fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    for value in values {
        *value /= sum;
    }
}

fn most_likely(logits: &[f32]) -> usize {
    let mut best = 0;
    for (token, logit) in logits.iter().enumerate() {
        if *logit > logits[best] {
            best = token;
        }
    }
    best
}
