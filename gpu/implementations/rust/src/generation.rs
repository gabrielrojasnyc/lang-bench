use std::fs;
use std::time::Instant;

use crate::engines::Generator;
use crate::harness::{Round, Workload};

const STEPS: usize = 256;
const MAX_TOKENS: i32 = 512;

/// Continues prompts, always choosing the token with the highest score.
pub struct TextGenerator {
    engine: Generator,
    prompts: Vec<Vec<i32>>,
    scores: Vec<f32>,
}

impl TextGenerator {
    pub fn open(model_path: &str, prompts_path: &str) -> Self {
        let engine = Generator::open(model_path, MAX_TOKENS);
        let prompts = fs::read_to_string(prompts_path)
            .unwrap()
            .lines()
            .map(|line| line.split_whitespace().map(|token| token.parse().unwrap()).collect())
            .collect();
        let scores = vec![0.0; engine.vocabulary()];
        Self { engine, prompts, scores }
    }
}

impl Workload for TextGenerator {
    type Output = i32;

    /// Generates 256 tokens for one prompt and times each token. The first includes reading the prompt.
    fn run_round(&mut self, round: usize) -> Round<i32> {
        let mut result = Round::default();
        for _ in 0..STEPS {
            let start = Instant::now();
            let engine_ns = match result.output.last() {
                None => self.engine.prompt(&self.prompts[round], &mut self.scores),
                Some(&token) => self.engine.next(token, &mut self.scores),
            };
            result.output.push(highest(&self.scores));
            result.item_ns.push(start.elapsed().as_nanos() as u64);
            result.engine_ns.push(engine_ns);
        }
        result
    }

    fn json(token: &i32) -> String {
        token.to_string()
    }
}

fn highest(scores: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &score) in scores.iter().enumerate() {
        if score > scores[best] {
            best = i;
        }
    }
    best as i32
}
