//! Shared by both benchmarks: warmup, and a record of what happened.

use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

pub const ROUNDS: usize = 10;

pub struct Round<T> {
    pub item_ns: Vec<u64>,
    pub engine_ns: Vec<u64>,
    pub output: Vec<T>,
}

impl<T> Default for Round<T> {
    fn default() -> Self {
        Self { item_ns: Vec::new(), engine_ns: Vec::new(), output: Vec::new() }
    }
}

pub trait Workload {
    type Output;
    fn run_round(&mut self, round: usize) -> Round<Self::Output>;
    fn json(output: &Self::Output) -> String;
}

/// Runs rounds one after another and remembers all of them.
pub struct Recorder<W: Workload> {
    workload: W,
    rounds: Vec<(u128, Round<W::Output>)>,
}

impl<W: Workload> Recorder<W> {
    pub fn warmed_up(workload: W) -> Self {
        let mut recorder = Self { workload, rounds: Vec::new() };
        for _ in 0..required_env("LANG_BENCH_WARMUP").parse().unwrap() {
            recorder.next_round();
        }
        recorder
    }

    pub fn next_round(&mut self) {
        let started_at_ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
        self.rounds.push((started_at_ms, self.workload.run_round(self.rounds.len() % ROUNDS)));
    }

    pub fn write_trace(&self) {
        let peak_kb = peak_memory_kb();
        let rounds: Vec<_> = self
            .rounds
            .iter()
            .map(|(started_at_ms, round)| {
                let output: Vec<_> = round.output.iter().map(W::json).collect();
                let (item_ns, engine_ns) = (&round.item_ns, &round.engine_ns);
                format!(
                    r#"{{"started_at_ms":{started_at_ms},"item_ns":{item_ns:?},"engine_ns":{engine_ns:?},"output":[{}]}}"#,
                    output.join(",")
                )
            })
            .collect();
        let trace = format!(r#"{{"peak_memory_kb":{peak_kb},"rounds":[{}]}}"#, rounds.join(","));
        fs::write(required_env("LANG_BENCH_TRACE"), trace).unwrap();
    }
}

pub fn required_env(name: &str) -> String {
    env::var(name).unwrap_or_else(|_| panic!("missing {name}"))
}

fn peak_memory_kb() -> u64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|line| line.starts_with("VmHWM:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}
