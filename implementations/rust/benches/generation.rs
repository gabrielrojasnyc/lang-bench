use std::env;
use std::fs;
use std::time::Duration;

use criterion::{Criterion, SamplingMode};
use lang_bench::{Generation, Model};

const STEPS: usize = 256;
const WARMUP: usize = 10;
const TIMED: usize = 10;

fn main() {
    let kernel = required_env("LANG_BENCH_KERNEL").parse().unwrap();
    let mut model = Model::load(required_env("LANG_BENCH_MODEL"), kernel).unwrap();
    let mut generations: Vec<Generation> = (0..WARMUP).map(|_| model.generate(STEPS)).collect();

    // The shortest allowed time budgets make Criterion take exactly one generation per sample.
    let mut criterion = Criterion::default().configure_from_args();
    let mut group = criterion.benchmark_group("lang-bench");
    group
        .sampling_mode(SamplingMode::Flat)
        .sample_size(TIMED)
        .warm_up_time(Duration::from_nanos(1))
        .measurement_time(Duration::from_nanos(1));
    group.bench_function("generation", |b| b.iter(|| generations.push(model.generate(STEPS))));
    group.finish();

    write_trace(&required_env("LANG_BENCH_TRACE"), &generations);
}

fn required_env(name: &str) -> String {
    env::var(name).unwrap_or_else(|_| panic!("missing {name}"))
}

fn peak_memory_kb() -> u64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|line| line.starts_with("VmHWM:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn write_trace(path: &str, generations: &[Generation]) {
    let peak_kb = peak_memory_kb();
    let tokens = &generations.last().unwrap().tokens;
    let token_ns: Vec<_> = generations.iter().map(|generation| &generation.token_ns).collect();
    let trace = format!(r#"{{"peak_memory_kb":{peak_kb},"tokens":{tokens:?},"token_ns":{token_ns:?}}}"#);
    fs::write(path, trace).unwrap();
}
