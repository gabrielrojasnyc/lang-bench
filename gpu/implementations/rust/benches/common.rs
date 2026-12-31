use std::time::Duration;

use criterion::{Criterion, SamplingMode};
use lang_bench_gpu::harness::{ROUNDS, Recorder, Workload};

/// The shortest allowed time budgets make Criterion take exactly one round per sample.
pub fn run<W: Workload>(workload: W) {
    let mut recorder = Recorder::warmed_up(workload);
    let mut criterion = Criterion::default().configure_from_args();
    let mut group = criterion.benchmark_group("lang-bench");
    group
        .sampling_mode(SamplingMode::Flat)
        .sample_size(ROUNDS)
        .warm_up_time(Duration::from_nanos(1))
        .measurement_time(Duration::from_nanos(1));
    group.bench_function("round", |b| b.iter(|| recorder.next_round()));
    group.finish();
    recorder.write_trace();
}
