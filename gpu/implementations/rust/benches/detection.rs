#[path = "common.rs"]
mod common;

use lang_bench_gpu::{detection::PhotoDetector, harness::required_env};

fn main() {
    common::run(PhotoDetector::open(&required_env("LANG_BENCH_MODEL"), &required_env("LANG_BENCH_INPUT")));
}
