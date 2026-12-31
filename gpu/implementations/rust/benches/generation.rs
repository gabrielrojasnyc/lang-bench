#[path = "common.rs"]
mod common;

use lang_bench_gpu::{generation::TextGenerator, harness::required_env};

fn main() {
    common::run(TextGenerator::open(&required_env("LANG_BENCH_MODEL"), &required_env("LANG_BENCH_INPUT")));
}
