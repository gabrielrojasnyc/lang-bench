//! Usage: tokens <model> <kernel> <steps>
//! Prints the token ids on line 1 and the final logits on line 2.

use std::error::Error;

use lang_bench::Model;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, kernel, steps] = args.as_slice() else {
        return Err("usage: tokens <model> <kernel> <steps>".into());
    };
    let mut model = Model::load(model, kernel.parse()?)?;
    println!("{}", join(&model.generate(steps.parse()?).tokens));
    println!("{}", join(model.logits()));
    Ok(())
}

fn join<T: ToString>(values: &[T]) -> String {
    values.iter().map(T::to_string).collect::<Vec<_>>().join(" ")
}
