fn main() {
    let bridge = format!("{}/../../bridge/build", env!("CARGO_MANIFEST_DIR"));
    println!("cargo::rustc-link-search=native={bridge}");
    println!("cargo::rustc-link-arg=-Wl,-rpath,{bridge}");
    println!("cargo::rerun-if-changed=build.rs");
}
