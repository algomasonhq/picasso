//! Prints sd.cpp's architecture name for each model file given.

fn main() {
    for path in std::env::args().skip(1) {
        let arch = picasso_engine::architecture(std::path::Path::new(&path));
        println!("{path}: {arch:?}");
    }
}
