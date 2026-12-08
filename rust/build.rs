fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let cuda_build = std::path::Path::new(&manifest).join("../cuda/build");
    let cuda_build = cuda_build.canonicalize().unwrap_or(cuda_build);
    let cuda_build_str = cuda_build.to_string_lossy();
    println!("cargo:rerun-if-changed=../cuda/build/libv100_sm70.so");
    if std::env::var("CARGO_FEATURE_CUDA").is_ok() {
        println!("cargo:rustc-link-search=native={}", cuda_build_str);
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_build_str);
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=dylib=v100_sm70");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
    }
}
