fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let cuda_build = std::path::Path::new(&manifest).join("../cuda/build");
    let cuda_build = cuda_build.canonicalize().unwrap_or(cuda_build);
    let cuda_build_str = cuda_build.to_string_lossy();
    if std::env::var("CARGO_FEATURE_CUDA").is_ok() {
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "windows" {
            let lib_dir = std::env::var("LUCY_CUDA_LIB_DIR")
                .or_else(|_| std::env::var("LUCY_WIN_SDK"))
                .unwrap_or_else(|_| cuda_build_str.to_string());
            println!("cargo:rerun-if-changed={}/v100_sm70.dll", lib_dir);
            println!("cargo:rustc-link-search=native={}", lib_dir);
            println!("cargo:rustc-link-search=native={}/cuda/lib/x64", lib_dir);
            println!("cargo:rustc-link-search=native={}/cuda/bin", lib_dir);
            if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
                println!("cargo:rustc-link-search=native={}/lib/x64", cuda_path);
                println!("cargo:rustc-link-search=native={}/bin", cuda_path);
            }
            println!("cargo:rustc-link-lib=dylib=v100_sm70");
            println!("cargo:rustc-link-lib=dylib=cudart64_12");
            println!("cargo:rustc-link-lib=dylib=cublas64_12");
        } else {
            println!("cargo:rerun-if-changed=../cuda/build/libv100_sm70.so");
            println!("cargo:rustc-link-search=native={}", cuda_build_str);
            println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_build_str);
            println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/cuda/lib64");
            println!("cargo:rustc-link-lib=dylib=v100_sm70");
            println!("cargo:rustc-link-lib=dylib=cudart");
            println!("cargo:rustc-link-lib=dylib=cublas");
        }
    }
}
