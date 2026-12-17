fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=src/macos_overlay.m");
        cc::Build::new()
            .file("src/macos_overlay.m")
            .flag("-fobjc-arc")
            .compile("macos_overlay");
        println!("cargo:rustc-link-lib=framework=AppKit");
    }

    tauri_build::build()
}
