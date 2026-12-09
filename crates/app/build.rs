//! On Windows: the icon, version details and manifest go into picasso.exe.

fn main() {
    println!("cargo:rerun-if-changed=../../packaging/windows");
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows") {
        let mut resource = winresource::WindowsResource::new();
        resource
            .set_icon("../../packaging/windows/picasso.ico")
            .set_manifest_file("../../packaging/windows/picasso.manifest")
            .set("ProductName", "Picasso")
            .set("FileDescription", "Picasso");
        resource
            .compile()
            .expect("cannot embed the Windows icon and manifest (needs the Windows SDK's rc.exe)");
    }
}
