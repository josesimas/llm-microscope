//! Gives the Windows executable its icon, so that Explorer and pinned shortcuts show it.

fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(windows)]
    {
        let mut resource = winresource::WindowsResource::new();
        resource.set_icon("assets/icon.ico");
        resource.set("ProductName", "LLM Microscope");
        resource.set("FileDescription", "LLM Microscope");
        if let Err(e) = resource.compile() {
            println!("cargo:warning=the executable has no icon: {e}");
        }
    }
}
