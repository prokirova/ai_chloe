#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bridge;

fn main() {
    let context = tauri::generate_context!();
    // Restrict WebView2 automation to a disposable debug window. Release
    // packages have no test port, command-line switch or automation bridge.
    #[cfg(all(debug_assertions, windows))]
    let context = {
        let mut context = context;
        if let Some(port) = std::env::var("CHLOE_TEST_WEBVIEW_PORT")
            .ok()
            .and_then(|value| value.parse::<u16>().ok())
            .filter(|port| *port > 1024 && std::env::var_os("WEBVIEW2_USER_DATA_FOLDER").is_some())
        {
            context.config_mut().app.windows[0].additional_browser_args =
                Some(format!("--remote-debugging-port={port} --disable-gpu"));
        }
        context
    };
    tauri::Builder::default()
        .manage(bridge::Supervisor::default())
        .invoke_handler(tauri::generate_handler![bridge::request, bridge::open_link])
        .run(context)
        .expect("Chloe Desktop");
}
