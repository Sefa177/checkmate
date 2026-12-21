pub mod analysis;
pub mod board;
pub mod engine;
pub mod pgn;
pub mod ui;

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    eframe::run_native(
        "Checkmate",
        eframe::NativeOptions {
            android_app: Some(app),
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(ui::CheckmateApp::new(cc)))),
    )
    .expect("failed to start Checkmate");
}
