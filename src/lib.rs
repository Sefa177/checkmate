pub mod analysis;
pub mod board;
pub mod coach_llm;
pub mod engine;
pub mod kernels;
pub mod motifs;
pub mod nn_classifier;
pub mod pgn;
pub mod ui;

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;
    eframe::run_native(
        "Checkmate",
        eframe::NativeOptions {
            event_loop_builder: Some(Box::new(move |builder| {
                builder.with_android_app(app);
            })),
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(ui::CheckmateApp::new(cc)))),
    )
    .expect("failed to start Checkmate");
}
