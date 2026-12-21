#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

fn main() -> eframe::Result {
    eframe::run_native(
        "Checkmate",
        eframe::NativeOptions {
            viewport: eframe::egui::ViewportBuilder::default()
                .with_inner_size([1100.0, 760.0])
                .with_min_inner_size([720.0, 520.0])
                .with_icon(
                    eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png"))
                        .expect("embedded icon is a valid PNG"),
                ),
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(checkmate::ui::CheckmateApp::new(cc)))),
    )
}
