use crate::{
    analysis::{
        self, classify_move, game_accuracy, win_pct, MoveScore, CLASS_BEST, CLASS_BLUNDER,
        CLASS_BOOK, CLASS_BRILLIANT, CLASS_EXCELLENT, CLASS_GOOD, CLASS_GREAT, CLASS_INACCURACY,
        CLASS_MISS, CLASS_MISTAKE, CLASS_TRICKY,
    },
    board::{parse_fen, to_fen, Game},
    engine::{EngineAnalysis, EngineEvent, EngineWorker, SearchSpeed},
    pgn,
};
use eframe::egui::{
    self, Align2, Color32, Context, FontId, Key, Layout, Pos2, Rect, RichText, Sense, Shape,
    Stroke, Theme, Ui, Vec2,
};
use shakmaty::{san::SanPlus, uci::UciMove, CastlingMode, Color, Piece, Position, Role, Square};
#[cfg(target_os = "android")]
use std::sync::mpsc::{self, Receiver, Sender};
use std::{path::PathBuf, str::FromStr, time::Instant};

const SQUARE_LIGHT: Color32 = Color32::from_rgb(238, 238, 210);
const SQUARE_DARK: Color32 = Color32::from_rgb(118, 150, 86);

const LABELS: [(usize, &str, &str, Color32); 11] = [
    (
        CLASS_BRILLIANT,
        "Brilliant",
        "!!",
        Color32::from_rgb(40, 170, 160),
    ),
    (CLASS_GREAT, "Great", "!", Color32::from_rgb(85, 145, 190)),
    (CLASS_BEST, "Best", "★", Color32::from_rgb(145, 185, 75)),
    (
        CLASS_EXCELLENT,
        "Excellent",
        "✓",
        Color32::from_rgb(145, 185, 75),
    ),
    (CLASS_GOOD, "Good", "✓", Color32::from_rgb(165, 185, 135)),
    (CLASS_BOOK, "Book", "📖", Color32::from_rgb(170, 135, 95)),
    (
        CLASS_TRICKY,
        "Tricky",
        "!?",
        Color32::from_rgb(155, 105, 200),
    ),
    (
        CLASS_INACCURACY,
        "Inaccuracy",
        "?!",
        Color32::from_rgb(240, 195, 50),
    ),
    (CLASS_MISS, "Miss", "✗", Color32::from_rgb(235, 105, 85)),
    (
        CLASS_MISTAKE,
        "Mistake",
        "?",
        Color32::from_rgb(225, 140, 45),
    ),
    (
        CLASS_BLUNDER,
        "Blunder",
        "??",
        Color32::from_rgb(200, 55, 50),
    ),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Play,
    Duel,
    Analysis,
}

#[cfg(target_os = "android")]
enum PickerEvent {
    PgnLoaded(Result<Option<String>, String>),
    PgnSaved(Result<Option<()>, String>),
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Play => "Play vs Stockfish",
            Self::Duel => "Stockfish vs Stockfish",
            Self::Analysis => "PGN analysis",
        }
    }

    fn event(self) -> &'static str {
        match self {
            Self::Play => "Checkmate game",
            Self::Duel => "Stockfish vs Stockfish",
            Self::Analysis => "PGN analysis",
        }
    }
}

pub struct CheckmateApp {
    engine: EngineWorker,
    engine_name: String,
    engine_ready: bool,
    engine_loading: bool,
    elo_min: i32,
    elo_max: i32,
    generation: u64,
    mode: Mode,
    game: Game,
    human_color: Color,
    play_elo: i32,
    play_full_strength: bool,
    white_elo: i32,
    black_elo: i32,
    white_full_strength: bool,
    black_full_strength: bool,
    speed: SearchSpeed,
    light_theme: bool,
    selected: Option<Square>,
    promotion: Option<(Square, Square)>,
    evaluation: Option<EngineAnalysis>,
    analysis_results: Vec<Option<EngineAnalysis>>,
    classifications: Vec<Option<analysis::ClassifiedMove>>,
    analysis_ply: usize,
    analysis_running: bool,
    analysis_pending: bool,
    duel_running: bool,
    duel_paused: bool,
    next_duel_move: Option<Instant>,
    thinking: bool,
    flip_board: bool,
    error: String,
    message: String,
    fen_dialog: bool,
    fen_text: String,
    pgn_dialog: bool,
    pgn_text: String,
    #[cfg(target_os = "android")]
    picker_tx: Sender<PickerEvent>,
    #[cfg(target_os = "android")]
    picker_rx: Receiver<PickerEvent>,
}

impl CheckmateApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let engine = EngineWorker::new(cc.egui_ctx.clone());
        #[cfg(target_os = "android")]
        let (picker_tx, picker_rx) = mpsc::channel();
        let mut app = Self {
            engine,
            engine_name: "Loading Stockfish…".into(),
            engine_ready: false,
            engine_loading: true,
            elo_min: 1_000,
            elo_max: 3_000,
            generation: 0,
            mode: Mode::Play,
            game: Game::default(),
            human_color: Color::White,
            play_elo: 1_600,
            play_full_strength: false,
            white_elo: 1_600,
            black_elo: 1_600,
            white_full_strength: false,
            black_full_strength: false,
            speed: SearchSpeed::Quick,
            light_theme: false,
            selected: None,
            promotion: None,
            evaluation: None,
            analysis_results: Vec::new(),
            classifications: Vec::new(),
            analysis_ply: 0,
            analysis_running: false,
            analysis_pending: false,
            duel_running: false,
            duel_paused: false,
            next_duel_move: None,
            thinking: false,
            flip_board: false,
            error: String::new(),
            message: String::new(),
            fen_dialog: false,
            fen_text: String::new(),
            pgn_dialog: false,
            pgn_text: String::new(),
            #[cfg(target_os = "android")]
            picker_tx,
            #[cfg(target_os = "android")]
            picker_rx,
        };
        cc.egui_ctx.set_theme(Theme::Dark);
        if let Err(error) = app.engine.start(None) {
            app.set_error(error);
        }
        app
    }

    fn set_error(&mut self, error: impl Into<String>) {
        self.error = error.into();
        self.message.clear();
    }

    fn set_message(&mut self, message: impl Into<String>) {
        self.message = message.into();
        self.error.clear();
    }

    fn current_position(&self) -> &shakmaty::Chess {
        if self.mode == Mode::Analysis {
            &self.game.positions[self.analysis_ply.min(self.game.positions.len() - 1)]
        } else {
            self.game.current()
        }
    }

    fn speed_changed(&mut self) {
        if self.mode == Mode::Analysis && self.game.moves.len() > 0 {
            self.start_analysis();
        } else {
            self.refresh_position();
        }
    }

    fn invalidate_work(&mut self) {
        self.generation = self.engine.next_generation();
        self.thinking = false;
        self.next_duel_move = None;
    }

    fn switch_mode(&mut self, mode: Mode) {
        if self.mode == mode {
            return;
        }
        self.invalidate_work();
        self.mode = mode;
        self.game = Game::default();
        self.selected = None;
        self.promotion = None;
        self.evaluation = None;
        self.analysis_results.clear();
        self.classifications.clear();
        self.analysis_ply = 0;
        self.analysis_running = false;
        self.analysis_pending = false;
        self.duel_running = false;
        self.duel_paused = false;
        self.set_message("");
        self.refresh_position();
    }

    fn new_game(&mut self) {
        self.invalidate_work();
        self.game = Game::default();
        self.selected = None;
        self.promotion = None;
        self.evaluation = None;
        self.analysis_results.clear();
        self.classifications.clear();
        self.analysis_ply = 0;
        self.analysis_running = false;
        self.analysis_pending = false;
        self.duel_running = false;
        self.duel_paused = false;
        self.refresh_position();
        self.set_message("New game");
    }

    fn refresh_position(&mut self) {
        if !self.engine_ready || (self.mode == Mode::Analysis && !self.game.moves.is_empty()) {
            return;
        }
        if self.game.is_over() {
            self.thinking = false;
            return;
        }
        self.generation = self.engine.next_generation();
        self.evaluation = None;
        let fen = to_fen(self.game.current());

        match self.mode {
            Mode::Play if self.game.current().turn() != self.human_color => {
                self.request_engine_turn(fen);
            }
            Mode::Duel if self.duel_running && !self.duel_paused => {
                self.next_duel_move = Some(Instant::now() + std::time::Duration::from_millis(850));
            }
            _ => {
                if let Err(error) = self.engine.evaluate(self.generation, fen, self.speed) {
                    self.set_error(error);
                }
            }
        }
    }

    fn request_engine_turn(&mut self, fen: String) {
        self.thinking = true;
        let elo = match self.mode {
            Mode::Play => (!self.play_full_strength).then_some(self.play_elo),
            Mode::Duel if self.game.current().turn() == Color::White => {
                (!self.white_full_strength).then_some(self.white_elo)
            }
            Mode::Duel => (!self.black_full_strength).then_some(self.black_elo),
            Mode::Analysis => None,
        };
        if let Err(error) = self.engine.play(self.generation, fen, elo, self.speed) {
            self.thinking = false;
            self.set_error(error);
        }
    }

    fn start_analysis(&mut self) {
        if self.mode != Mode::Analysis {
            return;
        }
        if self.game.moves.is_empty() {
            self.analysis_running = false;
            self.analysis_results.clear();
            self.classifications.clear();
            self.refresh_position();
            return;
        }
        if !self.engine_ready {
            self.analysis_pending = true;
            self.set_message("PGN loaded. Waiting for Stockfish…");
            return;
        }
        self.invalidate_work();
        self.analysis_results = vec![None; self.game.positions.len()];
        self.classifications = vec![None; self.game.moves.len()];
        self.analysis_running = true;
        self.analysis_pending = false;
        let fens = self.game.positions.iter().map(to_fen).collect();
        if let Err(error) = self.engine.analyze_game(self.generation, fens, self.speed) {
            self.analysis_running = false;
            self.set_error(error);
        }
    }

    fn set_fen(&mut self) {
        match parse_fen(&self.fen_text) {
            Ok(position) => {
                self.invalidate_work();
                self.game = Game::new(position);
                self.selected = None;
                self.promotion = None;
                self.analysis_results.clear();
                self.classifications.clear();
                self.analysis_ply = 0;
                self.analysis_running = false;
                self.analysis_pending = false;
                self.evaluation = None;
                self.fen_dialog = false;
                self.refresh_position();
                self.set_message("FEN position loaded");
            }
            Err(error) => self.set_error(error),
        }
    }

    fn load_pgn_text(&mut self) {
        self.load_pgn_contents(&self.pgn_text.clone());
    }

    fn load_pgn_contents(&mut self, contents: &str) {
        match pgn::parse(contents) {
            Ok(game) => {
                self.invalidate_work();
                self.mode = Mode::Analysis;
                self.game = game;
                self.selected = None;
                self.promotion = None;
                self.analysis_ply = 0;
                self.evaluation = None;
                self.pgn_dialog = false;
                self.start_analysis();
            }
            Err(error) => self.set_error(error),
        }
    }

    fn open_pgn(&mut self, _ctx: &Context) {
        #[cfg(not(target_os = "android"))]
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PGN files", &["pgn"])
            .pick_file()
        {
            self.open_pgn_path(path);
        }
        #[cfg(target_os = "android")]
        {
            let sender = self.picker_tx.clone();
            let ctx = _ctx.clone();
            let result = robius_file_picker::FileDialog::new()
                .add_filter("PGN files", &["pgn"])
                .set_mime_type("application/x-chess-pgn")
                .pick_file(move |result| {
                    let result = result.map_err(|error| error.to_string()).and_then(|file| {
                        file.map(|file| {
                            file.read_bytes()
                                .map_err(|error| error.to_string())
                                .and_then(|bytes| {
                                    String::from_utf8(bytes)
                                        .map_err(|error| format!("PGN is not UTF-8: {error}"))
                                })
                        })
                        .transpose()
                    });
                    let _ = sender.send(PickerEvent::PgnLoaded(result));
                    ctx.request_repaint();
                });
            if let Err(error) = result {
                self.set_error(format!("Could not open Android file picker: {error}"));
            }
        }
    }

    fn open_pgn_path(&mut self, path: PathBuf) {
        match pgn::read_file(&path).and_then(|contents| pgn::parse(&contents)) {
            Ok(game) => {
                self.invalidate_work();
                self.mode = Mode::Analysis;
                self.game = game;
                self.selected = None;
                self.promotion = None;
                self.analysis_ply = 0;
                self.evaluation = None;
                self.start_analysis();
            }
            Err(error) => self.set_error(error),
        }
    }

    fn push_move(&mut self, movement: shakmaty::Move) {
        if let Err(error) = self.game.push(movement) {
            self.set_error(error);
            return;
        }
        self.selected = None;
        self.promotion = None;
        self.evaluation = None;
        self.set_message("");
        self.invalidate_work();
        if self.mode == Mode::Duel && self.duel_running && !self.duel_paused {
            self.next_duel_move = Some(Instant::now() + std::time::Duration::from_millis(850));
        } else {
            self.refresh_position();
        }
    }

    fn try_move(&mut self, from: Square, to: Square) {
        let candidates: Vec<_> = self
            .game
            .current()
            .legal_moves()
            .into_iter()
            .filter(|movement| match movement.to_uci(CastlingMode::Standard) {
                UciMove::Normal {
                    from: candidate_from,
                    to: candidate_to,
                    ..
                } => candidate_from == from && candidate_to == to,
                _ => false,
            })
            .collect();
        match candidates.as_slice() {
            [] => {}
            [movement] => self.push_move(movement.clone()),
            _ => self.promotion = Some((from, to)),
        }
    }

    fn resign(&mut self) {
        if self.mode != Mode::Play || self.game.is_over() {
            return;
        }
        self.invalidate_work();
        self.game.resigned_by = Some(self.human_color);
        self.selected = None;
        self.promotion = None;
        self.set_message("Resigned");
    }

    fn toggle_duel(&mut self, running: bool) {
        self.invalidate_work();
        self.duel_running = running;
        self.duel_paused = false;
        if running {
            self.refresh_position();
        }
    }

    fn save_pgn(&mut self, _ctx: &Context) {
        let Some(result) = self.game.result() else {
            return;
        };
        let elos = match self.mode {
            Mode::Play if self.human_color == Color::White => {
                [None, (!self.play_full_strength).then_some(self.play_elo)]
            }
            Mode::Play => [(!self.play_full_strength).then_some(self.play_elo), None],
            Mode::Duel => [
                (!self.white_full_strength).then_some(self.white_elo),
                (!self.black_full_strength).then_some(self.black_elo),
            ],
            Mode::Analysis => [None, None],
        };
        let contents = pgn::export(&self.game, result, self.mode.event(), elos);
        #[cfg(not(target_os = "android"))]
        {
            let filename = "checkmate.pgn";
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("PGN files", &["pgn"])
                .set_file_name(filename)
                .save_file()
            {
                match pgn::write_file(&path, &contents) {
                    Ok(()) => self.set_message("PGN saved"),
                    Err(error) => self.set_error(error),
                }
            }
        }
        #[cfg(target_os = "android")]
        {
            let sender = self.picker_tx.clone();
            let ctx = _ctx.clone();
            if let Err(error) = robius_file_picker::FileDialog::new()
                .set_file_name("checkmate.pgn")
                .set_mime_type("application/x-chess-pgn")
                .save_data(contents.into_bytes(), move |result| {
                    let result = result
                        .map_err(|error| error.to_string())
                        .map(|picked| picked.map(|_| ()));
                    let _ = sender.send(PickerEvent::PgnSaved(result));
                    ctx.request_repaint();
                })
            {
                self.set_error(format!("Could not open Android save picker: {error}"));
            }
        }
    }

    fn poll_engine(&mut self) {
        #[cfg(target_os = "android")]
        while let Ok(event) = self.picker_rx.try_recv() {
            match event {
                PickerEvent::PgnLoaded(Ok(Some(contents))) => self.load_pgn_contents(&contents),
                PickerEvent::PgnLoaded(Ok(None)) => {}
                PickerEvent::PgnLoaded(Err(error)) => self.set_error(error),
                PickerEvent::PgnSaved(Ok(Some(()))) => self.set_message("PGN saved"),
                PickerEvent::PgnSaved(Ok(None)) => {}
                PickerEvent::PgnSaved(Err(error)) => self.set_error(error),
            }
        }
        while let Some(event) = self.engine.try_event() {
            match event {
                EngineEvent::Ready {
                    name,
                    elo_min,
                    elo_max,
                } => {
                    self.engine_name = name;
                    self.elo_min = elo_min;
                    self.elo_max = elo_max;
                    self.play_elo = self.play_elo.clamp(elo_min, elo_max);
                    self.white_elo = self.white_elo.clamp(elo_min, elo_max);
                    self.black_elo = self.black_elo.clamp(elo_min, elo_max);
                    self.engine_ready = true;
                    self.engine_loading = false;
                    if self.analysis_pending {
                        self.start_analysis();
                    } else {
                        self.refresh_position();
                    }
                }
                EngineEvent::Error(error) => {
                    self.engine_ready = false;
                    self.engine_loading = false;
                    self.thinking = false;
                    self.analysis_running = false;
                    self.set_error(error);
                }
                EngineEvent::Evaluation {
                    generation,
                    analysis,
                } if generation == self.generation => self.evaluation = Some(analysis),
                EngineEvent::Move { generation, uci } if generation == self.generation => {
                    self.thinking = false;
                    match self.game.move_from_uci(&uci) {
                        Ok(movement) => self.push_move(movement),
                        Err(error) => self.set_error(error),
                    }
                }
                EngineEvent::AnalysisPosition {
                    generation,
                    index,
                    analysis: result,
                } if generation == self.generation && index < self.analysis_results.len() => {
                    self.analysis_results[index] = Some(result);
                    self.classify_ready_moves(index);
                    if index + 1 == self.analysis_results.len() {
                        self.analysis_running = false;
                        self.set_message("Analysis complete");
                    }
                }
                _ => {}
            }
        }
    }

    fn classify_ready_moves(&mut self, index: usize) {
        let Some(move_index) = index.checked_sub(1) else {
            return;
        };
        let (Some(before), Some(after)) = (
            self.analysis_results[move_index].as_ref(),
            self.analysis_results[index].as_ref(),
        ) else {
            return;
        };
        let previous_class = move_index
            .checked_sub(1)
            .and_then(|previous| self.classifications[previous])
            .map(|classification| classification.class);
        let classified = classify_move(
            &self.game.positions[move_index],
            &self.game.moves[move_index],
            &self.game.positions[index],
            move_index
                .checked_sub(1)
                .map(|previous| &self.game.moves[previous]),
            MoveScore {
                before_cp: before.cp,
                after_cp: after.cp,
                second_best_cp: before.second_cp,
                opponent_second_best_cp: after.second_cp,
                best_uci: before.best.as_deref(),
                previous_class,
            },
        );
        self.classifications[move_index] = Some(classified);
        if move_index + 1 < self.game.moves.len() {
            self.classify_ready_moves(move_index + 1);
        }
    }

    fn step_analysis(&mut self, offset: isize) {
        let last = self.game.moves.len();
        self.analysis_ply = (self.analysis_ply as isize + offset).clamp(0, last as isize) as usize;
    }

    fn current_eval(&self) -> Option<&EngineAnalysis> {
        if self.mode == Mode::Analysis {
            if self.analysis_results.is_empty() {
                self.evaluation.as_ref()
            } else {
                self.analysis_results
                    .get(self.analysis_ply)
                    .and_then(Option::as_ref)
            }
        } else {
            self.evaluation.as_ref()
        }
    }

    fn move_best_san(&self, ply: usize) -> Option<String> {
        let result = self.analysis_results.get(ply)?.as_ref()?;
        let uci = result.best.as_ref()?;
        let position = self.game.positions.get(ply)?;
        let movement = UciMove::from_str(uci).ok()?.to_move(position).ok()?;
        Some(SanPlus::from_move(position.clone(), &movement).to_string())
    }

    fn player_accuracy(&self, color: Color) -> Option<f64> {
        let wins: Vec<f64> = self
            .analysis_results
            .iter()
            .map_while(|analysis| {
                analysis
                    .as_ref()
                    .map(|analysis| win_pct(analysis.cp as f64))
            })
            .collect();
        let accuracies: Vec<_> = self
            .classifications
            .iter()
            .map(|classification| classification.map(|classification| classification.accuracy))
            .collect();
        game_accuracy(
            &wins,
            &accuracies,
            self.game.start.turn() == Color::White,
            color == Color::White,
        )
    }

    fn process_input(&mut self, ctx: &Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let [left, right, home, end, escape] = ctx.input(|input| {
            [
                input.key_pressed(Key::ArrowLeft),
                input.key_pressed(Key::ArrowRight),
                input.key_pressed(Key::Home),
                input.key_pressed(Key::End),
                input.key_pressed(Key::Escape),
            ]
        });
        if self.mode == Mode::Analysis {
            if left {
                self.step_analysis(-1);
            }
            if right {
                self.step_analysis(1);
            }
            if home {
                self.analysis_ply = 0;
            }
            if end {
                self.analysis_ply = self.game.moves.len();
            }
        }
        if escape {
            self.selected = None;
            self.promotion = None;
        }
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.heading("Checkmate");
        ui.label(RichText::new(&self.engine_name).weak());
        #[cfg(not(target_os = "android"))]
        if ui.button("Select custom Stockfish…").clicked() {
            if let Some(path) = rfd::FileDialog::new().pick_file() {
                self.invalidate_work();
                self.engine_ready = false;
                self.engine_loading = true;
                self.engine_name = "Loading custom engine…".into();
                if let Err(error) = self.engine.start(Some(path)) {
                    self.engine_loading = false;
                    self.set_error(error);
                }
            }
        }
        ui.separator();

        ui.label("Mode");
        let mut next_mode = self.mode;
        egui::ComboBox::from_id_salt("mode-select")
            .selected_text(self.mode.label())
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut next_mode, Mode::Play, Mode::Play.label());
                ui.selectable_value(&mut next_mode, Mode::Duel, Mode::Duel.label());
                ui.selectable_value(&mut next_mode, Mode::Analysis, Mode::Analysis.label());
            });
        if next_mode != self.mode {
            self.switch_mode(next_mode);
        }

        ui.horizontal(|ui| {
            ui.label("Engine");
            if ui
                .selectable_label(self.speed == SearchSpeed::Quick, "Quick")
                .clicked()
            {
                self.speed = SearchSpeed::Quick;
                self.speed_changed();
            }
            if ui
                .selectable_label(self.speed == SearchSpeed::Deep, "Deep")
                .clicked()
            {
                self.speed = SearchSpeed::Deep;
                self.speed_changed();
            }
        });
        ui.horizontal(|ui| {
            if ui
                .button(if self.light_theme {
                    "Dark theme"
                } else {
                    "Light theme"
                })
                .clicked()
            {
                self.light_theme = !self.light_theme;
                ui.ctx().set_theme(if self.light_theme {
                    Theme::Light
                } else {
                    Theme::Dark
                });
            }
            if ui.button("Load FEN").clicked() {
                self.fen_text = to_fen(self.current_position());
                self.fen_dialog = true;
            }
            if ui.button("Flip board").clicked() {
                self.flip_board = !self.flip_board;
            }
        });

        match self.mode {
            Mode::Play => self.play_controls(ui),
            Mode::Duel => self.duel_controls(ui),
            Mode::Analysis => self.analysis_controls(ui),
        }
        ui.separator();
        if self.mode != Mode::Analysis {
            self.move_list(ui, false);
        }
    }

    fn play_controls(&mut self, ui: &mut Ui) {
        ui.label("Your color");
        let mut color_changed = false;
        ui.horizontal(|ui| {
            color_changed |= ui
                .selectable_value(&mut self.human_color, Color::White, "White")
                .changed();
            color_changed |= ui
                .selectable_value(&mut self.human_color, Color::Black, "Black")
                .changed();
        });
        if color_changed {
            self.new_game();
        }
        strength_picker(
            ui,
            "Stockfish ELO",
            &mut self.play_elo,
            &mut self.play_full_strength,
            self.elo_min,
            self.elo_max,
        );
        if ui.button("New game").clicked() {
            self.new_game();
        }
        if self.game.is_over() {
            self.end_panel(ui);
        } else {
            if ui.button("Resign").clicked() {
                self.resign();
            }
            if self.thinking {
                ui.label("Stockfish is thinking…");
            }
        }
    }

    fn duel_controls(&mut self, ui: &mut Ui) {
        strength_picker(
            ui,
            "White ELO",
            &mut self.white_elo,
            &mut self.white_full_strength,
            self.elo_min,
            self.elo_max,
        );
        strength_picker(
            ui,
            "Black ELO",
            &mut self.black_elo,
            &mut self.black_full_strength,
            self.elo_min,
            self.elo_max,
        );
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !self.duel_running || self.duel_paused,
                    egui::Button::new(if self.duel_paused { "Resume" } else { "Start" }),
                )
                .clicked()
            {
                self.toggle_duel(true);
            }
            if ui
                .add_enabled(
                    self.duel_running && !self.duel_paused,
                    egui::Button::new("Pause"),
                )
                .clicked()
            {
                self.invalidate_work();
                self.duel_paused = true;
            }
            if ui.button("Stop").clicked() {
                self.invalidate_work();
                self.duel_running = false;
                self.duel_paused = false;
                self.new_game();
            }
        });
        if self.duel_paused {
            ui.label("Paused");
        }
        if self.game.is_over() {
            self.end_panel(ui);
        }
    }

    fn analysis_controls(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if ui.button("Open PGN…").clicked() {
                self.open_pgn(ui.ctx());
            }
            if ui.button("Paste PGN").clicked() {
                self.pgn_text.clear();
                self.pgn_dialog = true;
            }
        });
        if self.analysis_running {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "Analyzing {}/{}",
                    self.analysis_results
                        .iter()
                        .take_while(|entry| entry.is_some())
                        .count(),
                    self.analysis_results.len()
                ));
                if ui.button("Cancel").clicked() {
                    self.invalidate_work();
                    self.analysis_running = false;
                    self.set_message("Analysis cancelled");
                }
            });
        }
        if !self.game.moves.is_empty() {
            ui.horizontal(|ui| {
                if ui.button("⏮").clicked() {
                    self.analysis_ply = 0;
                }
                if ui.button("◀").clicked() {
                    self.step_analysis(-1);
                }
                if ui.button("▶").clicked() {
                    self.step_analysis(1);
                }
                if ui.button("⏭").clicked() {
                    self.analysis_ply = self.game.moves.len();
                }
                ui.label(format!("{}/{}", self.analysis_ply, self.game.moves.len()));
            });
            if let Some(played) = self.analysis_ply.checked_sub(1) {
                if let Some(Some(classification)) = self.classifications.get(played) {
                    let (_, name, symbol, color) = label(classification.class);
                    ui.colored_label(color, format!("{symbol} {name}"));
                    if let Some(best) = self.move_best_san(played) {
                        ui.label(format!("Best move: {best}"));
                    }
                }
            }
            ui.horizontal(|ui| {
                for (color, name) in [(Color::White, "White"), (Color::Black, "Black")] {
                    ui.vertical(|ui| {
                        ui.label(name);
                        ui.label(
                            RichText::new(
                                self.player_accuracy(color)
                                    .map_or_else(|| "—".into(), |score| format!("{score:.1}%")),
                            )
                            .size(20.0)
                            .strong(),
                        );
                    });
                    ui.add_space(18.0);
                }
            });
        }
        self.move_list(ui, true);
    }

    fn end_panel(&mut self, ui: &mut Ui) {
        let result = self.game.result().unwrap_or("1/2-1/2");
        ui.strong(match result {
            "1-0" => "White wins",
            "0-1" => "Black wins",
            _ => "Draw",
        });
        if ui.button("Download PGN…").clicked() {
            self.save_pgn(ui.ctx());
        }
    }

    fn move_list(&mut self, ui: &mut Ui, analysis_mode: bool) {
        if self.game.moves.is_empty() {
            ui.label("No moves yet");
            return;
        }
        ui.heading("Moves");
        let offset = usize::from(self.game.start.turn() == Color::Black);
        let move_number = self.game.start.fullmoves().get();
        let mut selected_ply = None;
        egui::ScrollArea::vertical()
            .max_height(if analysis_mode { 230.0 } else { 360.0 })
            .show(ui, |ui| {
                for row in 0..(self.game.moves.len() + offset).div_ceil(2) {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(format!("{}.", move_number + row as u32));
                        for side in 0..2 {
                            let index = row * 2 + side;
                            if index < offset {
                                ui.add_space(42.0);
                                continue;
                            }
                            let index = index - offset;
                            if index >= self.game.moves.len() {
                                continue;
                            }
                            let current = if analysis_mode {
                                self.analysis_ply as isize - 1
                            } else {
                                self.game.moves.len() as isize - 1
                            };
                            let response = ui.selectable_label(
                                current == index as isize,
                                &self.game.sans[index],
                            );
                            if analysis_mode && response.clicked() {
                                selected_ply = Some(index + 1);
                            }
                            if let Some(Some(classification)) = self.classifications.get(index) {
                                let (_, _, symbol, color) = label(classification.class);
                                ui.colored_label(color, symbol);
                            }
                        }
                    });
                }
            });
        if let Some(ply) = selected_ply {
            self.analysis_ply = ply;
        }
    }

    fn draw_board(&mut self, ui: &mut Ui, ctx: &Context) {
        let available = ui.available_size();
        let square = ((available.x - 56.0).min(available.y - 72.0) / 8.0).max(16.0);
        let size = square * 8.0;
        ui.label(self.position_status());
        let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(22.0, size), Sense::hover());
        let (board_rect, response) =
            ui.allocate_exact_size(Vec2::splat(size), Sense::click_and_drag());
        let evaluation = self.current_eval().cloned();
        self.draw_eval_bar(ui, bar_rect, &evaluation);
        let flip = self.flip_board;
        let cell = |square: Square| {
            let (file, rank) = (u32::from(square) % 8, u32::from(square) / 8);
            if flip {
                (7 - file, rank)
            } else {
                (file, 7 - rank)
            }
        };
        let square_at = |point: Pos2| -> Option<Square> {
            if !board_rect.contains(point) {
                return None;
            }
            let file = ((point.x - board_rect.min.x) / square) as u32;
            let rank = ((point.y - board_rect.min.y) / square) as u32;
            let (file, rank) = if flip {
                (7 - file, rank)
            } else {
                (file, 7 - rank)
            };
            Some(Square::new(rank * 8 + file))
        };
        let board = self.current_position().board().clone();
        let can_move = self.mode == Mode::Play
            && !self.game.is_over()
            && !self.thinking
            && self.game.current().turn() == self.human_color
            && self.promotion.is_none();
        let pointer_square = response.interact_pointer_pos().and_then(square_at);
        if can_move {
            if response.drag_started() {
                if let Some(square) = pointer_square {
                    if board.color_at(square) == Some(self.game.current().turn()) {
                        self.selected = Some(square);
                    }
                }
            }
            if response.drag_stopped() {
                if let (Some(from), Some(to)) = (self.selected, pointer_square) {
                    if from != to {
                        self.try_move(from, to);
                    }
                }
                self.selected = None;
            }
            if response.clicked() {
                if let Some(square) = pointer_square {
                    if let Some(from) = self.selected {
                        if self.game.legal_destinations(from).contains(&square) {
                            self.try_move(from, square);
                        } else {
                            self.selected = (board.color_at(square)
                                == Some(self.game.current().turn()))
                            .then_some(square);
                        }
                    } else if board.color_at(square) == Some(self.game.current().turn()) {
                        self.selected = Some(square);
                    }
                }
            }
        }

        let painter = ui.painter_at(board_rect);
        let last_move = if self.mode == Mode::Analysis {
            self.analysis_ply.checked_sub(1)
        } else {
            self.game.moves.len().checked_sub(1)
        };
        let last_squares = last_move
            .map(
                |index| match self.game.moves[index].to_uci(CastlingMode::Standard) {
                    UciMove::Normal { from, to, .. } => Some((from, to)),
                    _ => None,
                },
            )
            .flatten();
        let king_in_check = self
            .current_position()
            .is_check()
            .then(|| {
                self.current_position()
                    .board()
                    .king_of(self.current_position().turn())
            })
            .flatten();
        for raw in 0..64 {
            let square_pos = Square::new(raw);
            let (file, rank) = (raw % 8, raw / 8);
            let (column, row) = cell(square_pos);
            let min = board_rect.min + Vec2::new(column as f32 * square, row as f32 * square);
            let rect = Rect::from_min_size(min, Vec2::splat(square));
            let light_square = (file + rank) % 2 == 1;
            painter.rect_filled(
                rect,
                0.0,
                if light_square {
                    SQUARE_LIGHT
                } else {
                    SQUARE_DARK
                },
            );
            if last_squares.is_some_and(|(from, to)| square_pos == from || square_pos == to) {
                painter.rect_filled(
                    rect,
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 242, 120, 155),
                );
            }
            if self.selected == Some(square_pos) {
                painter.rect_filled(
                    rect,
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 245, 100, 145),
                );
            }
            if king_in_check == Some(square_pos) {
                painter.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(235, 35, 35, 145));
            }
            if row == 7 {
                painter.text(
                    rect.right_bottom() - Vec2::splat(3.0),
                    Align2::RIGHT_BOTTOM,
                    (b'a' + file as u8) as char,
                    FontId::proportional(11.0),
                    if light_square {
                        SQUARE_DARK
                    } else {
                        SQUARE_LIGHT
                    },
                );
            }
            if column == 0 {
                painter.text(
                    rect.left_top() + Vec2::splat(3.0),
                    Align2::LEFT_TOP,
                    rank + 1,
                    FontId::proportional(11.0),
                    if light_square {
                        SQUARE_DARK
                    } else {
                        SQUARE_LIGHT
                    },
                );
            }
            if let Some(piece) = board.piece_at(square_pos) {
                if !(response.dragged() && self.selected == Some(square_pos)) {
                    draw_piece(&painter, rect.center(), square * 0.76, piece);
                }
            }
        }
        if let Some(from) = self.selected {
            for to in self.game.legal_destinations(from) {
                let center = square_center(board_rect, square, cell, to);
                if board.piece_at(to).is_some() {
                    painter.circle_stroke(
                        center,
                        square / 2.0 - 4.0,
                        Stroke::new(5.0_f32, Color32::from_black_alpha(85)),
                    );
                } else {
                    painter.circle_filled(center, square / 7.0, Color32::from_black_alpha(85));
                }
            }
        }
        if let Some((from, to)) = last_squares {
            let from = square_center(board_rect, square, cell, from);
            let to = square_center(board_rect, square, cell, to);
            painter.add(Shape::line_segment(
                [from, to],
                Stroke::new(
                    square / 12.0,
                    Color32::from_rgba_unmultiplied(235, 175, 45, 125),
                ),
            ));
        }
        if let Some(uci) = evaluation
            .as_ref()
            .and_then(|result| result.best.as_deref())
        {
            if let Ok(uci) = UciMove::from_str(uci) {
                if let Ok(movement) = uci.to_move(self.current_position()) {
                    if let UciMove::Normal { from, to, .. } =
                        movement.to_uci(CastlingMode::Standard)
                    {
                        let start = square_center(board_rect, square, cell, from);
                        let end = square_center(board_rect, square, cell, to);
                        painter.arrow(
                            start,
                            end - start,
                            Stroke::new(
                                square / 11.0,
                                Color32::from_rgba_unmultiplied(50, 180, 75, 190),
                            ),
                        );
                    }
                }
            }
        }
        if response.dragged() {
            if let (Some(from), Some(pointer)) = (self.selected, ctx.pointer_latest_pos()) {
                if let Some(piece) = board.piece_at(from) {
                    draw_piece(
                        &ctx.layer_painter(egui::LayerId::new(
                            egui::Order::Foreground,
                            egui::Id::new("drag-piece"),
                        )),
                        pointer,
                        square * 0.76,
                        piece,
                    );
                }
            }
        }
    }

    fn draw_eval_bar(&self, ui: &Ui, rect: Rect, evaluation: &Option<EngineAnalysis>) {
        let painter = ui.painter();
        painter.rect_filled(rect, 2.0, Color32::from_gray(55));
        let percent = evaluation
            .as_ref()
            .map_or(50.0, |result| win_pct(result.cp as f64) as f32);
        let white_height = rect.height() * percent / 100.0;
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(rect.min.x, rect.max.y - white_height),
                Vec2::new(rect.width(), white_height),
            ),
            2.0,
            Color32::from_gray(235),
        );
        if let Some(result) = evaluation {
            let value = result.mate.map_or_else(
                || format!("{:+.1}", result.cp as f32 / 100.0),
                |mate| format!("M{mate}"),
            );
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                value,
                FontId::proportional(10.0),
                if percent > 50.0 {
                    Color32::DARK_GRAY
                } else {
                    Color32::LIGHT_GRAY
                },
            );
        }
    }

    fn position_status(&self) -> String {
        if let Some(result) = self.game.result() {
            return match result {
                "1-0" => "White wins".into(),
                "0-1" => "Black wins".into(),
                _ => "Draw".into(),
            };
        }
        if !self.engine_ready {
            return if self.engine_loading {
                "Starting Stockfish…".into()
            } else {
                "Stockfish unavailable".into()
            };
        }
        match self.mode {
            Mode::Play if self.thinking => "Stockfish is thinking…".into(),
            Mode::Play => {
                if self.game.current().turn() == self.human_color {
                    "Your move".into()
                } else {
                    "Stockfish to move".into()
                }
            }
            Mode::Duel if self.duel_paused => "Game paused".into(),
            Mode::Duel if self.thinking => "Stockfish is thinking…".into(),
            Mode::Duel if self.duel_running => "Stockfish vs Stockfish".into(),
            Mode::Duel => "Press Start to begin".into(),
            Mode::Analysis => format!(
                "PGN analysis · move {}/{}",
                self.analysis_ply,
                self.game.moves.len()
            ),
        }
    }

    fn draw_promotion(&mut self, ctx: &Context) {
        let Some((from, to)) = self.promotion else {
            return;
        };
        let mut selected = None;
        egui::Window::new("Promote pawn")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    for role in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
                        if ui
                            .button(RichText::new(piece_glyph(role)).size(36.0))
                            .clicked()
                        {
                            selected = Some(role);
                        }
                    }
                });
            });
        if let Some(role) = selected {
            let movement = self.game.move_between(from, to, Some(role));
            self.promotion = None;
            if let Some(movement) = movement {
                self.push_move(movement);
            }
        }
    }

    fn draw_fen_dialog(&mut self, ctx: &Context) {
        if !self.fen_dialog {
            return;
        }
        let mut open = true;
        let mut load = false;
        egui::Window::new("Load FEN position")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.fen_text)
                        .desired_rows(3)
                        .desired_width(420.0),
                );
                load = ui.button("Load position").clicked();
            });
        self.fen_dialog = open;
        if load {
            self.set_fen();
        }
    }

    fn draw_pgn_dialog(&mut self, ctx: &Context) {
        if !self.pgn_dialog {
            return;
        }
        let mut open = true;
        let mut load = false;
        egui::Window::new("Paste PGN")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.pgn_text)
                        .desired_rows(12)
                        .desired_width(500.0),
                );
                load = ui.button("Load and analyze").clicked();
            });
        self.pgn_dialog = open;
        if load {
            self.load_pgn_text();
        }
    }

    fn footer(&self, ui: &mut Ui) {
        if !self.error.is_empty() {
            ui.colored_label(Color32::from_rgb(235, 105, 90), &self.error);
        } else if !self.message.is_empty() {
            ui.label(RichText::new(&self.message).weak());
        }
    }
}

impl eframe::App for CheckmateApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.poll_engine();
        self.process_input(ctx);
        if self.next_duel_move.is_some_and(|at| Instant::now() >= at) {
            self.next_duel_move = None;
            if self.duel_running && !self.duel_paused && !self.game.is_over() {
                self.generation = self.engine.next_generation();
                self.request_engine_turn(to_fen(self.game.current()));
            }
        }
        if let Some(at) = self.next_duel_move {
            ctx.request_repaint_after(at.saturating_duration_since(Instant::now()));
        }

        #[cfg(not(target_os = "android"))]
        egui::SidePanel::right("controls")
            .resizable(true)
            .default_width(345.0)
            .width_range(290.0..=560.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui));
            });

        egui::TopBottomPanel::bottom("status").show(ctx, |ui| self.footer(ui));

        egui::CentralPanel::default().show(ctx, |ui| {
            #[cfg(target_os = "android")]
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.draw_board(ui, ctx);
                ui.separator();
                self.controls(ui);
            });
            #[cfg(not(target_os = "android"))]
            ui.with_layout(Layout::top_down(egui::Align::Center), |ui| {
                self.draw_board(ui, ctx);
            });
        });
        self.draw_promotion(ctx);
        self.draw_fen_dialog(ctx);
        self.draw_pgn_dialog(ctx);
    }
}

fn strength_picker(
    ui: &mut Ui,
    label: &str,
    elo: &mut i32,
    full_strength: &mut bool,
    minimum: i32,
    maximum: i32,
) {
    ui.label(label);
    ui.checkbox(full_strength, "Full strength");
    if !*full_strength {
        ui.add(egui::Slider::new(elo, minimum..=maximum).show_value(true));
    }
}

fn label(class: usize) -> (usize, &'static str, &'static str, Color32) {
    LABELS
        .iter()
        .copied()
        .find(|(index, ..)| *index == class)
        .unwrap_or(LABELS[2])
}

fn draw_piece(painter: &egui::Painter, center: Pos2, size: f32, piece: Piece) {
    let glyph = piece_glyph(piece.role);
    let (fill, outline) = if piece.color == Color::White {
        (Color32::WHITE, Color32::BLACK)
    } else {
        (Color32::from_gray(40), Color32::from_gray(225))
    };
    painter.text(
        center,
        Align2::CENTER_CENTER,
        glyph,
        FontId::proportional(size),
        outline,
    );
    painter.text(
        center,
        Align2::CENTER_CENTER,
        glyph,
        FontId::proportional(size * 0.93),
        fill,
    );
}

fn piece_glyph(role: Role) -> char {
    match role {
        Role::King => '♚',
        Role::Queen => '♛',
        Role::Rook => '♜',
        Role::Bishop => '♝',
        Role::Knight => '♞',
        Role::Pawn => '♟',
    }
}

fn square_center(
    board: Rect,
    size: f32,
    cell: impl Fn(Square) -> (u32, u32),
    square: Square,
) -> Pos2 {
    let (column, row) = cell(square);
    board.min + Vec2::new((column as f32 + 0.5) * size, (row as f32 + 0.5) * size)
}
