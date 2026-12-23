use shakmaty::{fen::Fen, CastlingMode, Chess, Color, Position};
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
};

const FALLBACK_ELO_MIN: i32 = 1_000;
const FALLBACK_ELO_MAX: i32 = 3_000;
const MATE_SCORE: i32 = 10_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SearchSpeed {
    Quick,
    Balanced,
    Deep,
}

impl SearchSpeed {
    pub fn analysis_depth(self) -> u32 {
        match self {
            Self::Quick => 12,
            Self::Balanced => 15,
            Self::Deep => 18,
        }
    }

    fn analysis_time_ms(self) -> u64 {
        match self {
            Self::Quick => 80,
            Self::Balanced => 180,
            Self::Deep => 400,
        }
    }

    fn move_time_ms(self) -> u64 {
        match self {
            Self::Quick => 80,
            Self::Balanced => 180,
            Self::Deep => 400,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct EngineAnalysis {
    /// Centipawns from White's perspective: positive favors White.
    pub cp: i32,
    /// Mate distance from White's perspective.
    pub mate: Option<i32>,
    pub best: Option<String>,
    /// Second-best centipawn score from White's perspective.
    pub second_cp: Option<i32>,
}

#[derive(Clone, Debug)]
pub enum EngineEvent {
    Ready {
        name: String,
        elo_min: i32,
        elo_max: i32,
    },
    Evaluation {
        generation: u64,
        analysis: EngineAnalysis,
    },
    Move {
        generation: u64,
        uci: String,
    },
    AnalysisPosition {
        generation: u64,
        index: usize,
        analysis: EngineAnalysis,
    },
    Error(String),
}

enum Job {
    Start(Option<PathBuf>),
    Evaluate(u64, String, SearchSpeed),
    Play(u64, String, Option<i32>, SearchSpeed),
    AnalyzeGame(u64, Vec<String>, SearchSpeed),
    Quit,
}

pub struct EngineWorker {
    jobs: Sender<Job>,
    events: Receiver<EngineEvent>,
    generation: Arc<AtomicU64>,
    thread: Option<thread::JoinHandle<()>>,
}

impl EngineWorker {
    pub fn new(ctx: eframe::egui::Context) -> Self {
        let (jobs, job_rx) = mpsc::channel();
        let (event_tx, events) = mpsc::channel();
        let generation = Arc::new(AtomicU64::new(0));
        let thread_generation = generation.clone();
        let thread = thread::spawn(move || {
            worker(job_rx, event_tx, thread_generation, ctx);
        });
        Self {
            jobs,
            events,
            generation,
            thread: Some(thread),
        }
    }

    pub fn start(&self, path: Option<PathBuf>) -> Result<(), String> {
        self.jobs
            .send(Job::Start(path))
            .map_err(|error| format!("Could not start engine: {error}"))
    }

    pub fn next_generation(&self) -> u64 {
        let next = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        next
    }

    pub fn evaluate(&self, generation: u64, fen: String, speed: SearchSpeed) -> Result<(), String> {
        self.jobs
            .send(Job::Evaluate(generation, fen, speed))
            .map_err(|error| format!("Could not request evaluation: {error}"))
    }

    pub fn play(
        &self,
        generation: u64,
        fen: String,
        elo: Option<i32>,
        speed: SearchSpeed,
    ) -> Result<(), String> {
        self.jobs
            .send(Job::Play(generation, fen, elo, speed))
            .map_err(|error| format!("Could not request an engine move: {error}"))
    }

    pub fn analyze_game(
        &self,
        generation: u64,
        fens: Vec<String>,
        speed: SearchSpeed,
    ) -> Result<(), String> {
        self.jobs
            .send(Job::AnalyzeGame(generation, fens, speed))
            .map_err(|error| format!("Could not start PGN analysis: {error}"))
    }

    pub fn try_event(&self) -> Option<EngineEvent> {
        self.events.try_recv().ok()
    }
}

impl Drop for EngineWorker {
    fn drop(&mut self) {
        let _ = self.jobs.send(Job::Quit);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct UciEngine {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    last_limit_strength: Option<bool>,
    last_elo: Option<i32>,
    last_multipv: Option<u32>,
}

impl UciEngine {
    fn start(path: &Path) -> Result<Self, String> {
        let mut command = Command::new(path);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        let mut child = command
            .spawn()
            .map_err(|error| format!("Could not launch Stockfish: {error}"))?;
        let input = child
            .stdin
            .take()
            .ok_or_else(|| "Stockfish stdin was unavailable".to_owned())?;
        let output = child
            .stdout
            .take()
            .ok_or_else(|| "Stockfish stdout was unavailable".to_owned())?;
        Ok(Self {
            child,
            input,
            output: BufReader::new(output),
            last_limit_strength: None,
            last_elo: None,
            last_multipv: None,
        })
    }

    fn sync_options(
        &mut self,
        limit_strength: bool,
        elo: Option<i32>,
        multipv: u32,
    ) -> Result<(), String> {
        let mut changed = false;
        if self.last_limit_strength != Some(limit_strength) {
            self.send(&format!(
                "setoption name UCI_LimitStrength value {}",
                if limit_strength { "true" } else { "false" }
            ))?;
            self.last_limit_strength = Some(limit_strength);
            changed = true;
        }
        if let Some(elo) = elo {
            if self.last_elo != Some(elo) {
                self.send(&format!("setoption name UCI_Elo value {elo}"))?;
                self.last_elo = Some(elo);
                changed = true;
            }
        }
        if self.last_multipv != Some(multipv) {
            self.send(&format!("setoption name MultiPV value {multipv}"))?;
            self.last_multipv = Some(multipv);
            changed = true;
        }
        if changed {
            self.send("isready")?;
            self.wait_for("readyok", |_| {})?;
        }
        Ok(())
    }

    fn send(&mut self, command: &str) -> Result<(), String> {
        writeln!(self.input, "{command}")
            .and_then(|_| self.input.flush())
            .map_err(|error| format!("Could not communicate with Stockfish: {error}"))
    }

    fn wait_for(&mut self, prefix: &str, mut line_handler: impl FnMut(&str)) -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            let count = self
                .output
                .read_line(&mut line)
                .map_err(|error| format!("Could not read Stockfish output: {error}"))?;
            if count == 0 {
                return Err("Stockfish exited unexpectedly".to_owned());
            }
            let line = line.trim();
            line_handler(line);
            if line.starts_with(prefix) {
                return Ok(());
            }
        }
    }

    fn handshake(&mut self) -> Result<(String, i32, i32), String> {
        self.send("uci")?;
        let mut name = "Stockfish".to_owned();
        let (mut elo_min, mut elo_max) = (FALLBACK_ELO_MIN, FALLBACK_ELO_MAX);
        self.wait_for("uciok", |line| {
            if let Some(value) = line.strip_prefix("id name ") {
                name = value.to_owned();
            }
            if let Some(option) = line.strip_prefix("option name UCI_Elo ") {
                let words: Vec<_> = option.split_whitespace().collect();
                elo_min = words
                    .windows(2)
                    .find(|pair| pair[0] == "min")
                    .and_then(|pair| pair[1].parse().ok())
                    .unwrap_or(FALLBACK_ELO_MIN);
                elo_max = words
                    .windows(2)
                    .find(|pair| pair[0] == "max")
                    .and_then(|pair| pair[1].parse().ok())
                    .unwrap_or(FALLBACK_ELO_MAX);
            }
        })?;
        #[cfg(target_os = "android")]
        {
            self.send("setoption name Threads value 2")?;
            self.send("setoption name Hash value 16")?;
        }
        #[cfg(not(target_os = "android"))]
        {
            self.send(&format!(
                "setoption name Threads value {}",
                thread::available_parallelism().map_or(1, |count| count.get().min(4))
            ))?;
            self.send("setoption name Hash value 128")?;
        }
        self.send("isready")?;
        self.wait_for("readyok", |_| {})?;
        Ok((name, elo_min, elo_max))
    }

    fn analyze(
        &mut self,
        fen: &str,
        multipv: u32,
        speed: SearchSpeed,
    ) -> Result<EngineAnalysis, String> {
        let position: Chess = Fen::from_ascii(fen.as_bytes())
            .map_err(|error| format!("Invalid position sent to Stockfish: {error}"))?
            .into_position(CastlingMode::Standard)
            .map_err(|error| format!("Invalid position sent to Stockfish: {error}"))?;
        if position.is_game_over() {
            let mate = position.is_checkmate();
            let score = if mate {
                if position.turn() == Color::White {
                    -MATE_SCORE
                } else {
                    MATE_SCORE
                }
            } else {
                0
            };
            return Ok(EngineAnalysis {
                cp: score,
                mate: mate.then_some(0),
                ..EngineAnalysis::default()
            });
        }

        self.sync_options(false, None, multipv)?;
        self.send(&format!("position fen {fen}"))?;
        self.send(&format!(
            "go depth {} movetime {}",
            speed.analysis_depth(),
            speed.analysis_time_ms()
        ))?;

        let mut scores = [None; 2];
        let mut fallback_scores = [None; 2];
        let mut best = None;
        self.wait_for("bestmove", |line| {
            let words: Vec<_> = line.split_whitespace().collect();
            if words.first() != Some(&"info") {
                return;
            }
            let is_bound = words.contains(&"lowerbound") || words.contains(&"upperbound");
            let index = words
                .windows(2)
                .find(|pair| pair[0] == "multipv")
                .and_then(|pair| pair[1].parse::<usize>().ok())
                .unwrap_or(1)
                .saturating_sub(1)
                .min(1);
            let Some(score_at) = words.iter().position(|word| *word == "score") else {
                return;
            };
            let Some(score_type) = words.get(score_at + 1) else {
                return;
            };
            let Some(raw) = words
                .get(score_at + 2)
                .and_then(|value| value.parse::<i32>().ok())
            else {
                return;
            };
            let Some((cp, mate)) = parse_white_relative_score(score_type, raw) else {
                return;
            };
            if is_bound {
                fallback_scores[index] = Some((cp, mate));
                return;
            }
            scores[index] = Some((cp, mate));
            if index == 0 {
                best = words
                    .iter()
                    .position(|word| *word == "pv")
                    .and_then(|index| words.get(index + 1))
                    .map(|move_| (*move_).to_owned());
            }
        })?;
        let (cp, mate) = scores[0]
            .or(fallback_scores[0])
            .ok_or_else(|| "Stockfish returned no evaluation".to_owned())?;
        Ok(EngineAnalysis {
            cp,
            mate,
            best,
            second_cp: scores[1].or(fallback_scores[1]).map(|(cp, _)| cp),
        })
    }

    fn play(&mut self, fen: &str, elo: Option<i32>, speed: SearchSpeed) -> Result<String, String> {
        self.sync_options(elo.is_some(), elo, 1)?;
        self.send(&format!("position fen {fen}"))?;
        self.send(&format!("go movetime {}", speed.move_time_ms()))?;

        let mut best = None;
        self.wait_for("bestmove", |line| {
            if let Some(move_) = line.strip_prefix("bestmove ") {
                best = move_.split_whitespace().next().map(str::to_owned);
            }
        })?;
        best.filter(|move_| *move_ != "(none)")
            .ok_or_else(|| "Stockfish did not return a legal move".to_owned())
    }
}

fn parse_white_relative_score(score_type: &str, raw: i32) -> Option<(i32, Option<i32>)> {
    match score_type {
        "cp" => Some((raw, None)),
        "mate" => Some((raw.signum() * (MATE_SCORE - raw.abs()), Some(raw))),
        _ => None,
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = writeln!(self.input, "quit");
        let _ = self.input.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn worker(
    jobs: Receiver<Job>,
    events: Sender<EngineEvent>,
    generation: Arc<AtomicU64>,
    ctx: eframe::egui::Context,
) {
    let mut engine: Option<UciEngine> = None;
    let publish = |event| {
        let _ = events.send(event);
        ctx.request_repaint();
    };

    while let Ok(job) = jobs.recv() {
        match job {
            Job::Quit => break,
            Job::Start(custom_path) => {
                let result = custom_path
                    .map_or_else(bundled_engine, Ok)
                    .and_then(|path| {
                        let mut candidate = UciEngine::start(&path)?;
                        let (name, elo_min, elo_max) = candidate.handshake()?;
                        Ok((candidate, name, elo_min, elo_max))
                    });
                match result {
                    Ok((candidate, name, elo_min, elo_max)) => {
                        engine = Some(candidate);
                        publish(EngineEvent::Ready {
                            name,
                            elo_min,
                            elo_max,
                        });
                    }
                    Err(error) => {
                        engine = None;
                        publish(EngineEvent::Error(error));
                    }
                }
            }
            Job::Evaluate(generation_id, fen, speed)
                if generation_id == generation.load(Ordering::Relaxed) =>
            {
                if let Some(engine) = engine.as_mut() {
                    match engine.analyze(&fen, 2, speed) {
                        Ok(analysis) => publish(EngineEvent::Evaluation {
                            generation: generation_id,
                            analysis,
                        }),
                        Err(error) => publish(EngineEvent::Error(error)),
                    }
                }
            }
            Job::Play(generation_id, fen, elo, speed)
                if generation_id == generation.load(Ordering::Relaxed) =>
            {
                if let Some(engine) = engine.as_mut() {
                    match engine.play(&fen, elo, speed) {
                        Ok(uci) if generation_id == generation.load(Ordering::Relaxed) => {
                            publish(EngineEvent::Move {
                                generation: generation_id,
                                uci,
                            })
                        }
                        Ok(_) => {}
                        Err(error) => publish(EngineEvent::Error(error)),
                    }
                }
            }
            Job::AnalyzeGame(generation_id, fens, speed)
                if generation_id == generation.load(Ordering::Relaxed) =>
            {
                if let Some(engine) = engine.as_mut() {
                    for (index, fen) in fens.iter().enumerate() {
                        if generation_id != generation.load(Ordering::Relaxed) {
                            break;
                        }
                        match engine.analyze(fen, 2, speed) {
                            Ok(analysis) => publish(EngineEvent::AnalysisPosition {
                                generation: generation_id,
                                index,
                                analysis,
                            }),
                            Err(error) => {
                                publish(EngineEvent::Error(error));
                                break;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(not(target_os = "android"))]
fn bundled_engine() -> Result<PathBuf, String> {
    static STOCKFISH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stockfish.bin"));
    if STOCKFISH.is_empty() {
        return Err("No bundled Stockfish in this build. Select a Stockfish executable.".into());
    }
    let path = std::env::temp_dir().join(if cfg!(windows) {
        "checkmate-stockfish.exe"
    } else {
        "checkmate-stockfish"
    });
    if std::fs::metadata(&path).map_or(true, |metadata| metadata.len() != STOCKFISH.len() as u64) {
        std::fs::write(&path, STOCKFISH)
            .map_err(|error| format!("Could not extract bundled Stockfish: {error}"))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = std::fs::metadata(&path)
            .map_err(|error| format!("Could not read extracted Stockfish: {error}"))?
            .permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&path, permissions)
            .map_err(|error| format!("Could not make Stockfish executable: {error}"))?;
    }
    Ok(path)
}

#[cfg(target_os = "android")]
fn bundled_engine() -> Result<PathBuf, String> {
    let maps = std::fs::read_to_string("/proc/self/maps")
        .map_err(|error| format!("Could not locate native libraries: {error}"))?;
    maps.lines()
        .filter(|line| line.ends_with("/libcheckmate.so"))
        .filter_map(|line| line.find('/').map(|at| Path::new(&line[at..])))
        .map(|library| library.with_file_name("libstockfish.so"))
        .find(|path| path.is_file())
        .ok_or_else(|| "Stockfish was not found in Android's native library directory".to_owned())
}

#[cfg(test)]
mod repro_sign {
    use super::*;
    use crate::analysis::{classify_move, MoveScore, CLASS_BEST, CLASS_BLUNDER, CLASS_MISTAKE};
    use crate::pgn;

    #[test]
    fn engine_speed_modes_use_expected_limits() {
        for (speed, depth, time_ms) in [
            (SearchSpeed::Quick, 12, 80),
            (SearchSpeed::Balanced, 15, 180),
            (SearchSpeed::Deep, 18, 400),
        ] {
            assert_eq!(speed.analysis_depth(), depth);
            assert_eq!(speed.analysis_time_ms(), time_ms);
            assert_eq!(speed.move_time_ms(), time_ms);
        }
    }

    #[test]
    fn opening_moves_use_white_relative_scores() {
        assert_eq!(parse_white_relative_score("cp", 32), Some((32, None)));
        assert_eq!(parse_white_relative_score("cp", -32), Some((-32, None)));
        assert_eq!(
            parse_white_relative_score("mate", -3),
            Some((-9_997, Some(-3)))
        );

        let game = pgn::parse("1. d4 e5 2. Nf3 Nc6 3. e4").unwrap();
        let white_scores = [18, 12, 15, 10, 14, 9];
        let scores: Vec<_> = white_scores
            .into_iter()
            .map(|score| parse_white_relative_score("cp", score).unwrap().0)
            .collect();
        for (index, movement) in game.moves.iter().enumerate() {
            let classified = classify_move(
                &game.positions[index],
                movement,
                &game.positions[index + 1],
                index.checked_sub(1).map(|previous| &game.moves[previous]),
                MoveScore {
                    before_cp: scores[index],
                    after_cp: scores[index + 1],
                    second_best_cp: None,
                    opponent_second_best_cp: None,
                    best_uci: None,
                    previous_class: Some(CLASS_BEST),
                },
            );
            assert!(
                classified.class != CLASS_MISTAKE && classified.class != CLASS_BLUNDER,
                "{} flagged as {}",
                game.sans[index],
                classified.class
            );
        }
    }
}
