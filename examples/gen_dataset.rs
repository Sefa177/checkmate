//! Generates the feature dataset used by `scripts/train_classifier.py`.
//!
//! Features come from `checkmate::nn_classifier::extract_features` so training and
//! pure-Rust inference share one exact feature definition. Synthetic examples are
//! labeled by the calibrated rule-based teacher (`classify_move_legacy`), while
//! benchmark and calibration CSV rows can carry exact Chess.com Game Review labels.

use checkmate::{
    analysis::{
        classify_move_legacy, is_book_position, material_sacrifice_cp,
        poisoned_piece_sacrifice_cp, CLASS_BOOK, MoveScore,
    },
    nn_classifier::{extract_features, INPUT_DIM},
};
use shakmaty::{CastlingMode, Chess, Color, Move, Position};
use std::{
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        assert!(hi >= lo, "range bounds inverted: {lo}..={hi}");
        lo + (self.next() % (hi - lo + 1) as u64) as i32
    }
}

fn record(out: &mut BufWriter<File>, features: &[f32; INPUT_DIM], label: u8, weight: f32) {
    assert!(label as usize != CLASS_BOOK);
    out.write_all(&(label as f32).to_le_bytes()).unwrap();
    out.write_all(&weight.to_le_bytes()).unwrap();
    for value in features {
        out.write_all(&value.to_le_bytes()).unwrap();
    }
}

fn static_eval(position: &Chess, rng: &mut Rng) -> i32 {
    let board = position.board();
    let mut cp = 0;
    for color in [Color::White, Color::Black] {
        let sign = if color == Color::White { 1 } else { -1 };
        let bb = board.by_color(color);
        cp += sign * ((bb & board.pawns()).count() as i32 * 100);
        cp += sign * ((bb & board.knights()).count() as i32 * 320);
        cp += sign * ((bb & board.bishops()).count() as i32 * 330);
        cp += sign * ((bb & board.rooks()).count() as i32 * 500);
        cp += sign * ((bb & board.queens()).count() as i32 * 900);
    }
    (cp + rng.range(-70, 70)).clamp(-900, 900)
}

fn weighted_move(position: &Chess, rng: &mut Rng) -> Move {
    let moves: Vec<Move> = position.legal_moves().into_iter().collect();
    assert!(!moves.is_empty(), "no legal moves in {}", shakmaty::fen::Fen::from_position(position.clone(), shakmaty::EnPassantMode::Legal));
    let mut scored: Vec<(i32, &Move)> = moves
        .iter()
        .map(|m| {
            let mut w = 10;
            if m.is_capture() {
                w += 18;
            }
            if position.clone().play(m).is_ok_and(|next| next.is_check()) {
                w += 8;
            }
            if m.role() == shakmaty::Role::Pawn {
                w += 4;
            }
            (w, m)
        })
        .collect();
    let total: i32 = scored.iter().map(|(w, _)| *w).sum();
    let mut pick = rng.range(0, total - 1);
    for (w, movement) in &mut scored {
        pick -= *w;
        if pick < 0 {
            return (*movement).clone();
        }
    }
    scored.last().unwrap().1.clone()
}

fn sample_loss(rng: &mut Rng) -> i32 {
    let bucket = rng.below(12);
    match bucket {
        0 => 0,
        1 => rng.range(1, 8),       // Best / Excellent boundary
        2 => rng.range(8, 20),      // Good / Inaccuracy boundary
        3 => rng.range(20, 40),     // Inaccuracy / Mistake / Blunder boundary
        4 => rng.range(40, 100),
        5 => rng.range(100, 220),
        6 => rng.range(220, 400),
        7 => rng.range(400, 700),
        8 => rng.range(700, 1200),
        9 => rng.range(1200, 4000), // catastrophic drop
        10..=11 => 0, // extra near-best samples
        _ => 0,
    }
}

fn sample_gap(rng: &mut Rng) -> i32 {
    match rng.below(8) {
        0 => rng.range(0, 3),      // near tie / tiny gap
        1 => rng.range(3, 20),
        2 => rng.range(20, 80),
        3 => rng.range(80, 200),   // Great gap
        4 => rng.range(200, 450),
        5 => rng.range(450, 800),
        6 => rng.range(800, 1500),
        _ => 0,
    }
}

fn generate_synthetic(out: &mut BufWriter<File>, count: usize, rng: &mut Rng) {
    let mut written = 0usize;
    let mut attempts = 0usize;
    while written < count {
        attempts += 1;
        let mut position = Chess::default();
        let warmup = rng.range(0, 36);
        for _ in 0..warmup {
            let movement = weighted_move(&position, rng);
            let Ok(next) = position.clone().play(&movement) else {
                break;
            };
            position = next;
            if position.is_game_over() {
                break;
            }
        }
        if position.is_game_over() {
            continue;
        }
        let played = weighted_move(&position, rng);
        let next = position.clone().play(&played).unwrap();
        let played_uci = played.to_uci(CastlingMode::Standard).to_string();
        let best = if rng.below(10) < 6 {
            played.clone()
        } else {
            weighted_move(&position, rng)
        };
        let best_uci = best.to_uci(CastlingMode::Standard).to_string();
        let before_cp = static_eval(&position, rng);
        let loss_cp = if best_uci == played_uci {
            // Best move: small eval noise, or a sacrifice that holds the eval.
            rng.range(0, 25)
        } else {
            sample_loss(rng)
        };
        let side_sign = if position.turn() == Color::White { 1 } else { -1 };
        let after_cp = (before_cp - side_sign * loss_cp).clamp(-1000, 1000);
        let gap = sample_gap(rng);
        let second_best_cp = (before_cp - side_sign * gap).clamp(-1000, 1000);
        let opp_gap = sample_gap(rng);
        let opponent_second_best_cp = (after_cp + side_sign * opp_gap).clamp(-1000, 1000);
        let score = MoveScore {
            before_cp,
            after_cp,
            second_best_cp: Some(second_best_cp),
            opponent_second_best_cp: Some(opponent_second_best_cp),
            best_uci: Some(&best_uci),
            previous_class: None,
        };
        let teacher = classify_move_legacy(&position, &played, &next, None, score);
        if teacher.class == CLASS_BOOK || is_book_position(&next) && rng.below(2) == 0 {
            continue;
        }
        let features = extract_features(&position, &played, &next, score);
        record(out, &features, teacher.class as u8, 1.0);
        written += 1;

        // Misses only exist after an earlier mistake/blunder, so sample that context explicitly.
        if rng.below(60) == 0 {
            let miss_before = (side_sign * rng.range(250, 600)).clamp(-900, 900);
            let miss_after = (miss_before - side_sign * rng.range(900, 2200)).clamp(-900, 900);
            let miss_score = MoveScore {
                before_cp: miss_before,
                after_cp: miss_after,
                second_best_cp: Some((miss_before - side_sign * rng.range(100, 400)).clamp(-900, 900)),
                opponent_second_best_cp: None,
                best_uci: Some(if best_uci == played_uci { "0000" } else { &best_uci }),
                previous_class: Some(checkmate::analysis::CLASS_BLUNDER),
            };
            let miss_teacher = classify_move_legacy(&position, &played, &next, None, miss_score);
            if miss_teacher.class != CLASS_BOOK {
                let f = extract_features(&position, &played, &next, miss_score);
                record(out, &f, miss_teacher.class as u8, 1.0);
                written += 1;
            }
        }

        // Catastrophic conversions that give the opponent a forced mate/winning attack
        // must be Blunders (not Misses) when no earlier mistake preceded them.
        if rng.below(24) == 0 {
            let collapse = MoveScore {
                before_cp: side_sign * rng.range(450, 900),
                after_cp: -side_sign * 9_000,
                second_best_cp: Some(side_sign * rng.range(150, 450)),
                opponent_second_best_cp: None,
                best_uci: Some(if best_uci == played_uci { "0000" } else { &best_uci }),
                previous_class: None,
            };
            let teacher = classify_move_legacy(&position, &played, &next, None, collapse);
            if teacher.class != CLASS_BOOK {
                let f = extract_features(&position, &played, &next, collapse);
                record(out, &f, teacher.class as u8, 1.0);
                written += 1;
            }
        }

        // Targeted sacrifice / tactical examples so the network sees Brilliant/Great/Tricky
        // decision regions much more often than random play produces.
        if written % 5 == 0 {
            let sacrifice = material_sacrifice_cp(&position, &played, None)
                .max(poisoned_piece_sacrifice_cp(&position, &played, &next));
            if sacrifice >= 200 && !position.is_check() && played.role() != shakmaty::Role::Pawn {
                let sac_score = MoveScore {
                    before_cp,
                    after_cp: before_cp,
                    second_best_cp: Some((before_cp - side_sign * rng.range(30, 400)).clamp(-1000, 1000)),
                    opponent_second_best_cp: Some(opponent_second_best_cp),
                    best_uci: Some(&played_uci),
                    previous_class: None,
                };
                let sac_teacher = classify_move_legacy(&position, &played, &next, None, sac_score);
                if sac_teacher.class != CLASS_BOOK {
                    let f = extract_features(&position, &played, &next, sac_score);
                    record(out, &f, sac_teacher.class as u8, 1.0);
                    written += 1;
                }
            }
        }
        if attempts > count * 20 {
            break;
        }
    }
    assert!(attempts <= count * 20);
}

fn opt_i32(text: &str) -> Option<i32> {
    (text != "-" && !text.is_empty()).then(|| text.parse().unwrap())
}

fn load_labels(out: &mut BufWriter<File>, path: &str) {
    let content = fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut count = 0usize;
    for (line_no, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        assert!(cols.len() >= 10, "{path}:{}: expected 10 columns", line_no + 1);
        let fen = cols[0];
        let uci = cols[1];
        let position: Chess = if fen == "startpos" {
            Chess::default()
        } else {
            shakmaty::fen::Fen::from_ascii(fen.as_bytes())
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap()
        };
        let movement = shakmaty::uci::UciMove::from_ascii(uci.as_bytes())
            .unwrap()
            .to_move(&position)
            .unwrap();
        let next = position.clone().play(&movement).unwrap();
        let before_cp = cols[2].parse().unwrap();
        let after_cp = cols[3].parse().unwrap();
        let second_best_cp = opt_i32(cols[4]);
        let opponent_second_best_cp = opt_i32(cols[5]);
        let best_uci = if cols[6] == "auto" { uci } else { cols[6] };
        let best_uci = (best_uci != "-").then_some(best_uci);
        let previous_class = opt_i32(cols[7]).map(|v| v as usize);
        let weight: f32 = cols[9].parse().unwrap();
        let score = MoveScore {
            before_cp,
            after_cp,
            second_best_cp,
            opponent_second_best_cp,
            best_uci,
            previous_class,
        };
        let label = if cols[8] == "teacher" {
            classify_move_legacy(&position, &movement, &next, None, score).class as u8
        } else {
            cols[8].parse().unwrap()
        };
        if label as usize == CLASS_BOOK {
            continue;
        }
        let features = extract_features(&position, &movement, &next, score);
        record(out, &features, label, weight);
        count += 1;
    }
    eprintln!("loaded {count} labeled rows from {path}");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(args.len() >= 4, "usage: gen_dataset <synthetic> <out.bin> [labels.csv...]");
    let synthetic: usize = args[1].parse().unwrap();
    let out_path = Path::new(&args[2]);
    let mut out = BufWriter::new(File::create(out_path).unwrap());
    out.write_all(b"DS01").unwrap();
    out.write_all(&0u32.to_le_bytes()).unwrap();

    let mut rng = Rng(0x5efa_1773_2026_1234);
    generate_synthetic(&mut out, synthetic, &mut rng);
    for path in &args[3..] {
        load_labels(&mut out, path);
    }
    out.flush().unwrap();
}
