//! Pure-Rust FP16 Tiny Neural Move Classifier (zero external ML dependencies).
//!
//! Architecture: `Input(820) -> Linear(1024) + LayerNorm + GELU -> 3x Residual
//! Block(LayerNorm -> Linear(160) + GELU -> Linear(1024) + skip) -> LayerNorm ->
//! Linear(11)`. Weights are little-endian IEEE binary16 in `data/classifier.bin`,
//! embedded through `include_bytes!` and decoded once on first forward pass.
//!
//! Features (820) are produced identically by `examples/gen_dataset.rs`, which
//! `scripts/train_classifier.py` invokes during training so inference and training
//! can never drift apart.

use crate::analysis::{
    best_grab, classify_move_legacy, material_drop, material_sacrifice_cp, move_loss,
    player_win_pct, poisoned_piece_sacrifice_cp, standing_grab, MoveScore,
    CLASS_BOOK, CLASS_COUNT, MULTIPV_TIE_CP,
};
use shakmaty::{Bitboard, CastlingMode, Chess, Color, Move, Position, Role, Square};

pub const INPUT_DIM: usize = 820;
pub const HIDDEN: usize = 1024;
pub const BOTTLENECK: usize = 160;
pub const BLOCKS: usize = 3;
pub const CLASSES: usize = CLASS_COUNT;
const HEADER_LEN: usize = 20;

const PARAM_COUNT: usize = HIDDEN * INPUT_DIM
    + HIDDEN
    + 2 * HIDDEN
    + BLOCKS * (2 * HIDDEN + BOTTLENECK * HIDDEN + BOTTLENECK + HIDDEN * BOTTLENECK + HIDDEN)
    + 2 * HIDDEN
    + CLASSES * HIDDEN
    + CLASSES;
const MODEL_BYTES: usize = HEADER_LEN + 2 * PARAM_COUNT;

static DATA: &[u8] = include_bytes!("../data/classifier.bin");

const _: () = assert!(DATA.len() == MODEL_BYTES, "classifier.bin size mismatch");

/// IEEE 754 binary16 -> binary32 without any external crate.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1f;
    let mant = u32::from(bits & 0x3ff);
    let value = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 113;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(value)
}

struct Reader {
    offset: usize,
}

impl Reader {
    fn new() -> Self {
        Self {
            offset: HEADER_LEN,
        }
    }

    fn floats(&mut self, len: usize, out: &mut [f32]) {
        let bytes = &DATA[self.offset..self.offset + len * 2];
        self.offset += len * 2;
        for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
    }
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn layer_norm(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for ((v, g), b) in x.iter_mut().zip(gamma).zip(beta) {
        *v = (*v - mean) * inv * g + b;
    }
}

fn linear(src: &[f32], weights: &[f32], bias: &[f32], out: &mut [f32]) {
    let cols = src.len();
    for (row, dst) in out.iter_mut().enumerate() {
        let w = &weights[row * cols..(row + 1) * cols];
        let mut sum = bias[row];
        for (a, b) in src.iter().zip(w) {
            sum += a * b;
        }
        *dst = sum;
    }
}

struct BlockWeights {
    gamma: Vec<f32>,
    beta: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

struct DecodedWeights {
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    in_gamma: Vec<f32>,
    in_beta: Vec<f32>,
    blocks: Vec<BlockWeights>,
    head_gamma: Vec<f32>,
    head_beta: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

fn decode(r: &mut Reader) -> DecodedWeights {
    assert_eq!(&DATA[..4], b"TCN1", "classifier.bin magic mismatch");
    for (offset, expected) in [
        (4, INPUT_DIM as u32),
        (8, HIDDEN as u32),
        (12, BOTTLENECK as u32),
        (16, CLASSES as u32),
    ] {
        let value = u32::from_le_bytes(DATA[offset..offset + 4].try_into().unwrap());
        assert_eq!(value, expected, "classifier.bin header dimensions mismatch");
    }
    let mut floats = |len: usize| {
        let mut buf = vec![0.0; len];
        r.floats(len, &mut buf);
        buf
    };
    let in_w = floats(HIDDEN * INPUT_DIM);
    let in_b = floats(HIDDEN);
    let in_gamma = floats(HIDDEN);
    let in_beta = floats(HIDDEN);
    let mut blocks = Vec::with_capacity(BLOCKS);
    for _ in 0..BLOCKS {
        blocks.push(BlockWeights {
            gamma: floats(HIDDEN),
            beta: floats(HIDDEN),
            w1: floats(BOTTLENECK * HIDDEN),
            b1: floats(BOTTLENECK),
            w2: floats(HIDDEN * BOTTLENECK),
            b2: floats(HIDDEN),
        });
    }
    let head_gamma = floats(HIDDEN);
    let head_beta = floats(HIDDEN);
    let head_w = floats(CLASSES * HIDDEN);
    let head_b = floats(CLASSES);
    assert_eq!(r.offset, DATA.len());
    DecodedWeights {
        in_w,
        in_b,
        in_gamma,
        in_beta,
        blocks,
        head_gamma,
        head_beta,
        head_w,
        head_b,
    }
}

use std::sync::OnceLock;
static WEIGHTS: OnceLock<DecodedWeights> = OnceLock::new();

/// Full forward pass of the embedded network, returning 11 class logits.
pub fn logits(features: &[f32; INPUT_DIM]) -> [f32; CLASSES] {
    let w = WEIGHTS.get_or_init(|| decode(&mut Reader::new()));
    let mut x = vec![0.0; HIDDEN];
    linear(features, &w.in_w, &w.in_b, &mut x);
    layer_norm(&mut x, &w.in_gamma, &w.in_beta);
    for v in &mut x {
        *v = gelu(*v);
    }
    let mut mid = vec![0.0; BOTTLENECK];
    let mut skip = vec![0.0; HIDDEN];
    for block in &w.blocks {
        layer_norm(&mut x, &block.gamma, &block.beta);
        linear(&x, &block.w1, &block.b1, &mut mid);
        for v in &mut mid {
            *v = gelu(*v);
        }
        linear(&mid, &block.w2, &block.b2, &mut skip);
        for (v, s) in x.iter_mut().zip(&skip) {
            *v += s;
        }
    }
    layer_norm(&mut x, &w.head_gamma, &w.head_beta);
    let mut out = [0.0; CLASSES];
    linear(&x, &w.head_w, &w.head_b, &mut out);
    out
}

pub fn predict(features: &[f32; INPUT_DIM]) -> usize {
    let logits = logits(features);
    let mut best = 0;
    for class in 1..CLASSES {
        if logits[class] > logits[best] {
            best = class;
        }
    }
    best
}

#[inline]
fn unit(x: f64) -> f32 {
    x.clamp(-1.0, 1.0) as f32
}

fn king_ring(board: &shakmaty::Board, color: Color) -> f32 {
    let Some(king) = (board.kings() & board.by_color(color)).first() else {
        return 0.0;
    };
    let center = Bitboard::from_square(king);
    let mut ring = Bitboard::EMPTY;
    for offset in [
        -9, -8, -7, -1, 1, 7, 8, 9,
    ] {
        ring = ring.with_const(center.shift(offset));
    }
    let file_a = Bitboard::from_file(shakmaty::File::A);
    let file_h = Bitboard::from_file(shakmaty::File::H);
    let rank_1 = Bitboard::from_rank(shakmaty::Rank::First);
    let rank_8 = Bitboard::from_rank(shakmaty::Rank::Eighth);
    let edges = file_a | file_h | rank_1 | rank_8;
    let ring = (ring & !edges) & !center;
    ((ring & board.attacks_to(king, !color, board.occupied())).count() as f32 / 8.0).min(1.0)
}

/// Builds the exact 820-dimensional feature vector from a chess position and engine signals.
/// First 768 features are 12 side-to-move-relative piece planes; the trailing 52 are normalized
/// tactical and engine signals. `examples/gen_dataset.rs` calls this same function during
/// `scripts/train_classifier.py`, guaranteeing exact training/inference feature parity.
pub fn extract_features(
    position: &Chess,
    played: &Move,
    next: &Chess,
    score: MoveScore<'_>,
) -> [f32; INPUT_DIM] {
    // Training and inference both use the position-local features only (no prior move
    // dependency), so the embedded dataset and live classification can never diverge.
    let previous_move: Option<&Move> = None;
    let mut features = [0.0; INPUT_DIM];
    let side = position.turn();
    let board = position.board();
    let (ours, theirs) = (board.by_color(side), board.by_color(!side));
    let orient = |sq: Square| -> usize {
        let rank = if side == Color::White {
            sq.rank() as usize
        } else {
            7 - sq.rank() as usize
        };
        rank * 8 + sq.file() as usize
    };
    for (color_offset, bb) in [(0usize, ours), (6usize, theirs)] {
        for (role, plane) in [
            (Role::Pawn, 0),
            (Role::Knight, 1),
            (Role::Bishop, 2),
            (Role::Rook, 3),
            (Role::Queen, 4),
            (Role::King, 5),
        ] {
            for sq in bb & board.by_role(role) {
                features[(color_offset + plane) * 64 + orient(sq)] = 1.0;
            }
        }
    }

    let loss = move_loss(score.before_cp, score.after_cp, side);
    let played_uci = played.to_uci(CastlingMode::Standard).to_string();
    let best_move = score.best_uci == Some(played_uci.as_str());
    let close_second_best = score
        .second_best_cp
        .is_some_and(|cp| score.before_cp.abs_diff(cp) <= MULTIPV_TIE_CP as u32);
    let second_best_gap = score.second_best_cp.map(|cp| {
        (player_win_pct(f64::from(score.before_cp), side) - player_win_pct(f64::from(cp), side))
            .max(0.0)
    });
    let sacrifice = material_sacrifice_cp(position, played, previous_move).max(if best_move {
        poisoned_piece_sacrifice_cp(position, played, next)
    } else {
        0
    });
    let recapture = played.is_capture()
        && previous_move.is_some_and(|prev| prev.is_capture() && prev.to() == played.to());
    let forced_only_move = position.legal_moves().len() <= 1;
    let previous_was_blunder = matches!(
        score.previous_class,
        Some(crate::analysis::CLASS_MISTAKE | crate::analysis::CLASS_BLUNDER)
    );
    let sign = if side == Color::White { 1.0 } else { -1.0 };
    let material = |bb: Bitboard| {
        (bb & board.pawns()).count() as f64
            + 3.0 * (bb & board.knights()).count() as f64
            + 3.0 * (bb & board.bishops()).count() as f64
            + 5.0 * (bb & board.rooks()).count() as f64
            + 9.0 * (bb & board.queens()).count() as f64
    };
    let our_mat = material(ours);
    let opp_mat = material(theirs);
    let non_pawn = (board.occupied() & !board.pawns() & !board.kings()).count() as f64;
    let phase = (non_pawn / 30.0).clamp(0.0, 1.0);
    let alternative = score.second_best_cp.map_or(loss.before, |cp| {
        player_win_pct(f64::from(cp), side).min(loss.before)
    });
    let opp_second_gap = score.opponent_second_best_cp.map_or(0.0, |cp| {
        (player_win_pct(f64::from(score.after_cp), !side)
            - player_win_pct(f64::from(cp), !side))
            .max(0.0)
    });

    let mut t = [0.0f32; 52];
    t[0] = unit(loss.before / 100.0 - 0.5);
    t[1] = unit(loss.after / 100.0 - 0.5);
    t[2] = unit(loss.win_loss / 100.0);
    t[3] = unit(second_best_gap.unwrap_or(0.0) / 100.0);
    t[4] = unit(f64::from(sacrifice) / 1000.0);
    t[5] = f32::from(position.is_check());
    t[6] = f32::from(recapture);
    t[7] = f32::from(forced_only_move);
    t[8] = f32::from(previous_was_blunder);
    t[9] = unit(sign * (our_mat - opp_mat) / 20.0);
    t[10] = phase as f32;
    t[11] = f32::from(best_move);
    t[12] = f32::from(close_second_best);
    t[13] = f32::from(played.is_capture());
    t[14] = f32::from(played.promotion().is_some());
    t[15] = f32::from(played.role() == Role::King);
    t[16] = f32::from(played.role() == Role::Pawn);
    t[17] = crate::analysis::material_value(played.role()) as f32 / 9.0;
    t[18] = played
        .capture()
        .map_or(0.0, |r| crate::analysis::material_value(r) as f32 / 9.0);
    t[19] = unit(f64::from(score.before_cp) / 1000.0);
    t[20] = unit(f64::from(score.after_cp) / 1000.0);
    t[21] = unit(
        f64::from(score.before_cp - score.second_best_cp.unwrap_or(score.before_cp)) / 1000.0,
    );
    t[22] = unit(opp_second_gap / 100.0);
    t[23] = (position.legal_moves().len().min(40) as f32) / 40.0;
    t[24] = unit(alternative / 100.0 - 0.5);
    t[25] = unit(loss.after / 100.0 - 0.5);
    t[26] = unit(loss.before / 100.0 - 0.5);
    t[27] = unit(f64::from(material_drop(position, played, next)) / 1000.0);
    t[28] = unit(
        f64::from(if best_move {
            poisoned_piece_sacrifice_cp(position, played, next)
        } else {
            0
        }) / 1000.0,
    );
    t[29] = unit(f64::from(standing_grab(position)) / 1000.0);
    t[30] = unit(f64::from(best_grab(next)) / 1000.0);
    t[31] = f32::from(crate::analysis::is_book_position(next));
    t[32] = f32::from(!position.is_check());
    t[33] = f32::from(next.is_check());
    t[34] = f32::from(next.is_checkmate());
    t[35] = (board.by_color(side) & board.pawns()).count() as f32 / 8.0;
    t[36] = (board.by_color(side) & board.knights()).count() as f32 / 2.0;
    t[37] = (board.by_color(side) & board.bishops()).count() as f32 / 2.0;
    t[38] = (board.by_color(side) & board.rooks()).count() as f32 / 2.0;
    t[39] = (board.by_color(side) & board.queens()).count() as f32;
    t[40] = (board.by_color(!side) & board.pawns()).count() as f32 / 8.0;
    t[41] = (board.by_color(!side) & board.knights()).count() as f32 / 2.0;
    t[42] = (board.by_color(!side) & board.bishops()).count() as f32 / 2.0;
    t[43] = (board.by_color(!side) & board.rooks()).count() as f32 / 2.0;
    t[44] = (board.by_color(!side) & board.queens()).count() as f32;
    t[45] = king_ring(board, side);
    t[46] = king_ring(board, !side);
    t[47] = ((board.attacks_from(played.to()) & !board.by_color(side)).count() as f32 / 16.0).min(1.0);
    t[48] = played
        .from()
        .map_or(0.0, |from| {
            ((board.attacks_from(from) & !board.by_color(side)).count() as f32 / 16.0).min(1.0)
        });
    t[49] = (((Bitboard::CENTER & ours).count() as i32
        - (Bitboard::CENTER & theirs).count() as i32) as f32
        / 4.0)
        .clamp(-1.0, 1.0);
    t[50] = (position.fullmoves().get() as f32 / 80.0).min(1.0);
    t[51] = 1.0;
    features[768..].copy_from_slice(&t);
    features
}

/// Classifies a non-book move using the embedded FP16 network.
pub fn classify(
    position: &Chess,
    played: &Move,
    next: &Chess,
    previous_move: Option<&Move>,
    score: MoveScore<'_>,
) -> usize {
    let features = extract_features(position, played, next, score);
    let class = predict(&features);
    if class == CLASS_BOOK {
        classify_move_legacy(position, played, next, previous_move, score).class
    } else {
        class
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{BRILLIANT_MIN_SACRIFICE_CP, REVIEW_CONFIG, win_pct};
    use shakmaty::san::San;

    #[test]
    fn f16_decodes_ieee_half_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn embedded_model_produces_finite_logits() {
        let position = Chess::default();
        let movement = San::from_ascii(b"e4").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&movement).unwrap();
        let features = extract_features(
            &position,
            &movement,
            &next,
            MoveScore {
                before_cp: 0,
                after_cp: 0,
                second_best_cp: None,
                opponent_second_best_cp: None,
                best_uci: None,
                previous_class: None,
            },
        );
        assert!(features.iter().all(|f| f.is_finite()));
        let out = logits(&features);
        assert!(out.iter().all(|f| f.is_finite()));
        assert!(predict(&features) < CLASSES);
        assert_eq!(f64::from(BRILLIANT_MIN_SACRIFICE_CP), 200.0);
        assert_eq!(CLASS_BOOK, 5);
        assert_eq!(REVIEW_CONFIG.multipv, 2);
        assert_eq!(win_pct(0.0), 50.0);
    }
}
