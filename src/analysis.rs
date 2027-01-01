use shakmaty::{
    fen::Fen, uci::UciMove, Bitboard, CastlingMode, Chess, Color, EnPassantMode, FromSetup, Move,
    Position, Role, Square,
};
use std::str::FromStr;

pub const CLASS_BRILLIANT: usize = 0;
pub const CLASS_GREAT: usize = 1;
pub const CLASS_BEST: usize = 2;
pub const CLASS_EXCELLENT: usize = 3;
pub const CLASS_GOOD: usize = 4;
pub const CLASS_BOOK: usize = 5;
pub const CLASS_INACCURACY: usize = 6;
pub const CLASS_MISS: usize = 7;
pub const CLASS_MISTAKE: usize = 8;
pub const CLASS_BLUNDER: usize = 9;
pub const CLASS_TRICKY: usize = 10;
pub const CLASS_COUNT: usize = 11;

pub struct ReviewConfig {
    pub cp_win_scale: f64,
    pub mate_cp: i32,
    pub best_loss: f64,
    pub excellent_loss: f64,
    pub good_loss: f64,
    pub inaccuracy_loss: f64,
    /// Win% loss at or above this (35 points = 0.35 EP) is a Blunder unless it is only a
    /// positional drop; losses in [0.16, 0.35) stay Mistakes.
    pub mistake_loss: f64,
    /// Newly offered net material loss in centipawns that turns a move into a Blunder.
    pub blunder_material_drop_cp: i32,
    pub cp_clamp: f64,
    pub mate_floor_cp: f64,
    pub brilliant_material_loss: i32,
    pub brilliant_before_max: f64,
    pub brilliant_after_min: f64,
    /// Maximum expected-points loss for a Brilliant sacrifice (0.03 EP = 3 win% points).
    pub brilliant_max_ep_loss: f64,
    pub great_second_best_gap: f64,
    pub great_rescue_before_max: f64,
    pub great_rescue_after_min: f64,
    pub tricky_reply_gap: f64,
    pub forced_check_max_legal_moves: usize,
    pub miss_min_loss: f64,
    pub miss_before_min: f64,
    pub miss_after_max: f64,
    pub accuracy_scale: f64,
    pub accuracy_exponent: f64,
    pub accuracy_offset: f64,
    /// Balanced minimum per-move accuracy blended into the CAPS2 exponential.
    pub accuracy_floor: f64,
    /// Weight of the harmonic mean in game accuracy (the remainder is volatility-weighted).
    pub harmonic_weight: f64,
    pub harmonic_floor: f64,
    pub volatility_window_divisor: usize,
    pub volatility_window_min: usize,
    pub volatility_window_max: usize,
    pub volatility_weight_min: f64,
    pub volatility_weight_max: f64,
    pub quick_nodes: u64,
    pub deep_nodes: u64,
    pub multipv: u32,
}

pub const REVIEW_CONFIG: ReviewConfig = ReviewConfig {
    cp_win_scale: 0.00368208,
    mate_cp: 10_000,
    best_loss: 1.2,
    excellent_loss: 4.5,
    good_loss: 9.0,
    inaccuracy_loss: 16.0,
    mistake_loss: 35.0,
    blunder_material_drop_cp: 250,
    cp_clamp: 1000.0,
    mate_floor_cp: 9_000.0,
    brilliant_material_loss: 2,
    brilliant_before_max: 97.6,
    brilliant_after_min: 45.0,
    brilliant_max_ep_loss: 0.03,
    great_second_best_gap: 13.5,
    great_rescue_before_max: 45.0,
    great_rescue_after_min: 50.0,
    tricky_reply_gap: 10.0,
    forced_check_max_legal_moves: 2,
    miss_min_loss: 2.0,
    miss_before_min: 55.0,
    miss_after_max: 50.0,
    accuracy_scale: 103.1669,
    accuracy_exponent: 0.0475,
    accuracy_offset: 3.1669,
    accuracy_floor: 3.0,
    harmonic_weight: 0.45,
    harmonic_floor: 11.0,
    volatility_window_divisor: 10,
    volatility_window_min: 2,
    volatility_window_max: 8,
    volatility_weight_min: 0.5,
    volatility_weight_max: 6.0,
    quick_nodes: 400_000,
    deep_nodes: 2_000_000,
    multipv: 2,
};

const _: () = assert!(
    REVIEW_CONFIG.cp_win_scale > 0.0
        && REVIEW_CONFIG.mate_cp > 0
        && REVIEW_CONFIG.best_loss >= 0.0
        && REVIEW_CONFIG.best_loss < REVIEW_CONFIG.excellent_loss
        && REVIEW_CONFIG.excellent_loss < REVIEW_CONFIG.good_loss
        && REVIEW_CONFIG.good_loss < REVIEW_CONFIG.inaccuracy_loss
        && REVIEW_CONFIG.inaccuracy_loss < REVIEW_CONFIG.mistake_loss
        && REVIEW_CONFIG.blunder_material_drop_cp >= 200
        && REVIEW_CONFIG.cp_clamp > 0.0
        && REVIEW_CONFIG.mate_floor_cp > REVIEW_CONFIG.cp_clamp
        && REVIEW_CONFIG.mate_floor_cp < REVIEW_CONFIG.mate_cp as f64
        && REVIEW_CONFIG.brilliant_material_loss > 0
        && REVIEW_CONFIG.brilliant_before_max > REVIEW_CONFIG.brilliant_after_min
        && REVIEW_CONFIG.brilliant_after_min > 0.0
        && REVIEW_CONFIG.brilliant_max_ep_loss > 0.0
        && REVIEW_CONFIG.brilliant_max_ep_loss <= 0.03
        && REVIEW_CONFIG.great_second_best_gap >= 12.0
        && REVIEW_CONFIG.tricky_reply_gap > 0.0
        && REVIEW_CONFIG.great_rescue_before_max < 50.0
        && REVIEW_CONFIG.great_rescue_after_min >= 50.0
        && REVIEW_CONFIG.forced_check_max_legal_moves > 0
        && REVIEW_CONFIG.miss_min_loss > REVIEW_CONFIG.best_loss
        && REVIEW_CONFIG.miss_before_min > REVIEW_CONFIG.miss_after_max
        && REVIEW_CONFIG.accuracy_scale > REVIEW_CONFIG.accuracy_offset
        && REVIEW_CONFIG.accuracy_exponent > 0.0
        && REVIEW_CONFIG.accuracy_exponent <= 0.05
        && REVIEW_CONFIG.accuracy_floor >= 0.0
        && REVIEW_CONFIG.accuracy_floor < 50.0
        && REVIEW_CONFIG.harmonic_weight > 0.0
        && REVIEW_CONFIG.harmonic_weight <= 1.0
        && REVIEW_CONFIG.harmonic_floor > 0.0
        && REVIEW_CONFIG.volatility_window_divisor > 0
        && REVIEW_CONFIG.volatility_window_min > 0
        && REVIEW_CONFIG.volatility_window_min <= REVIEW_CONFIG.volatility_window_max
        && REVIEW_CONFIG.volatility_weight_min > 0.0
        && REVIEW_CONFIG.volatility_weight_min <= REVIEW_CONFIG.volatility_weight_max
        && REVIEW_CONFIG.quick_nodes >= 100_000
        && REVIEW_CONFIG.deep_nodes >= REVIEW_CONFIG.quick_nodes
        && REVIEW_CONFIG.multipv >= 2
);

pub const BRILLIANT_MIN_SACRIFICE_CP: i32 = REVIEW_CONFIG.brilliant_material_loss * 100;
const BRILLIANT_MIN_SECOND_BEST_GAP: f64 = 0.0;
pub const MULTIPV_TIE_CP: i32 = 15;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveLoss {
    pub before: f64,
    pub after: f64,
    pub win_loss: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MoveScore<'a> {
    /// All evaluation scores are centipawns from White's perspective.
    pub before_cp: i32,
    pub after_cp: i32,
    pub second_best_cp: Option<i32>,
    pub opponent_second_best_cp: Option<i32>,
    pub best_uci: Option<&'a str>,
    pub previous_class: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassifiedMove {
    pub class: usize,
    pub accuracy: f64,
    pub loss: MoveLoss,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opening {
    pub eco: &'static str,
    pub name: &'static str,
}

pub fn win_pct(cp: f64) -> f64 {
    if cp >= REVIEW_CONFIG.mate_floor_cp {
        return 100.0;
    }
    if cp <= -REVIEW_CONFIG.mate_floor_cp {
        return 0.0;
    }
    let cp = cp.clamp(-REVIEW_CONFIG.cp_clamp, REVIEW_CONFIG.cp_clamp);
    100.0 / (1.0 + (-REVIEW_CONFIG.cp_win_scale * cp).exp())
}

pub fn player_win_pct(cp: f64, color: Color) -> f64 {
    let white = win_pct(cp);
    if color == Color::White {
        white
    } else {
        100.0 - white
    }
}

pub fn move_loss(before_cp: i32, after_cp: i32, color: Color) -> MoveLoss {
    let before = player_win_pct(f64::from(before_cp), color);
    let after = player_win_pct(f64::from(after_cp), color);
    MoveLoss {
        before,
        after,
        win_loss: (before - after).max(0.0),
    }
}

/// Chess.com CAPS2-style move accuracy: exponential decay in expected-points loss with no
/// artificial floor, so scattered errors lower the game score realistically.
pub fn move_accuracy(win_loss: f64) -> f64 {
    let raw = REVIEW_CONFIG.accuracy_scale
        * (-REVIEW_CONFIG.accuracy_exponent * win_loss.max(0.0)).exp()
        - REVIEW_CONFIG.accuracy_offset;
    let floor = REVIEW_CONFIG.accuracy_floor;
    (floor + (1.0 - floor / 100.0) * raw).clamp(floor, 100.0)
}

/// Game accuracy for one side: blend of the volatility-weighted mean and the harmonic mean.
/// `wins`: White's win% for every position; `acc`: accuracy of move `i` (`wins[i] -> wins[i + 1]`).
pub fn game_accuracy(
    wins: &[f64],
    acc: &[Option<f64>],
    white_first: bool,
    white: bool,
) -> Option<f64> {
    let window = (wins.len() / REVIEW_CONFIG.volatility_window_divisor).clamp(
        REVIEW_CONFIG.volatility_window_min,
        REVIEW_CONFIG.volatility_window_max,
    );
    let (mut weighted, mut weights, mut inverse, mut count) = (0.0, 0.0, 0.0, 0usize);
    for (i, accuracy) in acc.iter().enumerate() {
        let Some(accuracy) = *accuracy else { continue };
        if i + 1 >= wins.len() || (i % 2 == 0) != (white_first == white) {
            continue;
        }
        let start = i
            .saturating_sub(window - 2)
            .min(wins.len().saturating_sub(window));
        let values = &wins[start..(start + window).min(wins.len())];
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let deviation = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / values.len() as f64)
            .sqrt()
            .clamp(
                REVIEW_CONFIG.volatility_weight_min,
                REVIEW_CONFIG.volatility_weight_max,
            );
        weighted += accuracy * deviation;
        weights += deviation;
        inverse += 1.0 / accuracy.max(REVIEW_CONFIG.harmonic_floor);
        count += 1;
    }
    (count > 0).then(|| {
        (1.0 - REVIEW_CONFIG.harmonic_weight) * (weighted / weights)
            + REVIEW_CONFIG.harmonic_weight * (count as f64 / inverse)
    })
}

/// Estimated game rating from accuracy, interpolated across Chess.com Game Review-style anchors.
/// Note: real Chess.com Game Rating also accounts for both players' ratings and game length.
pub fn estimated_rating(accuracy: f64) -> i32 {
    // v3.0.4 CAPS2 calibration: 58% -> 800, 62.6% -> 1350, 66.6% -> 1500, 78.6% -> 1750, 85% -> 1950.
    const ANCHORS: [(f64, f64); 10] = [
        (50.0, 400.0),
        (58.0, 800.0),
        (62.6, 1350.0),
        (66.6, 1500.0),
        (78.6, 1750.0),
        (85.0, 1950.0),
        (90.0, 2150.0),
        (95.0, 2600.0),
        (98.0, 2850.0),
        (100.0, 3100.0),
    ];
    if !accuracy.is_finite() {
        return ANCHORS[0].1 as i32;
    }
    let accuracy = accuracy.clamp(50.0, 100.0);
    let i = ANCHORS
        .iter()
        .position(|&(a, _)| accuracy <= a)
        .unwrap_or(ANCHORS.len() - 1)
        .max(1);
    let ((a0, r0), (a1, r1)) = (ANCHORS[i - 1], ANCHORS[i]);
    (r0 + (accuracy - a0) / (a1 - a0) * (r1 - r0)).round() as i32
}

pub fn classify_move(
    position: &Chess,
    played: &Move,
    next: &Chess,
    previous_move: Option<&Move>,
    score: MoveScore<'_>,
) -> ClassifiedMove {
    let mut result = classify_move_legacy(position, played, next, previous_move, score);
    // Preserve deterministic CAPS2 classes (including Great, Excellent, Good,
    // and Inaccuracy for intermediate non-best losses) so the NN cannot inflate
    // Best/Great or collapse the middle accuracy distribution to zero.
    // Also preserve pawn-move piece sacrifices (e.g. 30. h6!! leaving Rg5 poisoned),
    // because data/classifier.bin was trained when `played.role() != Role::Pawn` blocked them.
    if !matches!(
        result.class,
        CLASS_BOOK
            | CLASS_BEST
            | CLASS_GREAT
            | CLASS_EXCELLENT
            | CLASS_GOOD
            | CLASS_INACCURACY
            | CLASS_MISTAKE
            | CLASS_BLUNDER
            | CLASS_TRICKY
    ) && !(result.class == CLASS_BRILLIANT && played.role() == Role::Pawn)
    {
        let nn_class = crate::nn_classifier::classify(position, played, next, previous_move, score);
        if nn_class == CLASS_BRILLIANT && result.class != CLASS_BRILLIANT {
            return result;
        }
        result.class = nn_class;
    }
    let played_uci = played.to_uci(CastlingMode::Standard).to_string();
    result.class = downgrade_crushing_best(result.class, position.turn(), score, &played_uci);
    result
}

/// Mate distance in plies for the mover, derived from Stockfish's `10000 - distance` encoding.
/// `None` means the position is not a forced mate for the mover (or the opponent mates).
fn mate_distance(cp: i32, side: Color) -> Option<i32> {
    if cp.abs() < REVIEW_CONFIG.mate_floor_cp as i32 {
        return None;
    }
    let mover_mating = (cp > 0) == (side == Color::White);
    mover_mating.then(|| REVIEW_CONFIG.mate_cp - cp.abs())
}

/// In crushing or forced-mate positions the win% curve saturates, so non-best moves can show
/// near-zero `win_loss` and pile up as `★ Best`. Demote any non-best move that spends a tempo
/// without shortening a forced mate or concedes at least 15cp to `Excellent` (or `Good` for
/// larger deviations), matching Chess.com's Best vs Excellent distribution.
fn downgrade_crushing_best(
    class: usize,
    side: Color,
    score: MoveScore<'_>,
    played_uci: &str,
) -> usize {
    if class != CLASS_BEST || score.best_uci == Some(played_uci) {
        return class;
    }
    let mate_before = mate_distance(score.before_cp, side);
    if score.before_cp.abs() < 600 && mate_before.is_none() {
        return class;
    }
    let sign = if side == Color::White { 1 } else { -1 };
    let cp_loss = (i64::from(score.before_cp) - i64::from(score.after_cp)) * sign;
    let mate_after = mate_distance(score.after_cp, side);
    // In a forced mate, the fastest move reduces mate distance by one ply; any other move
    // that fails to shorten it (including an equal distance) wasted a tempo.
    let wasted_mate_tempo = match (mate_before, mate_after) {
        (Some(before), Some(after)) => after >= before,
        (Some(_), None) => true,
        _ => false,
    };
    if !wasted_mate_tempo && cp_loss < 15 {
        return class;
    }
    let large_deviation = cp_loss >= 180
        || matches!(
            (mate_before, mate_after),
            (Some(before), Some(after))
                if after > before + 4 || (before <= 6 && after > before + 2)
        );
    if large_deviation {
        CLASS_GOOD
    } else {
        CLASS_EXCELLENT
    }
}

/// Rule-based teacher used to generate the synthetic training data and as a Book/NaN fallback.
pub fn classify_move_legacy(
    position: &Chess,
    played: &Move,
    next: &Chess,
    previous_move: Option<&Move>,
    score: MoveScore<'_>,
) -> ClassifiedMove {
    let side = position.turn();
    let played_uci = played.to_uci(CastlingMode::Standard).to_string();
    let best_move = score.best_uci == Some(played_uci.as_str());
    let mut loss = move_loss(score.before_cp, score.after_cp, side);
    if best_move {
        loss.win_loss = 0.0; // Ignore horizon noise only for the engine's best move.
    }
    let best = best_move || loss.win_loss <= REVIEW_CONFIG.best_loss;
    let second_best_gap = score.second_best_cp.map(|cp| {
        (player_win_pct(f64::from(score.before_cp), side) - player_win_pct(f64::from(cp), side))
            .max(0.0)
    });
    let recapture = played.is_capture()
        && previous_move
            .is_some_and(|previous| previous.is_capture() && previous.to() == played.to());
    let forced_check = next.is_check()
        && position.legal_moves().len() <= REVIEW_CONFIG.forced_check_max_legal_moves;
    let in_book = score.previous_class.is_none_or(|class| class == CLASS_BOOK);
    let book = in_book && is_book_position(next);
    // win% if the best move had not been found: must not already be won
    let alternative = score.second_best_cp.map_or(loss.before, |cp| {
        player_win_pct(f64::from(cp), side).min(loss.before)
    });

    let material_sacrifice =
        material_sacrifice_cp(position, played, previous_move).max(if best_move || loss.win_loss <= 0.1 {
            poisoned_piece_sacrifice_cp(position, played, &next)
        } else {
            0
        });
    let forced_single_move_escape = position.legal_moves().len() <= 1;
    let class = if book {
        CLASS_BOOK
    } else if (best_move || loss.win_loss <= 0.1)
        && second_best_gap.is_none_or(|gap| gap >= BRILLIANT_MIN_SECOND_BEST_GAP)
        && material_sacrifice >= BRILLIANT_MIN_SACRIFICE_CP
        && !position.is_check()
        && !forced_single_move_escape
        && alternative <= 99.9
        && loss.after > REVIEW_CONFIG.brilliant_after_min
        && loss.win_loss <= REVIEW_CONFIG.brilliant_max_ep_loss * 100.0
    {
        CLASS_BRILLIANT
    } else if score
        .previous_class
        .is_some_and(|class| matches!(class, CLASS_MISTAKE | CLASS_BLUNDER))
        && !best
        && loss.win_loss >= REVIEW_CONFIG.miss_min_loss
        && loss.before >= REVIEW_CONFIG.miss_before_min
        && loss.after <= REVIEW_CONFIG.miss_after_max
    {
        CLASS_MISS
    } else if best_move
        && !recapture
        && !forced_check
        && second_best_gap.is_some_and(|gap| gap >= REVIEW_CONFIG.great_second_best_gap)
    {
        CLASS_GREAT
    } else if best {
        CLASS_BEST
    } else {
        let after_cp_for_mover =
            i64::from(score.after_cp) * if side == Color::White { 1 } else { -1 };
        let still_crushing = loss.after >= 82.0
            || (mate_distance(score.before_cp, side).is_some() && after_cp_for_mover >= 450);
        let material_blunder = !still_crushing
            && loss.win_loss >= 20.0
            && material_drop(position, played, &next) >= REVIEW_CONFIG.blunder_material_drop_cp;
        if loss.win_loss <= REVIEW_CONFIG.excellent_loss {
            CLASS_EXCELLENT
        } else if loss.win_loss <= REVIEW_CONFIG.good_loss {
            CLASS_GOOD
        } else if loss.win_loss <= REVIEW_CONFIG.inaccuracy_loss {
            CLASS_INACCURACY
        } else if !still_crushing
            && (loss.win_loss >= REVIEW_CONFIG.mistake_loss || material_blunder)
        {
            CLASS_BLUNDER
        } else {
            CLASS_MISTAKE
        }
    };

    // `!? Tricky`: a still-playable move (best_loss..=15 win% loss, so the game is not decided
    // yet) that the engine does not play itself but that sets up a tactical threat or fork the
    // opponent has to defend precisely, e.g. `7. Nb5` threatening `Nxc7+` against the king side.
    // The floor is `best_loss` (1.2), not 3.0, so a live Stockfish `7. Nb5` scoring 1.2..3.0
    // win% loss stays in the Excellent band and still gets `!?` instead of losing it to `8. Ne5`.
    let class = if matches!(class, CLASS_EXCELLENT | CLASS_GOOD | CLASS_INACCURACY)
        && (REVIEW_CONFIG.best_loss..=15.0).contains(&loss.win_loss)
        && is_tricky(
            position,
            played,
            previous_move,
            score.best_uci,
            score.after_cp,
            score.opponent_second_best_cp,
        ) {
        CLASS_TRICKY
    } else {
        class
    };

    ClassifiedMove {
        class,
        accuracy: if book {
            100.0
        } else {
            move_accuracy(loss.win_loss)
        },
        loss,
    }
}

pub fn material_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

pub fn static_exchange(position: &Chess, square: Square) -> i32 {
    let Some(capture) = position
        .legal_moves()
        .into_iter()
        .filter(|movement| movement.to() == square && movement.is_capture())
        .min_by_key(|movement| material_value(movement.role()))
    else {
        return 0;
    };
    let Ok(next) = position.clone().play(&capture) else {
        return 0;
    };
    (capture.capture().map_or(0, material_value) - static_exchange(&next, square)).max(0)
}

/// Most material the side to move nets by capturing a piece (pawns and king excluded as victims).
pub fn best_grab(position: &Chess) -> i32 {
    let board = position.board();
    (board.by_color(!position.turn()))
        .into_iter()
        .filter(|&square| !matches!(board.role_at(square), Some(Role::Pawn | Role::King)))
        .map(|square| static_exchange(position, square))
        .max()
        .unwrap_or(0)
}

fn flip_turn(position: &Chess) -> Option<Chess> {
    let fen = Fen::from_position(position.clone(), EnPassantMode::Legal).to_string();
    let mut parts: Vec<&str> = fen.split(' ').collect();
    if parts.len() < 4 {
        return None;
    }
    parts[1] = if parts[1] == "w" { "b" } else { "w" };
    parts[3] = "-";
    Fen::from_ascii(parts.join(" ").as_bytes())
        .ok()
        .and_then(|fen| fen.into_position::<Chess>(CastlingMode::Standard).ok())
}

/// `position` with the other side to move: what the opponent could already grab before our move.
pub fn standing_grab(position: &Chess) -> i32 {
    flip_turn(position).map_or(0, |flipped| best_grab(&flipped))
}

/// Net piece material the opponent gains because of `movement`, in centipawns: what they can
/// newly take after the move, minus what they could already take and minus what we captured.
pub fn material_drop(position: &Chess, movement: &Move, next: &Chess) -> i32 {
    let target = movement.to();
    let moved_val = material_value(movement.role());
    let loss_on_target = capture_see(moved_val, target, next).max(0);
    let captured = movement.capture().map_or(0, material_value);
    let offered = loss_on_target.min(moved_val).saturating_sub(standing_grab(position)).saturating_sub(captured);
    100 * offered
}

/// A real piece sacrifice: the move offers the opponent a knight/bishop/rook/queen worth at
/// least `brilliant_material_loss` points net of what the move itself captured and of what the
/// opponent could already take. Leaving another piece en prise while giving check or moving an
/// attacked piece (e.g. Traxler `8... Nf6` leaving the h8 rook hanging) also counts. Pawn grabs,
/// recaptures, check escapes, promotions and king moves never count.
pub fn is_material_sacrifice(
    position: &Chess,
    movement: &Move,
    previous_move: Option<&Move>,
) -> bool {
    material_sacrifice_cp(position, movement, previous_move)
        >= REVIEW_CONFIG.brilliant_material_loss * 100
}

pub fn material_sacrifice_cp(position: &Chess, movement: &Move, previous_move: Option<&Move>) -> i32 {
    let Some((from, target, promotion)) = normal_move(movement) else {
        return 0;
    };
    if movement.role() == Role::King
        || promotion.is_some()
        || position.is_check()
        || previous_move.is_some_and(|previous| {
            previous.is_capture() && previous.to() == target && movement.is_capture()
        })
    {
        return 0;
    }
    let Ok(next) = position.clone().play(movement) else {
        return 0;
    };
    let offered = best_grab(&next);
    let standing_before = standing_grab(position);
    // A check forces the reply, and moving an attacked piece while leaving at least as much
    // material hanging (counter-sacrifice / ignoring a threat, e.g. Traxler 8... Nf6) shouldn't
    // be cancelled out by `standing_grab`. Simple retreats out of a fork that reduce the
    // opponent's capture gain (e.g. 6. Bd3 allowing 6... dxe4 7. Bxe4) are not sacrifices.
    let moved_piece_attacked = !position
        .board()
        .attacks_to(from, !position.turn(), position.board().occupied())
        .is_empty();
    let standing = if next.is_check() || (moved_piece_attacked && offered >= standing_before) {
        0
    } else {
        standing_before
    };
    let already = standing.max(movement.capture().map_or(0, material_value));
    (offered - already).max(0) * 100
}

/// Value of a non-pawn piece deliberately left capturable by a lower-value piece.
pub fn poisoned_piece_sacrifice_cp(position: &Chess, movement: &Move, next: &Chess) -> i32 {
    if let Some(captured) = movement.capture() {
        let captured_value = material_value(captured);
        let moved_value = material_value(movement.role());
        if captured_value >= moved_value || capture_see(captured_value, movement.to(), next) >= 0 {
            return 0;
        }
    }
    let captured_value = movement.capture().map_or(0, material_value);
    let opponent = !position.turn();
    let moved_piece_attacked = movement.from().is_some_and(|from| {
        !position
            .board()
            .attacks_to(from, opponent, position.board().occupied())
            .is_empty()
    });
    let flipped_before = moved_piece_attacked.then(|| flip_turn(position)).flatten();
    let board = next.board();
    (board.by_color(position.turn()) & !board.pawns() & !board.kings())
        .into_iter()
        .filter_map(|square| {
            let victim = material_value(board.role_at(square)?);
            let attacker = cheapest_capture_role(next, square)?;
            if !is_square_attacked(next, square, opponent)
                || victim - material_value(attacker) < REVIEW_CONFIG.brilliant_material_loss
            {
                return None;
            }
            // Retreating an attacked piece while reducing the opponent's static exchange gain on
            // an already-attacked piece (e.g. 6. Bd3 defending e4 against 6... dxe4 7. Bxe4) is a
            // fork escape / trade, not a poisoned-piece sacrifice.
            if let Some(before) = flipped_before.as_ref() {
                if is_square_attacked(before, square, opponent)
                    && static_exchange(next, square) < static_exchange(before, square)
                {
                    return None;
                }
            }
            Some((victim - captured_value).max(0) * 100)
        })
        .max()
        .unwrap_or(0)
}

/// Whether `square` is attacked by `by` and can actually be captured (pinned attackers don't).
fn is_square_attacked(position: &Chess, square: Square, by: Color) -> bool {
    position.turn() == by
        && !position
            .board()
            .attacks_to(square, by, position.board().occupied())
            .is_empty()
        && position
            .legal_moves()
            .iter()
            .any(|movement| movement.to() == square && movement.is_capture())
}

fn cheapest_capture_role(position: &Chess, square: Square) -> Option<Role> {
    position
        .legal_moves()
        .iter()
        .filter(|movement| movement.to() == square && movement.is_capture())
        .map(|movement| movement.role())
        .min_by_key(|&role| material_value(role))
}

/// Static exchange evaluation of `movement`'s capture on its destination square from the
/// mover's perspective. Negative means the move genuinely loses material (a sacrifice).
pub fn capture_see(captured_value: i32, target: Square, next: &Chess) -> i32 {
    captured_value - static_exchange(next, target)
}

/// chess.com "Tricky" threat: a sacrifice, a mate threat or a fork (a check counts as a target).
/// A quiet move also qualifies when it loads the same tactical shot for our next move, so the
/// opponent has to find the single best defence (e.g. `7. Nb5`, threatening `Nxc7+` against the
/// king side). Retreats, promotions and recaptures never count.
fn is_threat(position: &Chess, movement: &Move, previous_move: Option<&Move>) -> bool {
    let Some((from, to, _)) = normal_move(movement) else {
        return false;
    };
    let me = position.turn();
    if !is_threat_candidate(movement, previous_move, from, to, me) {
        return false;
    }
    let Ok(next) = position.clone().play(movement) else {
        return false;
    };
    is_direct_threat(position, movement, previous_move, to, me, &next)
        || is_pending_threat(position, &next, me)
}

/// Retreats, promotions and recaptures are never threats, neither directly nor as a set-up.
fn is_threat_candidate(
    movement: &Move,
    previous_move: Option<&Move>,
    from: Square,
    to: Square,
    me: Color,
) -> bool {
    let back = |square: Square| {
        if me == Color::White {
            square.rank() as i32
        } else {
            7 - square.rank() as i32
        }
    };
    let recapture = movement.is_capture()
        && previous_move.is_some_and(|previous| previous.is_capture() && previous.to() == to);
    movement.promotion().is_none() && !recapture && (movement.is_capture() || back(to) >= back(from))
}

/// The move itself sacrifices, forks (a check counts as a target) or forces mate in one.
fn is_direct_threat(
    position: &Chess,
    movement: &Move,
    previous_move: Option<&Move>,
    to: Square,
    me: Color,
    next: &Chess,
) -> bool {
    if is_material_sacrifice(position, movement, previous_move) {
        return true;
    }
    let (board, occupied) = (next.board(), next.board().occupied());
    let targets = (board.attacks_from(to) & board.by_color(!me))
        .into_iter()
        .filter(|&square| {
            let role = board.role_at(square).unwrap();
            role != Role::King
                && (material_value(role) > material_value(movement.role())
                    || (board.attacks_to(square, !me, occupied) & !Bitboard::from_square(square))
                        .is_empty())
        })
        .count();
    if targets + usize::from(next.is_check()) >= 2 {
        return true;
    }
    if next.is_check() || has_mate_in_one(position) {
        return false;
    }
    let mut setup = next.clone().into_setup(EnPassantMode::Legal);
    (setup.turn, setup.ep_square) = (me, None);
    Chess::from_setup(setup, CastlingMode::Standard).is_ok_and(|passed| has_mate_in_one(&passed))
}

/// Whether our side would already threaten a fork or a sacrifice if the opponent answered with
/// anything but the single best defence: the tactical shot lands on our following move instead
/// (e.g. `7. Nb5` setting up `Nxc7+`). A shot that was already playable before the move does not
/// count — the move has to set it up.
fn is_pending_threat(position: &Chess, next: &Chess, me: Color) -> bool {
    if next.is_check() {
        return false;
    }
    let mut setup = next.clone().into_setup(EnPassantMode::Legal);
    (setup.turn, setup.ep_square) = (me, None);
    Chess::from_setup(setup, CastlingMode::Standard).is_ok_and(|attacking| {
        let already = position.legal_moves();
        attacking.legal_moves().iter().any(|movement| {
            let Some((from, to, _)) = normal_move(movement) else {
                return false;
            };
            if !is_threat_candidate(movement, None, from, to, me) {
                return false;
            }
            // The tactical shot has to be new: our move must enable it.
            if already.iter().any(|old| {
                old.from() == Some(from) && old.to() == to && old.promotion() == movement.promotion()
            }) {
                return false;
            }
            attacking.clone().play(movement).is_ok_and(|after| {
                is_direct_threat(&attacking, movement, None, to, me, &after)
            })
        })
    })
}

fn has_mate_in_one(position: &Chess) -> bool {
    position.legal_moves().iter().any(|movement| {
        position
            .clone()
            .play(movement)
            .is_ok_and(|next| next.is_checkmate())
    })
}

/// Tricky: the move is a threat and the engine's best move is not.
fn is_tricky(
    position: &Chess,
    movement: &Move,
    previous_move: Option<&Move>,
    best_uci: Option<&str>,
    after_cp: i32,
    opponent_second_best_cp: Option<i32>,
) -> bool {
    let opponent = !position.turn();
    let only_one_good_reply = opponent_second_best_cp.is_some_and(|second| {
        (player_win_pct(f64::from(after_cp), opponent)
            - player_win_pct(f64::from(second), opponent))
        .max(0.0)
            >= REVIEW_CONFIG.tricky_reply_gap
    });
    only_one_good_reply
        && is_threat(position, movement, previous_move)
        && !best_uci
            .and_then(|uci| UciMove::from_str(uci).ok())
            .and_then(|uci| uci.to_move(position).ok())
            .is_some_and(|best| is_threat(position, &best, previous_move))
}

fn normal_move(movement: &Move) -> Option<(Square, Square, Option<Role>)> {
    match movement.to_uci(CastlingMode::Standard) {
        UciMove::Normal {
            from,
            to,
            promotion,
        } => Some((from, to, promotion)),
        _ => None,
    }
}

pub fn opening_position_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

fn position_key(position: &Chess) -> String {
    opening_position_key(&Fen::from_position(position.clone(), EnPassantMode::Legal).to_string())
}

fn position_hash(key: &str) -> u64 {
    key.bytes().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn opening_index(position: &Chess) -> Option<u16> {
    static DATA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/openings.bin"));
    let count = u32::from_le_bytes(DATA.get(..4)?.try_into().ok()?) as usize;
    let entries_start = 6usize;
    let entry_size = 10usize;
    let hash = position_hash(&position_key(position));
    let mut left = 0usize;
    let mut right = count;
    while left < right {
        let middle = left + (right - left) / 2;
        let at = entries_start + middle * entry_size;
        let found = u64::from_le_bytes(DATA.get(at..at + 8)?.try_into().ok()?);
        match found.cmp(&hash) {
            std::cmp::Ordering::Less => left = middle + 1,
            std::cmp::Ordering::Greater => right = middle,
            std::cmp::Ordering::Equal => {
                return Some(u16::from_le_bytes(
                    DATA.get(at + 8..at + 10)?.try_into().ok()?,
                ));
            }
        }
    }
    None
}

pub fn is_book_position(position: &Chess) -> bool {
    opening_index(position).is_some()
}

pub fn lookup_opening(position: &Chess) -> Option<Opening> {
    static DATA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/openings.bin"));
    let metadata = usize::from(opening_index(position)?);
    if metadata == usize::from(u16::MAX) {
        return None;
    }
    let count = u32::from_le_bytes(DATA.get(..4)?.try_into().ok()?) as usize;
    let metadata_count = u16::from_le_bytes(DATA.get(4..6)?.try_into().ok()?) as usize;
    if metadata >= metadata_count {
        return None;
    }
    let offsets_start = 6usize.checked_add(count.checked_mul(10)?)?;
    let metadata_start = offsets_start.checked_add(metadata_count.checked_mul(4)?)?;
    if metadata_start > DATA.len() {
        return None;
    }
    let offset_at = offsets_start + metadata * 4;
    let record = metadata_start.checked_add(u32::from_le_bytes(
        DATA.get(offset_at..offset_at + 4)?.try_into().ok()?,
    ) as usize)?;
    let eco = std::str::from_utf8(DATA.get(record..record + 3)?).ok()?;
    let name_len = u16::from_le_bytes(DATA.get(record + 3..record + 5)?.try_into().ok()?) as usize;
    let name = std::str::from_utf8(DATA.get(record + 5..record + 5 + name_len)?).ok()?;
    Some(Opening { eco, name })
}

pub fn opening_for_game(positions: &[Chess]) -> Option<Opening> {
    positions.iter().rev().find_map(lookup_opening)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::san::San;

    fn position(moves: &[&str]) -> Chess {
        moves.iter().fold(Chess::default(), |position, san| {
            let movement = San::from_ascii(san.as_bytes())
                .unwrap()
                .to_move(&position)
                .unwrap();
            position.play(&movement).unwrap()
        })
    }

    fn classified(before: f64, after: f64) -> usize {
        let position: Chess = Fen::from_ascii(b"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"e3").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&movement).unwrap();
        let before_cp =
            ((before / (100.0 - before)).ln() / REVIEW_CONFIG.cp_win_scale).round() as i32;
        let after_cp = ((after / (100.0 - after)).ln() / REVIEW_CONFIG.cp_win_scale).round() as i32;
        classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp,
                after_cp,
                second_best_cp: None,
                opponent_second_best_cp: None,
                best_uci: None,
                previous_class: None,
            },
        )
        .class
    }

    fn snapshot(
        pgn: &str,
        evaluations: &[i32],
        best_moves: &[Option<&str>],
    ) -> ([usize; CLASS_COUNT], [f64; 2]) {
        let mut positions = vec![Chess::default()];
        let mut moves = Vec::new();
        for token in pgn.split_whitespace() {
            let san = token.trim_start_matches(|ch: char| ch.is_ascii_digit() || ch == '.');
            if san.is_empty() || matches!(san, "*" | "1-0" | "0-1" | "1/2-1/2") {
                continue;
            }
            let movement = San::from_ascii(san.as_bytes())
                .unwrap()
                .to_move(positions.last().unwrap())
                .unwrap();
            let next = positions.last().unwrap().clone().play(&movement).unwrap();
            moves.push(movement);
            positions.push(next);
        }
        assert_eq!(evaluations.len(), positions.len());
        assert_eq!(best_moves.len(), moves.len());

        let mut counts = [0; CLASS_COUNT];
        let mut acc = Vec::new();
        let mut classes = Vec::new();
        for (index, movement) in moves.iter().enumerate() {
            let classified = classify_move(
                &positions[index],
                movement,
                &positions[index + 1],
                index.checked_sub(1).map(|previous| &moves[previous]),
                MoveScore {
                    before_cp: evaluations[index],
                    after_cp: evaluations[index + 1],
                    second_best_cp: None,
                    opponent_second_best_cp: None,
                    best_uci: best_moves[index],
                    previous_class: index.checked_sub(1).map(|previous| classes[previous]),
                },
            );
            counts[classified.class] += 1;
            acc.push(Some(classified.accuracy));
            classes.push(classified.class);
        }
        let wins: Vec<f64> = evaluations
            .iter()
            .map(|&cp| win_pct(f64::from(cp)))
            .collect();
        (
            counts,
            [true, false].map(|white| game_accuracy(&wins, &acc, true, white).unwrap_or(0.0)),
        )
    }

    #[test]
    fn win_percentage_and_side_perspective_handle_mates() {
        assert_eq!(win_pct(0.0), 50.0);
        assert_eq!(win_pct(10_000.0), 100.0);
        assert_eq!(win_pct(-10_000.0), 0.0);
        assert_eq!(player_win_pct(250.0, Color::Black), 100.0 - win_pct(250.0));
        assert!(move_loss(400, 0, Color::White).win_loss > 30.0);
        assert!(move_loss(-400, 0, Color::Black).win_loss > 30.0);
        assert_eq!(move_loss(0, 400, Color::White).win_loss, 0.0);
    }

    #[test]
    fn classification_thresholds_are_configured() {
        assert_eq!(classified(50.0, 50.0), CLASS_BEST);
        assert_eq!(classified(50.0, 48.8), CLASS_BEST); // 1.2% <= 1.2%
        assert_eq!(classified(50.0, 48.7), CLASS_EXCELLENT); // 1.3%
        assert_eq!(classified(50.0, 45.6), CLASS_EXCELLENT); // 4.4%
        assert_eq!(classified(50.0, 45.4), CLASS_GOOD); // 4.6%
        assert_eq!(classified(50.0, 41.1), CLASS_GOOD); // 8.9%
        assert_eq!(classified(50.0, 40.9), CLASS_INACCURACY); // 9.1%
        assert_eq!(classified(50.0, 34.1), CLASS_INACCURACY); // 15.9%
        assert_eq!(classified(50.0, 33.9), CLASS_MISTAKE); // 16.1%
        assert_eq!(classified(50.0, 20.1), CLASS_MISTAKE); // 29.9%
        assert_eq!(classified(50.0, 15.0), CLASS_MISTAKE); // 34.996% < 35.0%
        assert_eq!(classified(50.0, 14.9), CLASS_BLUNDER); // 35.1%
    }

    #[test]
    fn positional_errors_stay_mistakes_while_material_losses_are_blunders() {
        let classify_fen = |fen: &str, san: &str, before_cp: i32, after_cp: i32| {
            let position: Chess = Fen::from_ascii(fen.as_bytes())
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            let movement = San::from_ascii(san.as_bytes())
                .unwrap()
                .to_move(&position)
                .unwrap();
            let next = position.clone().play(&movement).unwrap();
            classify_move(
                &position,
                &movement,
                &next,
                None,
                MoveScore {
                    before_cp,
                    after_cp,
                    second_best_cp: None,
                    opponent_second_best_cp: None,
                    best_uci: None,
                    previous_class: None,
                },
            )
        };

        // 14. Be3 blocks the ...Bxd4+ check ray; the ~12.0 win% drop (+0.6 -> -0.7)
        // falls in the v3.0.2 Inaccuracy band (9.0 < loss <= 16.0).
        assert_eq!(
            classify_fen(
                "r1bq1rk1/pp2ppbp/2np1np1/8/3b4/2N5/PP2B1PP/R1BQ1RK1 w - - 0 14",
                "Be3",
                60,
                -70
            )
            .class,
            CLASS_INACCURACY
        );

        // 27... Re4+ gives check with no material loss; the ~16.0 win% drop falls in Inaccuracy.
        assert_eq!(
            classify_fen(
                "6k1/6pp/4p3/4rp2/5K2/8/5PPP/8 b - - 0 27",
                "Re4+",
                0,
                180
            )
            .class,
            CLASS_INACCURACY
        );

        // A ~30.6 win% drop (0.6 -> -3.0) stays a Mistake with mistake_loss = 35.0.
        assert_eq!(
            classify_fen(
                "r1bq1rk1/pp2ppbp/2np1np1/8/3b4/2N5/PP2B1PP/R1BQ1RK1 w - - 0 14",
                "Be3",
                60,
                -300
            )
            .class,
            CLASS_MISTAKE
        );

        // 23. Re7 hangs the rook to ...Nxe7 / ...Bxe7, dropping the eval out of the
        // balanced band (+2.5 -> -3.5, ep_loss ~0.30): a genuine Blunder.
        assert_eq!(
            classify_fen(
                "5rk1/pp3ppp/2n5/2b5/8/8/PP3PPP/2B1R1K1 w - - 0 23",
                "Re7",
                250,
                -350
            )
            .class,
            CLASS_BLUNDER
        );
    }

    #[test]
    fn accuracy_formula_and_lichess_game_score() {
        let floor = REVIEW_CONFIG.accuracy_floor;
        let expected = floor
            + (1.0 - floor / 100.0)
                * (REVIEW_CONFIG.accuracy_scale
                    * (-REVIEW_CONFIG.accuracy_exponent * 4.0).exp()
                    - REVIEW_CONFIG.accuracy_offset);
        assert!((move_accuracy(4.0) - expected).abs() < 1e-10);
        assert_eq!(move_accuracy(0.0), 100.0);
        assert!(move_accuracy(2.0) > move_accuracy(5.0));
        assert!(move_accuracy(5.0) > move_accuracy(10.0));
        assert!(move_accuracy(10.0) > move_accuracy(20.0));
        assert_eq!(move_accuracy(200.0), floor);
        assert_eq!(game_accuracy(&[50.0], &[], true, true), None);
        assert_eq!(
            game_accuracy(&[50.0, 50.0], &[Some(100.0)], true, true),
            Some(100.0)
        );
        assert_eq!(
            game_accuracy(&[50.0, 50.0], &[Some(100.0)], true, false),
            None
        );
        let accuracy =
            game_accuracy(&[50.0, 50.0, 80.0], &[Some(100.0), Some(20.0)], true, false).unwrap();
        // Harmonic floor (16.0) leaves a 20% move unchanged in the harmonic term.
        let expected = (1.0 - REVIEW_CONFIG.harmonic_weight) * 20.0
            + REVIEW_CONFIG.harmonic_weight * 20.0_f64.max(REVIEW_CONFIG.harmonic_floor);
        assert!((accuracy - expected).abs() < 1e-10);
    }

    #[test]
    fn estimated_rating_interpolates_and_clamps() {
        assert_eq!(estimated_rating(0.0), 400);
        assert_eq!(estimated_rating(f64::NAN), 400);
        assert_eq!(estimated_rating(50.0), 400);
        assert_eq!(estimated_rating(58.0), 800);
        assert_eq!(estimated_rating(62.6), 1350);
        assert_eq!(estimated_rating(65.0), 1440);
        assert_eq!(estimated_rating(66.6), 1500);
        assert_eq!(estimated_rating(70.0), 1571);
        assert_eq!(estimated_rating(78.0), 1738);
        assert_eq!(estimated_rating(78.6), 1750);
        assert_eq!(estimated_rating(80.0), 1794);
        assert_eq!(estimated_rating(85.0), 1950);
        assert_eq!(estimated_rating(90.0), 2150);
        assert_eq!(estimated_rating(98.0), 2850);
        assert_eq!(estimated_rating(100.0), 3100);
    }

    #[test]
    fn caps2_accuracy_and_estimated_rating_match_chesscom_bands() {
        assert!((750..=850).contains(&estimated_rating(58.0)));
        assert!((1650..=1750).contains(&estimated_rating(78.0)));
        assert!((2000..=2300).contains(&estimated_rating(90.0)));
        assert!(estimated_rating(98.0) >= 2800);

        // 25-move win: 7 Book, 1 Great, 13 Best, 2 Excellent, 2 Blunder.
        // The two blunders each cost ~60 win% points; Black's replies are quiet except
        // for two own blunders that let White recover and win the game.
        let mut white_losses = vec![0.0; 7]; // Book
        white_losses.push(0.0); // Great
        white_losses.extend(std::iter::repeat_n(0.2, 13)); // Best
        white_losses.extend([1.0, 1.0]); // Excellent
        white_losses.extend([0.0, 0.0]); // overwritten below with the two Blunders
        white_losses[15] = 32.0;
        white_losses[22] = 32.0;
        assert_eq!(white_losses.len(), 25);
        let mut black_losses = vec![0.3; 25];
        black_losses[16] = 32.0;
        black_losses[23] = 32.0;

        let mut wins: Vec<f64> = vec![50.0];
        let mut acc = Vec::with_capacity(50);
        for i in 0..25 {
            let white_loss = white_losses[i];
            wins.push((wins[i * 2] - white_loss).max(1.0));
            acc.push(Some(move_accuracy(white_loss)));
            wins.push((wins[i * 2 + 1] + black_losses[i]).min(99.0));
            acc.push(Some(move_accuracy(black_losses[i])));
        }
        let accuracy = game_accuracy(&wins, &acc, true, true).unwrap();
        assert!(
            (77.0..=82.0).contains(&accuracy),
            "expected ~79.2% accuracy with v3.0.4 CAPS2, got {accuracy:.2}"
        );
        let rating = estimated_rating(accuracy);
        assert!(
            (1700..=1880).contains(&rating),
            "expected 1700-1880 ELO with v3.0.4 CAPS2, got {rating} (accuracy {accuracy:.2})"
        );
    }

    #[test]
    fn winning_chances_are_clamped_like_lichess() {
        assert_eq!(win_pct(2000.0), win_pct(1000.0));
        assert!(win_pct(1000.0) < 98.0);
        assert_eq!(win_pct(9_990.0), 100.0);
    }

    #[test]
    fn opening_lookup_uses_position_and_recognizes_transpositions() {
        let ruy = position(&["e4", "e5", "Nf3", "Nc6", "Bb5"]);
        let opening = lookup_opening(&ruy).unwrap();
        assert_eq!(opening.eco, "C60");
        assert!(opening.name.contains("Ruy Lopez"));

        let nimzo = position(&["d4", "Nf6", "c4", "e6", "Nc3", "Bb4"]);
        let opening = lookup_opening(&nimzo).unwrap();
        assert_eq!(opening.eco, "E20");
        assert!(opening.name.contains("Nimzo-Indian"));

        let reti_order = position(&["Nf3", "d5", "d4"]);
        let queen_pawn_order = position(&["d4", "d5", "Nf3"]);
        assert_eq!(position_key(&reti_order), position_key(&queen_pawn_order));
        assert!(lookup_opening(&reti_order).is_some());
        assert_eq!(
            lookup_opening(&reti_order),
            lookup_opening(&queen_pawn_order)
        );
        assert_eq!(
            opening_position_key("8/8/8/8/8/8/8/K6k w - - 14 29"),
            "8/8/8/8/8/8/8/K6k w - -"
        );
        assert_ne!(
            opening_position_key("8/8/8/8/8/8/8/K6k w - -"),
            opening_position_key("8/8/8/8/8/8/8/K6k b - -")
        );
        assert_ne!(
            opening_position_key("8/8/8/8/8/8/8/K6k w K -"),
            opening_position_key("8/8/8/8/8/8/8/K6k w - -")
        );
        assert_ne!(
            opening_position_key("8/8/8/8/8/8/8/K6k w - e3"),
            opening_position_key("8/8/8/8/8/8/8/K6k w - -")
        );
        assert!(is_book_position(&nimzo));
    }

    #[test]
    fn opening_tree_marks_all_scotch_transposition_moves_as_book() {
        let game =
            crate::pgn::parse("1. d4 e5 2. Nf3 Nc6 3. e4 exd4 4. Nxd4 Nxd4 5. Qxd4 Nf6").unwrap();
        assert_eq!(game.moves.len(), 10);
        let mut previous_class = None;
        for (index, movement) in game.moves.iter().enumerate() {
            let classified = classify_move(
                &game.positions[index],
                movement,
                &game.positions[index + 1],
                index.checked_sub(1).map(|previous| &game.moves[previous]),
                MoveScore {
                    before_cp: 0,
                    after_cp: 0,
                    second_best_cp: None,
                    opponent_second_best_cp: None,
                    best_uci: None,
                    previous_class,
                },
            );
            assert_eq!(
                classified.class, CLASS_BOOK,
                "{} was not marked Book",
                game.sans[index]
            );
            previous_class = Some(classified.class);
        }
    }

    #[test]
    fn brilliant_and_great_require_material_or_a_unique_best_move() {
        let position: Chess = Fen::from_ascii(b"4k3/8/8/8/8/8/R7/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"Rh2").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&movement).unwrap();
        let result = classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 0,
                second_best_cp: Some(-500),
                opponent_second_best_cp: None,
                best_uci: Some("a2h2"),
                previous_class: None,
            },
        );
        assert_eq!(result.class, CLASS_GREAT);

        let sacrifice_position: Chess = Fen::from_ascii(b"1b2k3/8/8/8/8/8/R7/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let sacrifice = San::from_ascii(b"Ra7")
            .unwrap()
            .to_move(&sacrifice_position)
            .unwrap();
        let after_sacrifice = sacrifice_position.clone().play(&sacrifice).unwrap();
        let missing_second_best = classify_move(
            &sacrifice_position,
            &sacrifice,
            &after_sacrifice,
            None,
            MoveScore {
                before_cp: 100,
                after_cp: 100,
                second_best_cp: None,
                opponent_second_best_cp: None,
                best_uci: Some("a2a7"),
                previous_class: None,
            },
        );
        assert_eq!(missing_second_best.class, CLASS_BRILLIANT);

        let result = classify_move(
            &sacrifice_position,
            &sacrifice,
            &after_sacrifice,
            None,
            MoveScore {
                before_cp: 100,
                after_cp: 100,
                second_best_cp: Some(-500),
                opponent_second_best_cp: None,
                best_uci: Some("a2a7"),
                previous_class: None,
            },
        );
        assert_eq!(result.class, CLASS_BRILLIANT);
    }

    #[test]
    fn best_and_near_equal_multipv_moves_ignore_horizon_noise() {
        let position = Chess::default();
        let movement = San::from_ascii(b"e4").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&movement).unwrap();
        let classify = |best_uci, second_best_cp| {
            classify_move(
                &position,
                &movement,
                &next,
                None,
                MoveScore {
                    before_cp: 0,
                    after_cp: -700,
                    second_best_cp,
                    opponent_second_best_cp: None,
                    best_uci,
                    previous_class: Some(CLASS_BEST),
                },
            )
        };

        let best = classify(Some("e2e4"), Some(-500));
        assert_eq!(best.loss.win_loss, 0.0);
        assert_ne!(best.class, CLASS_INACCURACY);
        assert_ne!(best.class, CLASS_MISTAKE);
        assert_ne!(best.class, CLASS_BLUNDER);

        // A non-best move with a large drop must NOT be masked as 0% loss / Best
        // just because PV1 and PV2 were within MULTIPV_TIE_CP of each other.
        let non_best_drop = classify(Some("d2d4"), Some(15));
        assert!(non_best_drop.loss.win_loss > REVIEW_CONFIG.best_loss);
        assert_ne!(non_best_drop.class, CLASS_BEST);
    }

    #[test]
    fn crushing_mate_extension_downgrades_non_best_from_best_to_excellent() {
        let position = Chess::default();
        let movement = San::from_ascii(b"e4").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&movement).unwrap();
        let played_uci = movement.to_uci(CastlingMode::Standard).to_string();
        let classify = |before_cp, after_cp, best_uci| {
            classify_move(
                &position,
                &movement,
                &next,
                None,
                MoveScore {
                    before_cp,
                    after_cp,
                    second_best_cp: Some(after_cp),
                    opponent_second_best_cp: None,
                    best_uci,
                    previous_class: Some(CLASS_BEST),
                },
            )
        };

        // White has mate in 3 plies; e4 delays it to mate in 5 while win% stays saturated.
        let delayed_mate = classify(9997, 9995, Some("d1h5"));
        assert_eq!(delayed_mate.loss.win_loss, 0.0);
        assert_eq!(delayed_mate.class, CLASS_EXCELLENT);
        // A 3-ply delay is a larger deviation and steps down to Good.
        assert_eq!(classify(9997, 9994, Some("d1h5")).class, CLASS_GOOD);

        // The engine's own best move is never downgraded.
        assert_eq!(classify(9997, 9997, Some(&played_uci)).class, CLASS_BEST);

        // Crushing non-mate advantage: sub-15cp concessions stay Best, 15cp+ step down
        // even when the win% curve is saturated and win_loss is near zero.
        assert_eq!(classify(750, 740, Some("d2d4")).class, CLASS_BEST);
        assert_eq!(classify(1500, 1455, Some("d2d4")).loss.win_loss, 0.0);
        assert_eq!(classify(1500, 1455, Some("d2d4")).class, CLASS_EXCELLENT);
        assert_eq!(classify(1500, 1300, Some("d2d4")).class, CLASS_GOOD);
        // Below the 600cp crushing threshold a small concession can remain Best.
        assert_eq!(classify(550, 525, Some("d2d4")).class, CLASS_BEST);
    }

    #[test]
    fn mate_net_extra_move_without_shortening_mate_scores_excellent() {
        let position: Chess = Fen::from_ascii(b"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let classify = |san: &[u8]| {
            let movement = San::from_ascii(san).unwrap().to_move(&position).unwrap();
            let next = position.clone().play(&movement).unwrap();
            classify_move(
                &position,
                &movement,
                &next,
                None,
                MoveScore {
                    before_cp: 9993, // White mates in 7 plies (Rd8# is the fastest move).
                    after_cp: 9993,  // Still mate in 7 plies: the extra move shortened nothing.
                    second_best_cp: Some(9993),
                    opponent_second_best_cp: None,
                    best_uci: Some("d1d8"),
                    previous_class: Some(CLASS_BEST),
                },
            )
        };

        let rook_lift = classify(b"Rd3");
        assert_eq!(rook_lift.loss.win_loss, 0.0);
        assert_eq!(rook_lift.class, CLASS_EXCELLENT);

        let pawn_push = classify(b"h4");
        assert_eq!(pawn_push.loss.win_loss, 0.0);
        assert_eq!(pawn_push.class, CLASS_EXCELLENT);
    }

    #[test]
    fn brilliant_requires_a_best_move_and_at_least_200_cp_sacrifice() {
        let position: Chess = Fen::from_ascii(b"4k3/8/4p3/8/8/8/8/1B2K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"Bf5").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&movement).unwrap();
        let best_uci = movement.to_uci(CastlingMode::Standard).to_string();
        assert_eq!(material_sacrifice_cp(&position, &movement, None), 300);
        let brilliant = classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 0,
                second_best_cp: Some(-500),
                opponent_second_best_cp: None,
                best_uci: Some(&best_uci),
                previous_class: None,
            },
        );
        assert_eq!(brilliant.class, CLASS_BRILLIANT);

        let not_best = classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: -300,
                second_best_cp: Some(-500),
                opponent_second_best_cp: None,
                best_uci: Some("e2e4"),
                previous_class: None,
            },
        );
        assert_ne!(not_best.class, CLASS_BRILLIANT);

        let no_clear_gap = classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 0,
                second_best_cp: Some(-1),
                opponent_second_best_cp: None,
                best_uci: Some(&best_uci),
                previous_class: None,
            },
        );
        assert_eq!(no_clear_gap.class, CLASS_BRILLIANT);

        // Bishop-for-pawn (200 cp) is the minimum qualifying piece sacrifice.
        let minor_for_pawn: Chess = Fen::from_ascii(b"4k3/8/4p3/5p2/8/8/8/1B2K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"Bxf5")
            .unwrap()
            .to_move(&minor_for_pawn)
            .unwrap();
        let next = minor_for_pawn.clone().play(&movement).unwrap();
        let best_uci = movement.to_uci(CastlingMode::Standard).to_string();
        assert_eq!(material_sacrifice_cp(&minor_for_pawn, &movement, None), 200);
        let brilliant = classify_move(
            &minor_for_pawn,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 0,
                second_best_cp: Some(-500),
                opponent_second_best_cp: None,
                best_uci: Some(&best_uci),
                previous_class: None,
            },
        );
        assert_eq!(brilliant.class, CLASS_BRILLIANT);

        // Pawn sacrifices (100 cp) never qualify.
        let pawn_sacrifice: Chess = Fen::from_ascii(b"4k3/8/8/4p3/8/8/3P4/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"d4")
            .unwrap()
            .to_move(&pawn_sacrifice)
            .unwrap();
        let next = pawn_sacrifice.clone().play(&movement).unwrap();
        let not_brilliant = classify_move(
            &pawn_sacrifice,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 0,
                second_best_cp: Some(-500),
                opponent_second_best_cp: None,
                best_uci: Some("d2d4"),
                previous_class: None,
            },
        );
        assert_ne!(not_brilliant.class, CLASS_BRILLIANT);
    }

    #[test]
    fn pawn_pushes_and_pawn_grabs_are_never_sacrifices() {
        // 1.e4 / 1.b4 style pushes, plus a pawn left en prise: none is a piece sacrifice.
        for (fen, san) in [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "e4",
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "b4",
            ),
            ("4k3/8/3b4/8/8/8/1P6/4K3 w - - 0 1", "b4"),
        ] {
            let position: Chess = Fen::from_ascii(fen.as_bytes())
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            let movement = San::from_ascii(san.as_bytes())
                .unwrap()
                .to_move(&position)
                .unwrap();
            assert!(
                !is_material_sacrifice(&position, &movement, None),
                "{fen} {san}"
            );
        }
    }

    #[test]
    fn quiet_move_that_hangs_a_piece_is_a_sacrifice_but_saving_it_is_not() {
        let position: Chess = Fen::from_ascii(b"4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        // No attackers at all: a rook move is no sacrifice.
        let movement = San::from_ascii(b"Ra5").unwrap().to_move(&position).unwrap();
        assert!(!is_material_sacrifice(&position, &movement, None));
        let attacked: Chess = Fen::from_ascii(b"3bk3/8/8/8/8/8/8/R3K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"Ra5").unwrap().to_move(&attacked).unwrap();
        assert!(is_material_sacrifice(&attacked, &movement, None)); // Bxa5 wins a rook for nothing
                                                                    // Rook already attacked by the bishop: moving it to safety is no sacrifice.
        let escaping: Chess = Fen::from_ascii(b"3bk3/8/8/R7/8/8/8/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"Ra4").unwrap().to_move(&escaping).unwrap();
        assert!(!is_material_sacrifice(&escaping, &movement, None));
        // Leaving it en prise while moving another piece is not newly offered.
        let movement = San::from_ascii(b"Kd2").unwrap().to_move(&escaping).unwrap();
        assert!(!is_material_sacrifice(&escaping, &movement, None));
    }

    #[test]
    fn fork_that_is_not_the_best_move_is_tricky() {
        let position: Chess = Fen::from_ascii(b"r3k3/8/8/3N4/8/8/8/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(b"Nc7+")
            .unwrap()
            .to_move(&position)
            .unwrap();
        let next = position.clone().play(&movement).unwrap();
        let class = |best_uci| {
            classify_move(
                &position,
                &movement,
                &next,
                None,
                MoveScore {
                    before_cp: 0,
                    after_cp: -40,
                    second_best_cp: None,
                    opponent_second_best_cp: Some(500),
                    best_uci,
                    previous_class: None,
                },
            )
            .class
        };
        assert_eq!(class(Some("e1e2")), CLASS_TRICKY);
        assert_eq!(class(Some("d5c7")), CLASS_BEST);
    }

    #[test]
    fn sample_pgn_review_snapshots() {
        let ruy = snapshot(
            "1. e4 e5 2. Nf3 Nc6 3. Bb5 *",
            &[0, 0, 0, 0, 0, 0],
            &[None; 5],
        );
        let nimzo = snapshot(
            "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 *",
            &[0, 0, 0, 0, 0, 0, 0],
            &[None; 6],
        );
        let missed = snapshot(
            "1. e4 a6 2. Qh5 h6 *",
            &[0, 0, 0, -400, 400],
            &[None, None, Some("e2e4"), Some("b8c6")],
        );
        assert_eq!(ruy.0, [0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0]);
        assert_eq!(ruy.1, [100.0, 100.0]);
        assert_eq!(nimzo.0, [0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0]);
        assert_eq!(nimzo.1, [100.0, 100.0]);
        assert_eq!(missed.0, [0, 0, 0, 0, 0, 2, 0, 1, 0, 1, 0]);
        assert!(missed.1[0] < 100.0 && missed.1[1] < missed.1[0]);
    }

    #[test]
    fn traxler_reference_moves_match_chesscom_review() {
        // 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 Bc5 5. Nxf7 Bxf2+ 6. Kxf2 Nxe4+ 7. Ke3 Qh4 8. Qf3
        let before_nf6 = position(&[
            "e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "Bc5", "Nxf7", "Bxf2+", "Kxf2",
            "Nxe4+", "Ke3", "Qh4", "Qf3",
        ]);
        let prev_qf3 = San::from_ascii(b"Qf3")
            .unwrap()
            .to_move(&position(&[
                "e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "Bc5", "Nxf7", "Bxf2+", "Kxf2",
                "Nxe4+", "Ke3", "Qh4",
            ]))
            .unwrap();
        let nf6 = San::from_ascii(b"Nf6")
            .unwrap()
            .to_move(&before_nf6)
            .unwrap();
        let after_nf6 = before_nf6.clone().play(&nf6).unwrap();
        assert!(is_material_sacrifice(&before_nf6, &nf6, Some(&prev_qf3)));
        let nf6_class = classify_move(
            &before_nf6,
            &nf6,
            &after_nf6,
            Some(&prev_qf3),
            MoveScore {
                before_cp: -180,
                after_cp: -180,
                second_best_cp: Some(200),
                opponent_second_best_cp: None,
                best_uci: Some("e4f6"),
                previous_class: None,
            },
        );
        assert_eq!(nf6_class.class, CLASS_BRILLIANT);

        // ... 9. Nxh8 Qd4+ 10. Ke2 Qxc4+ 11. Qd3 Nd4+
        let before_nd4 = position(&[
            "e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "Bc5", "Nxf7", "Bxf2+", "Kxf2",
            "Nxe4+", "Ke3", "Qh4", "Qf3", "Nf6", "Nxh8", "Qd4+", "Ke2", "Qxc4+", "Qd3",
        ]);
        let prev_qd3 = San::from_ascii(b"Qd3")
            .unwrap()
            .to_move(&position(&[
                "e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "Bc5", "Nxf7", "Bxf2+", "Kxf2",
                "Nxe4+", "Ke3", "Qh4", "Qf3", "Nf6", "Nxh8", "Qd4+", "Ke2", "Qxc4+",
            ]))
            .unwrap();
        let nd4 = San::from_ascii(b"Nd4+")
            .unwrap()
            .to_move(&before_nd4)
            .unwrap();
        let after_nd4 = before_nd4.clone().play(&nd4).unwrap();
        assert!(!is_material_sacrifice(&before_nd4, &nd4, Some(&prev_qd3)));
        let nd4_class = classify_move(
            &before_nd4,
            &nd4,
            &after_nd4,
            Some(&prev_qd3),
            MoveScore {
                before_cp: -600,
                after_cp: -600,
                second_best_cp: Some(-100),
                opponent_second_best_cp: None,
                best_uci: Some("c6d4"),
                previous_class: None,
            },
        );
        assert_eq!(nd4_class.class, CLASS_GREAT);

        // Representative 39... Rf8 blunder leaving the d7 bishop hanging to 40. Rxd7.
        let before_rf8: Chess = Fen::from_ascii(b"3r3k/3b4/8/8/8/8/8/3R2K1 b - - 0 39")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let rf8 = San::from_ascii(b"Rf8")
            .unwrap()
            .to_move(&before_rf8)
            .unwrap();
        let after_rf8 = before_rf8.clone().play(&rf8).unwrap();
        let rf8_class = classify_move(
            &before_rf8,
            &rf8,
            &after_rf8,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 450,
                second_best_cp: None,
                opponent_second_best_cp: None,
                best_uci: Some("d7a4"),
                previous_class: None,
            },
        );
        assert_eq!(rf8_class.class, CLASS_BLUNDER);
    }

    fn classify_best_move(
        fen: &str,
        san: &str,
        before_cp: i32,
        after_cp: i32,
        second_best_cp: Option<i32>,
    ) -> ClassifiedMove {
        let position: Chess = Fen::from_ascii(fen.as_bytes())
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let movement = San::from_ascii(san.as_bytes())
            .unwrap()
            .to_move(&position)
            .unwrap();
        let next = position.clone().play(&movement).unwrap();
        let best_uci = movement.to_uci(CastlingMode::Standard).to_string();
        classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp,
                after_cp,
                second_best_cp,
                opponent_second_best_cp: None,
                best_uci: Some(&best_uci),
                previous_class: None,
            },
        )
    }

    #[test]
    fn castling_that_sacrifices_a_bishop_can_be_brilliant() {
        let result = classify_best_move(
            "rn2kb1r/pp2pppp/2p3q1/1B6/3Q4/8/PPP1PPPP/R3K1NR w KQkq - 0 11",
            "O-O-O",
            150,
            250,
            Some(-100),
        );
        assert_eq!(result.class, CLASS_BRILLIANT);
    }

    #[test]
    fn brilliant_qe8_offers_queen_to_f8_rook_with_back_rank_mate() {
        let result = classify_best_move(
            "2b2rk1/2q2ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 20",
            "Qe8",
            0,
            100,
            Some(-200),
        );
        assert_eq!(result.class, CLASS_BRILLIANT);
    }

    #[test]
    fn rook_for_bishop_exchange_sacrifice_is_brilliant() {
        // 39. Rxe6 offers the rook to the f7 pawn (200 cp net), answered by Qxe6+.
        let result = classify_best_move(
            "r2q1rk1/ppp1nppp/4b3/8/2Q5/8/PPPP1PPP/RNB1RBK1 w - - 0 39",
            "Rxe6",
            200,
            350,
            Some(0),
        );
        assert_eq!(result.class, CLASS_BRILLIANT);
    }

    #[test]
    fn free_queen_capture_is_not_brilliant() {
        // 6... Qc4?? is defended by the e6 bishop, but 7. Qxc4 wins the queen: after
        // 7... Bxc4 8. Bxc4 White nets a bishop (SEE = +3), so there is no sacrifice.
        let position: Chess = Fen::from_ascii(
            b"rnb1k1nr/ppp2ppp/4b3/4p3/2q1P3/3Q4/PPPP1PPP/RNB1KBNR w KQkq - 0 7",
        )
        .unwrap()
        .into_position(CastlingMode::Standard)
        .unwrap();
        let movement = San::from_ascii(b"Qxc4")
            .unwrap()
            .to_move(&position)
            .unwrap();
        let next = position.clone().play(&movement).unwrap();
        let result = classify_move(
            &position,
            &movement,
            &next,
            None,
            MoveScore {
                before_cp: 0,
                after_cp: 300,
                second_best_cp: Some(-100),
                opponent_second_best_cp: None,
                best_uci: Some("d3c4"),
                previous_class: None,
            },
        );
        assert_ne!(result.class, CLASS_BRILLIANT);
        assert!(
            result.class == CLASS_BEST || result.class == CLASS_GREAT,
            "expected Best or Great, got class {}",
            result.class
        );
    }

    #[test]
    fn immortal_game_annotations_match_chesscom_review() {
        let pgn = include_str!("../data/immortal.pgn");
        let eval_data = include_str!("../data/immortal.eval");
        let evals: Vec<(i32, Option<&str>, Option<i32>)> = eval_data
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                let mut parts = line.split_whitespace();
                let cp = parts.next().unwrap().parse().unwrap();
                let _mate = parts.next();
                let best = parts.next().filter(|s| *s != "-");
                let second = parts.next().and_then(|s| s.parse().ok());
                (cp, best, second)
            })
            .collect();

        let game = crate::pgn::parse(pgn).unwrap();
        let (positions, moves) = (game.positions, game.moves);
        assert_eq!(evals.len(), positions.len());

        let mut classes = Vec::new();
        let mut acc = Vec::new();
        for (i, movement) in moves.iter().enumerate() {
            let classified = classify_move(
                &positions[i],
                movement,
                &positions[i + 1],
                i.checked_sub(1).map(|p| &moves[p]),
                MoveScore {
                    before_cp: evals[i].0,
                    after_cp: evals[i + 1].0,
                    second_best_cp: evals[i].2,
                    opponent_second_best_cp: evals[i + 1].2,
                    best_uci: evals[i].1,
                    previous_class: i.checked_sub(1).map(|p| classes[p]),
                },
            );
            classes.push(classified.class);
            acc.push(Some(classified.accuracy));
        }
        assert_eq!(classes[26], CLASS_GOOD); // 14. Rdg1 (win_loss ~6.18% in 4.5..=9.0)
        assert_eq!(classes[30], CLASS_GREAT); // 16. h5 $1
        assert_eq!(classes[40], CLASS_BRILLIANT); // 21. Rxh5 $3
        assert_eq!(classes[46], CLASS_BRILLIANT); // 24. Ndf5+ $3
        assert_eq!(classes[58], CLASS_BRILLIANT); // 30. Nxf7 $3

        let wins: Vec<f64> = evals.iter().map(|&(cp, _, _)| win_pct(f64::from(cp))).collect();
        let white_acc = game_accuracy(&wins, &acc, true, true).unwrap();
        let black_acc = game_accuracy(&wins, &acc, true, false).unwrap();
        assert!(white_acc > black_acc);
        assert!(white_acc > 90.0 && black_acc > 75.0 && black_acc < 99.0);
    }

    fn eval_rows(data: &str) -> Vec<(i32, Option<&str>, Option<i32>)> {
        data.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                let mut parts = line.split_whitespace();
                let cp = parts.next().unwrap().parse().unwrap();
                let _mate = parts.next();
                let best = parts.next().filter(|s| *s != "-");
                let second = parts.next().and_then(|s| s.parse().ok());
                (cp, best, second)
            })
            .collect()
    }

    fn classify_evaluated_game(pgn: &str, evals: &[(i32, Option<&str>, Option<i32>)]) -> Vec<usize> {
        let game = crate::pgn::parse(pgn).unwrap();
        assert_eq!(evals.len(), game.positions.len());
        let mut classes = Vec::new();
        for (i, movement) in game.moves.iter().enumerate() {
            let classified = classify_move(
                &game.positions[i],
                movement,
                &game.positions[i + 1],
                i.checked_sub(1).map(|p| &game.moves[p]),
                MoveScore {
                    before_cp: evals[i].0,
                    after_cp: evals[i + 1].0,
                    second_best_cp: evals[i].2,
                    opponent_second_best_cp: evals[i + 1].2,
                    best_uci: evals[i].1,
                    previous_class: i.checked_sub(1).map(|p| classes[p]),
                },
            );
            classes.push(classified.class);
        }
        classes
    }

    #[test]
    fn neural_classifier_matches_chesscom_benchmark_brilliants() {
        let immortal = classify_evaluated_game(
            include_str!("../data/immortal.pgn"),
            &eval_rows(include_str!("../data/immortal.eval")),
        );
        assert_eq!(immortal[40], CLASS_BRILLIANT, "21. Rxh5 !!");
        assert_eq!(immortal[46], CLASS_BRILLIANT, "24. Ndf5+ !!");
        assert_eq!(immortal[58], CLASS_BRILLIANT, "30. Nxf7 !!");

        let hafed = classify_evaluated_game(
            include_str!("../data/benchmark/hafed7024552026_vs_Sefag129_2026.12.24.pgn"),
            &eval_rows(include_str!(
                "../data/benchmark/hafed7024552026_vs_Sefag129_2026.12.24.eval"
            )),
        );
        assert_eq!(hafed[15], CLASS_BRILLIANT, "8... Bg4 !!");
        assert_eq!(hafed[21], CLASS_BLUNDER, "11... Bb6 ??");
        assert_eq!(hafed[35], CLASS_BLUNDER, "18... Rd7 ??");

        let willqi = classify_evaluated_game(
            include_str!("../data/benchmark/Sefag129_vs_willqi5758_2026.12.23.pgn"),
            &eval_rows(include_str!(
                "../data/benchmark/Sefag129_vs_willqi5758_2026.12.23.eval"
            )),
        );
        assert_ne!(willqi[12], CLASS_BRILLIANT, "7. Qxc4 is a free queen capture");

        let reflective = classify_evaluated_game(
            include_str!("../data/benchmark/ReflectiveSandals5_vs_Sefag129_2026.12.23.pgn"),
            &eval_rows(include_str!(
                "../data/benchmark/ReflectiveSandals5_vs_Sefag129_2026.12.23.eval"
            )),
        );
        assert_ne!(reflective[3], CLASS_BLUNDER, "2... Nc6 is playable");
    }

    #[test]
    fn classic_gm_sacrifices_are_brilliant() {
        let cases = [
            (
                "r2q1rk1/pp2ppbp/1np2np1/2Q3B1/3PP1b1/2N2N2/PP3PPP/3RKB1R b K - 6 11",
                "Na4",
                31,
                6,
                Some(181),
                "b6a4",
                Some(CLASS_EXCELLENT),
                "Byrne-Fischer 11... Na4",
            ),
            (
                "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1K1R b - - 3 17",
                "Be6",
                40,
                15,
                Some(490),
                "g4e6",
                Some(CLASS_TRICKY),
                "Byrne-Fischer 17... Be6",
            ),
            (
                "2r3k1/pp4bp/3p2p1/3Ppb1n/1qr5/2N1B1PP/PP2QPBK/R1R5 b - - 1 21",
                "Nf4",
                24,
                -1,
                Some(174),
                "h5f4",
                Some(CLASS_BEST),
                "Tal-Botvinnik 21... Nf4",
            ),
            (
                "b2r3r/k4p1p/p2q1np1/NppP4/3p1Q2/P4PPB/1PP4P/1K1RR3 w - - 1 24",
                "Rxd4",
                9,
                34,
                Some(-191),
                "d1d4",
                Some(CLASS_GREAT),
                "Kasparov-Topalov 24. Rxd4",
            ),
        ];

        for (fen, san, before_cp, after_cp, second_best_cp, best_uci, previous_class, name) in cases {
            let position: Chess = Fen::from_ascii(fen.as_bytes())
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            let movement = San::from_ascii(san.as_bytes())
                .unwrap()
                .to_move(&position)
                .unwrap();
            let next = position.clone().play(&movement).unwrap();
            let result = classify_move(
                &position,
                &movement,
                &next,
                None,
                MoveScore {
                    before_cp,
                    after_cp,
                    second_best_cp,
                    opponent_second_best_cp: None,
                    best_uci: Some(best_uci),
                    previous_class,
                },
            );
            assert_eq!(result.class, CLASS_BRILLIANT, "{name}");
        }
    }

    #[test]
    fn hafed_game_populates_excellent_good_inaccuracy_without_best_collapse() {
        let game = crate::pgn::parse(include_str!(
            "../data/benchmark/hafed7024552026_vs_Sefag129_2026.12.24.pgn"
        ))
        .unwrap();
        let raw_evals = eval_rows(include_str!(
            "../data/benchmark/hafed7024552026_vs_Sefag129_2026.12.24.eval"
        ));
        // Raw benchmark evals are side-to-move relative; convert to White-relative
        // to match live engine evaluations passed through ui::classify_ready_moves.
        let white_evals: Vec<(i32, Option<&str>, Option<i32>)> = raw_evals
            .into_iter()
            .enumerate()
            .map(|(i, (cp, best, second))| {
                if i % 2 == 0 {
                    (cp, best, second)
                } else {
                    (-cp, best, second.map(|s| -s))
                }
            })
            .collect();

        let classes = classify_evaluated_game(
            include_str!("../data/benchmark/hafed7024552026_vs_Sefag129_2026.12.24.pgn"),
            &white_evals,
        );
        let excellent = classes.iter().filter(|&&c| c == CLASS_EXCELLENT).count();
        let good = classes.iter().filter(|&&c| c == CLASS_GOOD).count();
        let inaccuracy = classes.iter().filter(|&&c| c == CLASS_INACCURACY).count();
        assert!(
            excellent + good + inaccuracy > 0,
            "expected Excellent + Good + Inaccuracy > 0 on hafed game, got {excellent}/{good}/{inaccuracy}"
        );
        assert!(excellent > 0, "expected Excellent > 0, got {excellent}");
        assert!(good > 0, "expected Good > 0, got {good}");
        assert!(inaccuracy > 0, "expected Inaccuracy > 0, got {inaccuracy}");
        // Non-best opening deviations with tied PV1/PV2 must not collapse into Best.
        assert_ne!(classes[4], CLASS_BEST, "3. h4 must not be Best");
        assert_ne!(classes[8], CLASS_BEST, "5. c3 must not be Best");
        // Key benchmark Brilliant moves stay preserved.
        assert_eq!(classes[15], CLASS_BRILLIANT, "8... Bg4 !!");
        assert_eq!(game.sans[15], "Bg4");

        let immortal = classify_evaluated_game(
            include_str!("../data/immortal.pgn"),
            &eval_rows(include_str!("../data/immortal.eval")),
        );
        assert_eq!(immortal[40], CLASS_BRILLIANT, "21. Rxh5 !!");
        assert_eq!(immortal[46], CLASS_BRILLIANT, "24. Ndf5+ !!");
        assert_eq!(immortal[58], CLASS_BRILLIANT, "30. Nxf7 !!");
    }

    #[test]
    fn pawn_push_h6_poisoned_rook_sacrifice_is_brilliant() {
        // Sefag129 vs bananifis, 30. h6!!: pushes h5-h6 (empty h6 square) to support Qg7#,
        // leaving the g5 rook en prise to 30... fxg5 (which allows 31. Qxg7#).
        let fen = "r5k1/6p1/1qr1pp2/2Np2RP/1P1Q4/4B3/2P2P2/2K5 w - - 0 30";
        let pos: Chess = Fen::from_ascii(fen.as_bytes())
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let h6 = San::from_ascii(b"h6").unwrap().to_move(&pos).unwrap();
        let after_h6 = pos.clone().play(&h6).unwrap();
        assert_eq!(poisoned_piece_sacrifice_cp(&pos, &h6, &after_h6), 500);

        // Confirm the tactical trap: 30... fxg5 opens d4-g7 for 31. Qxg7#.
        let fxg5 = San::from_ascii(b"fxg5")
            .unwrap()
            .to_move(&after_h6)
            .unwrap();
        let after_fxg5 = after_h6.clone().play(&fxg5).unwrap();
        let qxg7 = San::from_ascii(b"Qxg7#")
            .unwrap()
            .to_move(&after_fxg5)
            .unwrap();
        assert!(after_fxg5.clone().play(&qxg7).unwrap().is_checkmate());

        let result = classify_best_move(fen, "h6", 650, 700, Some(150));
        assert_eq!(result.class, CLASS_BRILLIANT, "30. h6 must be Brilliant !!");
    }

    #[test]
    fn caps2_hafed_game_benchmark_matches_chesscom() {
        let data = include_str!("../data/benchmark/hafed.caps2");
        let mut wins = vec![50.0];
        let mut acc = Vec::new();
        for line in data.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let loss: f64 = line.parse().unwrap();
            wins.push((wins.last().unwrap() - loss).clamp(0.5, 99.5));
            acc.push(Some(move_accuracy(loss)));
        }
        let white = game_accuracy(&wins, &acc, true, true).unwrap();
        let black = game_accuracy(&wins, &acc, true, false).unwrap();
        assert!(
            (63.0..=67.0).contains(&white),
            "expected White ~64.9% with v3.0.4 CAPS2, got {white:.2}"
        );
        assert!(
            (41.0..=46.0).contains(&black),
            "expected Black ~43.4% with v3.0.4 CAPS2, got {black:.2}"
        );
        assert!((1350..=1520).contains(&estimated_rating(white)));
        assert!((400..=500).contains(&estimated_rating(black)));
        // Verify two-game Chess.com rating anchors (hafed & bananifis).
        assert_eq!(estimated_rating(78.6), 1750);
        assert_eq!(estimated_rating(58.0), 800);
        assert_eq!(estimated_rating(66.6), 1500);
        assert_eq!(estimated_rating(62.6), 1350);
        assert_eq!((REVIEW_CONFIG.harmonic_floor * 10.0) as i32, 110);
        assert_eq!((REVIEW_CONFIG.accuracy_floor * 10.0) as i32, 30);
    }

    #[test]
    fn book_phase_never_reenters_after_leaving_theory() {
        // Direct check: a known book position stops being Book once theory has been exited.
        let before_bb5 = position(&["e4", "e5", "Nf3", "Nc6"]);
        let bb5 = San::from_ascii(b"Bb5")
            .unwrap()
            .to_move(&before_bb5)
            .unwrap();
        let after_bb5 = before_bb5.clone().play(&bb5).unwrap();
        assert!(is_book_position(&after_bb5));

        let score = |previous_class| MoveScore {
            before_cp: 20,
            after_cp: 20,
            second_best_cp: None,
            opponent_second_best_cp: None,
            best_uci: Some("f1b5"),
            previous_class,
        };
        assert_eq!(
            classify_move(&before_bb5, &bb5, &after_bb5, None, score(None)).class,
            CLASS_BOOK
        );
        assert_eq!(
            classify_move(&before_bb5, &bb5, &after_bb5, None, score(Some(CLASS_BOOK))).class,
            CLASS_BOOK
        );
        assert_eq!(
            classify_move(&before_bb5, &bb5, &after_bb5, None, score(Some(CLASS_BEST))).class,
            CLASS_BEST
        );

        // Game-level check on immortal.pgn (leaves theory early, later transposes back into book).
        let game = crate::pgn::parse(include_str!("../data/immortal.pgn")).unwrap();
        let mut in_book = true;
        let mut left_book = false;
        let mut transposed_back = false;
        let mut previous_class = None;
        for (i, movement) in game.moves.iter().enumerate() {
            let book_pos = is_book_position(&game.positions[i + 1]);
            let classified = classify_move(
                &game.positions[i],
                movement,
                &game.positions[i + 1],
                i.checked_sub(1).map(|p| &game.moves[p]),
                MoveScore {
                    before_cp: 0,
                    after_cp: 0,
                    second_best_cp: None,
                    opponent_second_best_cp: None,
                    best_uci: None,
                    previous_class,
                },
            );
            if classified.class == CLASS_BOOK {
                assert!(in_book, "move {} re-entered Book after leaving theory", game.sans[i]);
            } else {
                in_book = false;
                left_book = true;
            }
            if left_book && book_pos {
                transposed_back = true;
                assert_ne!(classified.class, CLASS_BOOK);
            }
            previous_class = Some(classified.class);
        }
        assert!(left_book);
        assert!(
            transposed_back,
            "expected immortal.pgn to transpose back into a book position after leaving theory"
        );
    }

    #[test]
    fn live_stockfish_nb5_with_two_percent_loss_is_still_tricky() {
        // Live Stockfish 19 scores `7. Nb5` only ~2.0 win% below the best line (+0.30 -> +0.08),
        // i.e. inside the Excellent band, while `8. Ne5` would sit above the old 3.0 floor.
        let before_qe6 = position(&[
            "e4", "d5", "exd5", "Qxd5", "Nc3", "Qa5", "b4", "Qe5+", "Be2", "Nf6", "Nf3",
        ]);
        let qe6 = San::from_ascii(b"Qe6").unwrap().to_move(&before_qe6).unwrap();
        let position = before_qe6.clone().play(&qe6).unwrap();
        let nb5 = San::from_ascii(b"Nb5").unwrap().to_move(&position).unwrap();
        let next = position.clone().play(&nb5).unwrap();
        let result = classify_move(
            &position,
            &nb5,
            &next,
            Some(&qe6),
            MoveScore {
                before_cp: 30,
                after_cp: 8,
                second_best_cp: Some(18),
                // Only `7... Qc6` survives `Nxc7+`; every other reply loses the queen.
                opponent_second_best_cp: Some(160),
                best_uci: Some("c1f4"),
                previous_class: Some(CLASS_BEST),
            },
        );
        assert!(
            (result.loss.win_loss - 2.0).abs() < 0.2,
            "expected ~2.0% win_loss, got {:.4}",
            result.loss.win_loss
        );
        assert!(
            REVIEW_CONFIG.best_loss < result.loss.win_loss
                && result.loss.win_loss < 3.0,
            "the live score must stay inside the old Excellent-only band, got {:.4}",
            result.loss.win_loss
        );
        assert_eq!(
            result.class, CLASS_TRICKY,
            "7. Nb5 must be marked !? Tricky at a 2.0% live win_loss"
        );
    }

    #[test]
    fn chessboardcrusher_game_marks_tricky_setup_and_double_brilliant() {
        let pgn = include_str!("../data/benchmark/ChessBoardCrusher3000_vs_AdoredIntegrity.pgn");
        let eval_data = include_str!(
            "../data/benchmark/ChessBoardCrusher3000_vs_AdoredIntegrity.eval"
        );
        let game = crate::pgn::parse(pgn).unwrap();
        let evals = eval_rows(eval_data);
        let classes = classify_evaluated_game(pgn, &evals);

        // `7. Nb5` is quiet but loads `Nxc7+` for the next move: `!? Tricky`.
        assert_eq!(game.sans[12], "Nb5");
        assert_eq!(classes[12], CLASS_TRICKY);

        // The knight dance finishes with two sacrifices: `9. Nc4` and `10. Nd6+`.
        assert_eq!(game.sans[16], "Nc4");
        assert_eq!(classes[16], CLASS_BRILLIANT);
        assert_eq!(game.sans[18], "Nd6+");
        assert_eq!(classes[18], CLASS_BRILLIANT);
    }

    #[test]
    fn center_fork_retreat_bd3_is_not_brilliant() {
        let before_d5 = position(&["e4", "e5", "Bc4", "Nf6", "Nc3", "Nc6", "Nf3", "Nxe4", "Nxe4"]);
        let d5 = San::from_ascii(b"d5").unwrap().to_move(&before_d5).unwrap();
        let before_bd3 = before_d5.clone().play(&d5).unwrap();
        let bd3 = San::from_ascii(b"Bd3").unwrap().to_move(&before_bd3).unwrap();
        let after_bd3 = before_bd3.clone().play(&bd3).unwrap();

        assert_eq!(material_sacrifice_cp(&before_bd3, &bd3, Some(&d5)), 0);
        assert_eq!(poisoned_piece_sacrifice_cp(&before_bd3, &bd3, &after_bd3), 0);

        let result = classify_move(
            &before_bd3,
            &bd3,
            &after_bd3,
            Some(&d5),
            MoveScore {
                before_cp: -10,
                after_cp: -10,
                second_best_cp: Some(-100),
                opponent_second_best_cp: None,
                best_uci: Some("c4d3"),
                previous_class: Some(CLASS_BOOK),
            },
        );
        assert_ne!(result.class, CLASS_BRILLIANT, "6. Bd3 must not be Brilliant");
        assert!(
            result.class == CLASS_BEST || result.class == CLASS_BOOK,
            "expected Best or Book for 6. Bd3, got class {}",
            result.class
        );
    }

    #[test]
    fn crushing_endgame_prevents_blunder_and_tightens_good_demotion() {
        let position: Chess = Fen::from_ascii(b"4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1")
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let queen_move = San::from_ascii(b"Qd6")
            .unwrap()
            .to_move(&position)
            .unwrap();
        let after_queen = position.clone().play(&queen_move).unwrap();
        let classify = |before_cp, after_cp, second_best_cp, best_uci| {
            classify_move(
                &position,
                &queen_move,
                &after_queen,
                None,
                MoveScore {
                    before_cp,
                    after_cp,
                    second_best_cp,
                    opponent_second_best_cp: None,
                    best_uci,
                    previous_class: Some(CLASS_BEST),
                },
            )
            .class
        };

        // Distant forced mate dropping to +450 cp (still winning) must never be a Blunder.
        let mate_to_winning = classify(9980, 450, Some(9980), Some("d2d3"));
        assert_ne!(mate_to_winning, CLASS_BLUNDER);
        assert!(matches!(mate_to_winning, CLASS_INACCURACY | CLASS_MISTAKE));

        // Staying clearly winning (after >= 82.0 win%, ~+420 cp) caps errors below Blunder.
        let still_winning = classify(9990, 420, Some(9990), Some("d2d3"));
        assert_ne!(still_winning, CLASS_BLUNDER);
        assert_eq!(still_winning, CLASS_MISTAKE);

        // Crushing endgame non-best deviations: 150 cp stays Excellent; 200 cp becomes Good.
        assert_eq!(classify(1500, 1350, Some(1500), Some("d2d3")), CLASS_EXCELLENT);
        assert_eq!(classify(1500, 1300, Some(1500), Some("d2d3")), CLASS_GOOD);

        // Distant mate worsening by 3 plies stays Excellent; 5 plies becomes Good.
        assert_eq!(classify(9980, 9977, Some(9980), Some("d2d3")), CLASS_EXCELLENT);
        assert_eq!(classify(9980, 9975, Some(9980), Some("d2d3")), CLASS_GOOD);

        // Unique best move in a crushing position retains Great when gap >= threshold.
        assert_eq!(classify(800, 800, Some(300), Some("d2d6")), CLASS_GREAT);
    }
}
