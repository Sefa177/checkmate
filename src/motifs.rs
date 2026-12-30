//! Rule-based positional motifs for the Coach.

use crate::coach_llm::Lang;
use shakmaty::{
    attacks, san::SanPlus, Bitboard, CastlingMode, Chess, Color, File, Move, Position, Role, Square,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motif {
    Outpost(Square),
    OpenFile(File),
    HalfOpenFile(File),
    OppositeBishops,
    IsolatedQueenPawn(Color),
}

fn is_outpost(position: &Chess, square: Square, color: Color) -> bool {
    let board = position.board();
    let rank = square.rank() as i32;
    let relative = if color == Color::White { rank } else { 7 - rank };
    let own_pawns = board.pawns() & board.by_color(color);
    (3..=5).contains(&relative)
        && (attacks::pawn_attacks(!color, square) & own_pawns).any()
        && !(board.pawns() & board.by_color(!color))
            .into_iter()
            .any(|pawn| {
                let ahead = if color == Color::White {
                    pawn.rank() as i32 > rank
                } else {
                    (pawn.rank() as i32) < rank
                };
                ahead && (pawn.file() as i32 - square.file() as i32).abs() == 1
            })
}

fn opposite_bishops(position: &Chess) -> bool {
    let board = position.board();
    let white = board.bishops() & board.white();
    let black = board.bishops() & board.black();
    match (white.single_square(), black.single_square()) {
        (Some(w), Some(b)) => w.is_light() != b.is_light(),
        _ => false,
    }
}

fn has_iqp(position: &Chess, color: Color) -> bool {
    let board = position.board();
    let pawns = board.pawns() & board.by_color(color);
    (pawns & Bitboard::from(File::D)).any()
        && !(pawns & (Bitboard::from(File::C) | Bitboard::from(File::E))).any()
}

/// Motifs that `movement` newly creates.
pub fn detect(position: &Chess, movement: &Move) -> Vec<Motif> {
    let Ok(next) = position.clone().play(movement) else {
        return Vec::new();
    };
    let color = position.turn();
    let to = movement.to();
    let role = movement.promotion().unwrap_or(movement.role());
    let mut found = Vec::new();

    if matches!(role, Role::Knight | Role::Bishop) && is_outpost(&next, to, color) {
        found.push(Motif::Outpost(to));
    }
    if matches!(role, Role::Rook | Role::Queen)
        && !movement.is_castle()
        && movement.from().is_some_and(|from| from.file() != to.file())
    {
        let board = next.board();
        let file_pawns = board.pawns() & Bitboard::from(to.file());
        if file_pawns.is_empty() {
            found.push(Motif::OpenFile(to.file()));
        } else if (file_pawns & board.by_color(color)).is_empty() {
            found.push(Motif::HalfOpenFile(to.file()));
        }
    }
    if !opposite_bishops(position) && opposite_bishops(&next) {
        found.push(Motif::OppositeBishops);
    }
    for side in [!color, color] {
        if !has_iqp(position, side) && has_iqp(&next, side) {
            found.push(Motif::IsolatedQueenPawn(side));
        }
    }
    found
}

fn describe(motif: Motif, lang: Lang) -> String {
    let side = |color: Color| match (lang, color) {
        (Lang::En, Color::White) => "White",
        (Lang::En, Color::Black) => "Black",
        (Lang::Tr, Color::White) => "beyazda",
        (Lang::Tr, Color::Black) => "siyahta",
    };
    match (lang, motif) {
        (Lang::En, Motif::Outpost(s)) => format!("an outpost on {s} that no pawn can challenge"),
        (Lang::Tr, Motif::Outpost(s)) => format!("{s} karesinde piyonla kovulamayan ileri karakol"),
        (Lang::En, Motif::OpenFile(f)) => format!("control of the open {}-file", f.char()),
        (Lang::Tr, Motif::OpenFile(f)) => format!("açık {} hattının kontrolü", f.char()),
        (Lang::En, Motif::HalfOpenFile(f)) => {
            format!("pressure along the half-open {}-file", f.char())
        }
        (Lang::Tr, Motif::HalfOpenFile(f)) => format!("yarı açık {} hattında baskı", f.char()),
        (Lang::En, Motif::OppositeBishops) => "opposite-coloured bishops".to_owned(),
        (Lang::Tr, Motif::OppositeBishops) => "ters renkli filler".to_owned(),
        (Lang::En, Motif::IsolatedQueenPawn(c)) => {
            format!("an isolated queen's pawn for {}", side(c))
        }
        (Lang::Tr, Motif::IsolatedQueenPawn(c)) => format!("{} izole vezir piyonu", side(c)),
    }
}

fn join(motifs: &[Motif], lang: Lang) -> String {
    let and = match lang {
        Lang::En => " and ",
        Lang::Tr => " ve ",
    };
    motifs
        .iter()
        .map(|&motif| describe(motif, lang))
        .collect::<Vec<_>>()
        .join(and)
}

/// Positional sentences for the played move, plus what the engine's move would have achieved.
pub fn strategic_note(
    position: &Chess,
    played: &Move,
    best_uci: Option<&str>,
    lang: Lang,
) -> String {
    let mut note = String::new();
    let motifs = detect(position, played);
    if !motifs.is_empty() {
        let list = join(&motifs, lang);
        note = match lang {
            Lang::En => format!("Strategically it brings {list}."),
            Lang::Tr => format!("Stratejik sonucu: {list}."),
        };
    }

    let Some(best) = best_uci.and_then(|uci| {
        position
            .legal_moves()
            .into_iter()
            .find(|m| m.to_uci(CastlingMode::Standard).to_string() == uci)
    }) else {
        return note;
    };
    if best == *played {
        return note;
    }
    let plan: Vec<_> = detect(position, &best)
        .into_iter()
        .filter(|motif| !motifs.contains(motif))
        .collect();
    if !plan.is_empty() {
        let san = SanPlus::from_move(position.clone(), &best);
        let list = join(&plan, lang);
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str(&match lang {
            Lang::En => format!("Instead, {san} would have brought {list}."),
            Lang::Tr => format!("Bunun yerine {san} oynansaydı: {list}."),
        });
    }
    note
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;

    #[test]
    fn detects_outpost_and_open_file() {
        let position: Chess = "4k3/8/8/8/4P3/2N5/8/R3K3 w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let note = |uci| strategic_note(&position, &find(&position, uci), None, Lang::En);
        assert!(note("c3d5").contains("outpost on d5"));
        assert!(note("a1d1").contains("open d-file"));
    }

    fn find(position: &Chess, uci: &str) -> Move {
        position
            .legal_moves()
            .into_iter()
            .find(|m| m.to_uci(CastlingMode::Standard).to_string() == uci)
            .unwrap()
    }
}
