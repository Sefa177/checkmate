//! Rule-based positional and tactical motifs for the Coach.

use crate::{
    analysis::{
        material_value, CLASS_BEST, CLASS_BLUNDER, CLASS_BRILLIANT, CLASS_EXCELLENT, CLASS_GREAT,
        CLASS_MISTAKE,
    },
    coach_llm::Lang,
};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub square: Square,
    pub role: Role,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tactic {
    Fork {
        attacker: Target,
        targets: Vec<Target>,
    },
    Pin {
        attacker: Target,
        pinned: Target,
        behind: Target,
    },
    Discovered {
        attacker: Target,
        target: Target,
    },
}

fn target_at(position: &Chess, square: Square) -> Option<Target> {
    position
        .board()
        .role_at(square)
        .map(|role| Target { square, role })
}

fn slider_attacks(square: Square, role: Role, occupied: Bitboard) -> Bitboard {
    match role {
        Role::Bishop => attacks::bishop_attacks(square, occupied),
        Role::Rook => attacks::rook_attacks(square, occupied),
        Role::Queen => attacks::queen_attacks(square, occupied),
        _ => Bitboard::EMPTY,
    }
}

/// Find absolute and relative pins along a slider's rays.
fn pins(position: &Chess, color: Color) -> Vec<Tactic> {
    let board = position.board();
    let occupied = board.occupied();
    let sliders = board.by_color(color) & (board.bishops() | board.rooks() | board.queens());
    let enemy = board.by_color(!color);
    let mut result = Vec::new();
    for square in sliders {
        let attacker = target_at(position, square).unwrap();
        let direct = slider_attacks(square, attacker.role, occupied);
        for blocker in direct & enemy & !board.kings() {
            let pinned = target_at(position, blocker).unwrap();
            let extended = slider_attacks(
                square,
                attacker.role,
                occupied & !Bitboard::from_square(blocker),
            );
            for rear in (extended & !direct) & enemy {
                let behind = target_at(position, rear).unwrap();
                if material_value(behind.role) > material_value(pinned.role) {
                    result.push(Tactic::Pin {
                        attacker,
                        pinned,
                        behind,
                    });
                }
            }
        }
    }
    result
}

/// Tactics newly created by a legal move. Attacks and defenses use board occupancy.
pub fn tactical_motifs(position: &Chess, movement: &Move) -> Vec<Tactic> {
    let Ok(next) = position.clone().play(movement) else {
        return Vec::new();
    };
    let color = position.turn();
    let board = next.board();
    let occupied = board.occupied();
    let mut result = Vec::new();
    // Castling has two moved pieces and Move::to() is the rook's original square.
    if !movement.is_castle() {
        let to = movement.to();
        if let Some(attacker) = target_at(&next, to) {
            let targets: Vec<_> = (board.attacks_from(to) & board.by_color(!color))
                .into_iter()
                .filter_map(|square| {
                    let target = target_at(&next, square)?;
                    let valuable = matches!(target.role, Role::King | Role::Queen | Role::Rook)
                        || (matches!(target.role, Role::Bishop | Role::Knight)
                            && board.attacks_to(square, !color, occupied).is_empty());
                    valuable.then_some(target)
                })
                .collect();
            if targets.len() >= 2 {
                result.push(Tactic::Fork { attacker, targets });
            }
        }
    }

    let old_pins = pins(position, color);
    result.extend(
        pins(&next, color)
            .into_iter()
            .filter(|pin| !old_pins.contains(pin)),
    );

    // A stationary slider must gain an attack on the same enemy piece because
    // the mover's origin was blocking that ray.
    if let Some(from) = movement.from() {
        let old = position.board();
        let sliders = board.by_color(color) & (board.bishops() | board.rooks() | board.queens());
        for square in sliders {
            let Some(attacker) = target_at(&next, square) else {
                continue;
            };
            if old.piece_at(square) != board.piece_at(square)
                || square == from
                || (movement.is_castle() && square == movement.to())
            {
                continue;
            }
            let direct = slider_attacks(square, attacker.role, occupied);
            let blocked = slider_attacks(
                square,
                attacker.role,
                occupied | Bitboard::from_square(from),
            );
            for hit in (direct & !blocked) & board.by_color(!color) {
                if old.piece_at(hit) == board.piece_at(hit)
                    && !old.attacks_from(square).contains(hit)
                {
                    result.push(Tactic::Discovered {
                        attacker,
                        target: target_at(&next, hit).unwrap(),
                    });
                }
            }
        }
    }
    result
}

fn target_name(target: Target, lang: Lang) -> String {
    let role = match (lang, target.role) {
        (Lang::En, Role::King) => "king",
        (Lang::En, Role::Queen) => "queen",
        (Lang::En, Role::Rook) => "rook",
        (Lang::En, Role::Bishop) => "bishop",
        (Lang::En, Role::Knight) => "knight",
        (Lang::En, Role::Pawn) => "pawn",
        (Lang::Tr, Role::King) => "şah",
        (Lang::Tr, Role::Queen) => "vezir",
        (Lang::Tr, Role::Rook) => "kale",
        (Lang::Tr, Role::Bishop) => "fil",
        (Lang::Tr, Role::Knight) => "at",
        (Lang::Tr, Role::Pawn) => "piyon",
    };
    match lang {
        Lang::En => format!("the {role} on {}", target.square),
        Lang::Tr => format!("{} karesindeki {role}", target.square),
    }
}

fn tactic_name(tactic: &Tactic, lang: Lang) -> &'static str {
    match (tactic, lang) {
        (Tactic::Fork { .. }, Lang::En) => "fork",
        (Tactic::Pin { .. }, Lang::En) => "pin",
        (
            Tactic::Discovered {
                target: Target {
                    role: Role::King, ..
                },
                ..
            },
            Lang::En,
        ) => "discovered check",
        (Tactic::Discovered { .. }, Lang::En) => "discovered attack",
        (Tactic::Fork { .. }, Lang::Tr) => "çatal",
        (Tactic::Pin { .. }, Lang::Tr) => "açmaz",
        (
            Tactic::Discovered {
                target: Target {
                    role: Role::King, ..
                },
                ..
            },
            Lang::Tr,
        ) => "açarak şah",
        (Tactic::Discovered { .. }, Lang::Tr) => "açarak saldırı",
    }
}

fn tactic_detail(tactic: &Tactic, lang: Lang) -> String {
    let name = |target| target_name(target, lang);
    match tactic {
        Tactic::Fork { attacker, targets } => {
            let names = targets
                .iter()
                .map(|&t| name(t))
                .collect::<Vec<_>>()
                .join(if lang == Lang::En { " and " } else { " ve " });
            match lang {
                Lang::En => format!("{} attacks {names} simultaneously", name(*attacker)),
                Lang::Tr => format!(
                    "{} aynı anda {names} hedeflerine saldırıyor",
                    name(*attacker)
                ),
            }
        }
        Tactic::Pin {
            attacker,
            pinned,
            behind,
        } => match lang {
            Lang::En => format!(
                "{} pins {} to {}",
                name(*attacker),
                name(*pinned),
                name(*behind)
            ),
            Lang::Tr => format!(
                "{} ile {} üzerinden {} taşına açmaz uygulanıyor",
                name(*attacker),
                name(*pinned),
                name(*behind)
            ),
        },
        Tactic::Discovered { attacker, target } => match lang {
            Lang::En => format!(
                "the move uncovers an attack by {} on {}",
                name(*attacker),
                name(*target)
            ),
            Lang::Tr => format!(
                "{} için {} üzerine saldırı hattı açılıyor",
                name(*attacker),
                name(*target)
            ),
        },
    }
}

/// Concrete commentary for strong moves, or the opponent's best tactical reply to an error.
pub fn tactical_commentary(
    position: &Chess,
    played: &Move,
    class: usize,
    reply_uci: Option<&str>,
    lang: Lang,
) -> Option<String> {
    let positive = matches!(
        class,
        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT
    );
    let (tactic, san) = if positive {
        let tactic = tactical_motifs(position, played).into_iter().next()?;
        (
            tactic,
            SanPlus::from_move(position.clone(), played).to_string(),
        )
    } else if matches!(class, CLASS_MISTAKE | CLASS_BLUNDER) {
        let next = position.clone().play(played).ok()?;
        let reply = next
            .legal_moves()
            .into_iter()
            .find(|m| m.to_uci(CastlingMode::Standard).to_string() == reply_uci.unwrap_or(""))?;
        let tactic = tactical_motifs(&next, &reply)
            .into_iter()
            .find(|t| matches!(t, Tactic::Fork { .. } | Tactic::Pin { .. }))?;
        let san = SanPlus::from_move(next, &reply).to_string();
        (tactic, san)
    } else {
        return None;
    };
    let name = tactic_name(&tactic, lang);
    let detail = tactic_detail(&tactic, lang);
    let mut chars = detail.chars();
    let detail = format!("{}{}", chars.next()?.to_uppercase(), chars.as_str());
    Some(match (positive, lang) {
        (true, Lang::En) if class == CLASS_BRILLIANT => {
            format!("{san} is a brilliant {name}. {detail}.")
        }
        (true, Lang::En) => format!("{san} creates a {name}. {detail}."),
        (true, Lang::Tr) => format!("{san} bir {name} oluşturuyor. {detail}."),
        (false, Lang::En) => format!("This allows {san}, a {name}. {detail}."),
        (false, Lang::Tr) => format!("Bu hamle {san} ile {name} olanağı veriyor. {detail}."),
    })
}

fn is_outpost(position: &Chess, square: Square, color: Color) -> bool {
    let board = position.board();
    let rank = square.rank() as i32;
    let relative = if color == Color::White {
        rank
    } else {
        7 - rank
    };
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
        let ply =
            u64::from(position.fullmoves().get()) * 2 + u64::from(position.turn() == Color::Black);
        note = match (lang, ply % 4) {
            (Lang::En, 0) => format!("Strategically it brings {list}."),
            (Lang::En, 1) => format!("The position now features {list}."),
            (Lang::En, 2) => format!("Its positional result is {list}."),
            (Lang::En, _) => format!("It also leads to {list}."),
            (Lang::Tr, 0) => format!("Stratejik sonucu {list}."),
            (Lang::Tr, 1) => format!("Konumda artık {list} var."),
            (Lang::Tr, 2) => format!("Bu hamleyle {list} ortaya çıkıyor."),
            (Lang::Tr, _) => format!("Hamlenin konumsal etkisi {list}."),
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

    fn fen(text: &str) -> Chess {
        text.parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap()
    }

    #[test]
    fn concrete_fork_and_minor_defenses() {
        let position = fen("r3k3/2p5/8/1N6/8/8/8/4K3 w - - 0 1");
        let movement = find(&position, "b5c7");
        let tactics = tactical_motifs(&position, &movement);
        let Tactic::Fork { attacker, targets } = &tactics[0] else {
            panic!("missing fork")
        };
        assert_eq!(attacker.square, Square::C7);
        assert!(targets.contains(&Target {
            square: Square::A8,
            role: Role::Rook
        }));
        assert!(targets.contains(&Target {
            square: Square::E8,
            role: Role::King
        }));
        let text =
            tactical_commentary(&position, &movement, CLASS_BRILLIANT, None, Lang::En).unwrap();
        assert!(
            text.contains("brilliant fork")
                && text.contains("rook on a8")
                && text.contains("king on e8")
        );

        let undefended = fen("7k/2b1n3/8/8/5N2/8/8/4K3 w - - 0 1");
        assert!(tactical_motifs(&undefended, &find(&undefended, "f4d5"))
            .iter()
            .any(|t| matches!(t, Tactic::Fork { .. })));
        let defended = fen("2rk4/2b1n3/8/8/5N2/8/8/4K3 w - - 0 1");
        assert!(!tactical_motifs(&defended, &find(&defended, "f4d5"))
            .iter()
            .any(|t| matches!(t, Tactic::Fork { .. })));
    }

    #[test]
    fn detects_pins_and_discovered_checks() {
        let position = fen("4k3/8/2n5/8/8/8/8/4KB2 w - - 0 1");
        let movement = find(&position, "f1b5");
        assert!(tactical_motifs(&position, &movement)
            .iter()
            .any(|t| matches!(
                t,
                Tactic::Pin {
                    pinned: Target {
                        square: Square::C6,
                        role: Role::Knight
                    },
                    behind: Target {
                        square: Square::E8,
                        role: Role::King
                    },
                    ..
                }
            )));
        let position = fen("4k3/8/8/8/8/8/4B3/4R1K1 w - - 0 1");
        let movement = find(&position, "e2d3");
        assert!(tactical_motifs(&position, &movement)
            .iter()
            .any(|t| matches!(
                t,
                Tactic::Discovered {
                    attacker: Target {
                        square: Square::E1,
                        role: Role::Rook
                    },
                    target: Target {
                        square: Square::E8,
                        role: Role::King
                    }
                }
            )));
        assert!(
            tactical_commentary(&position, &movement, CLASS_BEST, None, Lang::En)
                .unwrap()
                .contains("discovered check")
        );
    }

    #[test]
    fn explains_only_the_legal_best_reply_to_errors() {
        let position = fen("4k3/8/8/8/1n6/8/7P/R3K3 w - - 0 1");
        let movement = find(&position, "h2h3");
        let text = tactical_commentary(&position, &movement, CLASS_BLUNDER, Some("b4c2"), Lang::En)
            .unwrap();
        assert!(
            text.contains("fork") && text.contains("rook on a1") && text.contains("king on e1")
        );
        assert!(
            tactical_commentary(&position, &movement, CLASS_MISTAKE, Some("a1a8"), Lang::En)
                .is_none()
        );

        let position = fen("4kb2/8/8/8/8/2N5/7P/4K3 w - - 0 1");
        let movement = find(&position, "h2h3");
        assert!(
            tactical_commentary(&position, &movement, CLASS_MISTAKE, Some("f8b4"), Lang::Tr)
                .unwrap()
                .contains("açmaz")
        );
    }

    #[test]
    fn positional_wording_changes_on_consecutive_plies() {
        let first = fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
        let second = fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 2");
        let a = strategic_note(&first, &find(&first, "a1d1"), None, Lang::En);
        let b = strategic_note(&second, &find(&second, "a1d1"), None, Lang::En);
        assert!(a.contains("open d-file") && b.contains("open d-file"));
        assert_ne!(a, b);
    }

    fn find(position: &Chess, uci: &str) -> Move {
        position
            .legal_moves()
            .into_iter()
            .find(|m| m.to_uci(CastlingMode::Standard).to_string() == uci)
            .unwrap()
    }
}
