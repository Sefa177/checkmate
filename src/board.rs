use shakmaty::{
    fen::Fen, san::SanPlus, uci::UciMove, CastlingMode, Chess, Color, EnPassantMode, Move,
    Position, Square,
};
use std::str::FromStr;

#[derive(Clone)]
pub struct Game {
    pub start: Chess,
    pub positions: Vec<Chess>,
    pub moves: Vec<Move>,
    pub sans: Vec<String>,
    pub resigned_by: Option<Color>,
}

impl Default for Game {
    fn default() -> Self {
        Self::new(Chess::default())
    }
}

impl Game {
    pub fn new(start: Chess) -> Self {
        Self {
            positions: vec![start.clone()],
            start,
            moves: Vec::new(),
            sans: Vec::new(),
            resigned_by: None,
        }
    }

    pub fn current(&self) -> &Chess {
        self.positions.last().expect("game always has a position")
    }

    pub fn push(&mut self, movement: Move) -> Result<(), String> {
        let before = self.current().clone();
        let after = before
            .clone()
            .play(&movement)
            .map_err(|error| format!("Illegal move: {error}"))?;
        self.sans
            .push(SanPlus::from_move(before, &movement).to_string());
        self.moves.push(movement);
        self.positions.push(after);
        Ok(())
    }

    pub fn move_from_uci(&self, text: &str) -> Result<Move, String> {
        UciMove::from_str(text)
            .map_err(|error| format!("Invalid engine move: {error}"))?
            .to_move(self.current())
            .map_err(|error| format!("Engine returned an illegal move: {error}"))
    }

    pub fn move_between(
        &self,
        from: Square,
        to: Square,
        promotion: Option<shakmaty::Role>,
    ) -> Option<Move> {
        self.current().legal_moves().into_iter().find(|movement| {
            matches!(
                movement.to_uci(CastlingMode::Standard),
                UciMove::Normal { from: a, to: b, promotion: p }
                    if a == from && b == to && p == promotion
            )
        })
    }

    pub fn legal_destinations(&self, from: Square) -> Vec<Square> {
        self.current()
            .legal_moves()
            .iter()
            .filter_map(|movement| match movement.to_uci(CastlingMode::Standard) {
                UciMove::Normal { from: a, to, .. } if a == from => Some(to),
                _ => None,
            })
            .collect()
    }

    pub fn is_over(&self) -> bool {
        let position = self.current();
        position.is_game_over()
            || position.halfmoves() >= 100
            || self.positions[..self.positions.len().saturating_sub(1)]
                .iter()
                .filter(|previous| repetition_key(previous) == repetition_key(position))
                .count()
                >= 2
            || self.resigned_by.is_some()
    }

    pub fn result(&self) -> Option<&'static str> {
        if let Some(resigned) = self.resigned_by {
            return Some(if resigned == Color::White {
                "0-1"
            } else {
                "1-0"
            });
        }
        let position = self.current();
        if position.is_checkmate() {
            return Some(if position.turn() == Color::White {
                "0-1"
            } else {
                "1-0"
            });
        }
        if position.is_game_over()
            || position.halfmoves() >= 100
            || self.positions[..self.positions.len().saturating_sub(1)]
                .iter()
                .filter(|previous| repetition_key(previous) == repetition_key(position))
                .count()
                >= 2
        {
            return Some("1/2-1/2");
        }
        None
    }
}

pub fn parse_fen(text: &str) -> Result<Chess, String> {
    Fen::from_ascii(text.trim().as_bytes())
        .map_err(|error| format!("Invalid FEN: {error}"))?
        .into_position(CastlingMode::Standard)
        .map_err(|error| format!("Invalid FEN position: {error}"))
}

pub fn to_fen(position: &Chess) -> String {
    Fen::from_position(position.clone(), EnPassantMode::Legal).to_string()
}

fn repetition_key(position: &Chess) -> String {
    to_fen(position)
        .split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_validation_and_legal_moves() {
        assert!(parse_fen("not a FEN").is_err());
        let mut game = Game::default();
        let movement = game.move_from_uci("e2e4").unwrap();
        game.push(movement).unwrap();
        assert_eq!(game.sans, ["e4"]);
        assert_eq!(game.positions.len(), 2);
    }
}
