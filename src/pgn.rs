use crate::board::{parse_fen, to_fen, Game};
use pgn_reader::{BufferedReader, RawHeader, SanPlus, Skip, Visitor};
use shakmaty::{Chess, Color, Position};

struct PgnVisitor {
    game: Game,
    error: Option<String>,
}

impl Visitor for PgnVisitor {
    type Result = ();

    fn header(&mut self, key: &[u8], value: RawHeader<'_>) {
        if key == b"FEN" {
            match parse_fen(&String::from_utf8_lossy(&value.decode())) {
                Ok(position) => self.game = Game::new(position),
                Err(error) => self.error = Some(error),
            }
        }
    }

    fn begin_variation(&mut self) -> Skip {
        Skip(true)
    }

    fn san(&mut self, san: SanPlus) {
        if self.error.is_some() {
            return;
        }
        let movement = match san.san.to_move(self.game.current()) {
            Ok(movement) => movement,
            Err(error) => {
                self.error = Some(format!("Illegal PGN move: {error}"));
                return;
            }
        };
        if let Err(error) = self.game.push(movement) {
            self.error = Some(error);
        }
    }

    fn end_game(&mut self) {}
}

pub fn parse(text: &str) -> Result<Game, String> {
    let mut visitor = PgnVisitor {
        game: Game::default(),
        error: None,
    };
    BufferedReader::new_cursor(text.as_bytes())
        .read_game(&mut visitor)
        .map_err(|error| format!("Could not parse PGN: {error}"))?
        .ok_or_else(|| "No PGN game found".to_owned())?;
    if let Some(error) = visitor.error {
        return Err(error);
    }
    if visitor.game.moves.is_empty() {
        return Err("The PGN contains no legal moves".to_owned());
    }
    Ok(visitor.game)
}

pub fn export(game: &Game, result: &str, event: &str, elos: [Option<i32>; 2]) -> String {
    let [white, black] = elos.map(|elo| if elo.is_some() { "Stockfish" } else { "Player" });
    let mut output = format!(
        "[Event \"{}\"]\n[Site \"Local\"]\n[Date \"{}\"]\n[Round \"-\"]\n[White \"{}\"]\n[Black \"{}\"]\n[Result \"{}\"]\n",
        escape_tag(event),
        utc_date(),
        white,
        black,
        result
    );
    for (tag, elo) in [("WhiteElo", elos[0]), ("BlackElo", elos[1])] {
        if let Some(elo) = elo {
            output.push_str(&format!("[{tag} \"{elo}\"]\n"));
        }
    }
    if game.start != Chess::default() {
        output.push_str(&format!(
            "[SetUp \"1\"]\n[FEN \"{}\"]\n",
            escape_tag(&to_fen(&game.start))
        ));
    }
    output.push('\n');

    let mut move_number = game.start.fullmoves().get();
    let mut white_to_move = game.start.turn() == Color::White;
    for (index, san) in game.sans.iter().enumerate() {
        if white_to_move {
            output.push_str(&format!("{move_number}. "));
        } else if index == 0 {
            output.push_str(&format!("{move_number}... "));
        }
        output.push_str(san);
        output.push(' ');
        if !white_to_move {
            move_number += 1;
        }
        white_to_move = !white_to_move;
    }
    output.push_str(result);
    output.push('\n');
    output
}

pub fn read_file(path: &std::path::Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|error| format!("Could not read PGN: {error}"))
}

pub fn write_file(path: &std::path::Path, contents: &str) -> Result<(), String> {
    std::fs::write(path, contents).map_err(|error| format!("Could not save PGN: {error}"))
}

fn escape_tag(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn utc_date() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs() / 86_400)
        + 719_468;
    let era = days / 146_097;
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    format!(
        "{}.{:02}.{:02}",
        year + u64::from(month <= 2),
        month,
        day_of_year - (153 * month_prime + 2) / 5 + 1
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pgn_round_trips_a_fen_start_and_headers() {
        let start = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 7";
        let text = format!("[SetUp \"1\"]\n[FEN \"{start}\"]\n\n7... Kd7 8. e4 *");
        let game = parse(&text).unwrap();
        let output = export(&game, "*", "Test game", [None, Some(1_500)]);
        assert!(output.contains("[SetUp \"1\"]"));
        assert!(output.contains(&format!("[FEN \"{start}\"]")));
        assert!(output.contains("[BlackElo \"1500\"]"));
        assert_eq!(parse(&output).unwrap().sans, game.sans);
    }
}
